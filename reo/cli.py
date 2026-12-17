"""Unified Reo CLI (``python -m reo <command>``).

Subcommands:
- ``simulate``: End-to-end Tier 0/1/2 simulation across benign and malicious VM trajectories.
- ``audit``: Periodic 4-stratum async Jev audit cycle and per-heuristic scorecard.
- ``train``: Anti-leakage Tier 1 training, temporal/unseen-attack validation, and LGB JSON export.
- ``bench``: Tier 1 single-VM and batch CPU scoring latency benchmark.
"""

from __future__ import annotations

import os

# Prevent OpenMP thread-pool contention from inflating single-VM LightGBM latency.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from reo.auditor import ContinuousHeuristicGrader, StratifiedAuditSampler
from reo.collector import (
    BENIGN_SCENARIOS,
    MALICIOUS_SCENARIOS,
    SCENARIO_TO_CATEGORY,
    SandboxTrafficSimulator,
)
from reo.engine import (
    GraduatedPolicyController,
    HeuristicBank,
    ScorerMode,
    Tier1Scorer,
    Tier2Escalator,
    TrustTracker,
)
from reo.schema import AbuseCategory, EnforcementBand, extract_feature_matrix, validate_window
from reo.training import train_and_validate_tier1


def _build_fitted_scorer(
    mode: ScorerMode = "gbdt",
    *,
    seed: int = 42,
    n_samples: int = 500,
) -> Tier1Scorer:
    """Create and fit a Tier1Scorer in the requested mode using synthetic calibration data."""
    bank = HeuristicBank()
    scorer = Tier1Scorer(mode=mode, heuristic_bank=bank)
    if mode == "heuristic_only":
        return scorer

    sim = SandboxTrafficSimulator(seed=seed + 1000)
    windows, labels = sim.generate_dataset(n_samples=n_samples, abuse_ratio=0.15, seed=seed + 1000)
    X = extract_feature_matrix(windows, fast_subset=True)
    y = np.array([0 if lbl == AbuseCategory.BENIGN.value else 1 for lbl in labels], dtype=np.int64)

    if mode == "cold_start":
        scorer.fit_isolation_forest(X[y == 0], random_state=seed)
    elif mode == "gbdt":
        scorer.fit_gbdt(X, y, random_state=seed)
    return scorer


_MAX_JSONL_RECORDS = 100_000
_MAX_JSONL_LINE_BYTES = 1_048_576


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token!r}")


def _load_jsonl(
    path: Path,
    *,
    max_records: int = _MAX_JSONL_RECORDS,
    max_line_bytes: int = _MAX_JSONL_LINE_BYTES,
) -> list[dict[str, Any]]:
    """Read a bounded JSONL file into a list of dicts, rejecting non-finite constants."""
    records: list[dict[str, Any]] = []
    with path.open("rb") as fh:
        line_no = 0
        while True:
            raw_bytes = fh.readline(max_line_bytes + 1)
            if not raw_bytes:
                break
            line_no += 1
            if len(raw_bytes.rstrip(b"\r\n")) > max_line_bytes:
                raise ValueError(
                    f"{path}:{line_no}: JSONL line exceeds max_line_bytes ({max_line_bytes})"
                )
            stripped = raw_bytes.decode("utf-8").strip()
            if not stripped:
                continue
            if len(records) >= max_records:
                raise ValueError(f"{path}: JSONL record count exceeds max_records ({max_records})")
            obj = json.loads(stripped, parse_constant=_reject_non_finite)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object, got {type(obj).__name__}")
            records.append(obj)
    return records


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Render an aligned plain-text table."""
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(str(h)) for h in headers]
    for row in str_rows:
        for idx, cell in enumerate(row):
            if idx < len(widths):
                widths[idx] = max(widths[idx], len(cell))

    sep = "  "
    header_line = sep.join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    rule_line = sep.join("-" * widths[i] for i in range(len(headers)))
    body = [
        sep.join(row[i].ljust(widths[i]) for i in range(len(headers)))
        for row in str_rows
    ]
    return "\n".join([header_line, rule_line, *body])


def _emit_output(payload: dict[str, Any], *, as_json: bool, text_renderer: Any) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(text_renderer(payload))


# ---------------------------------------------------------------------------
# Subcommand: simulate
# ---------------------------------------------------------------------------


def _run_simulate(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    scorer = _build_fitted_scorer(args.mode, seed=args.seed)
    sim = SandboxTrafficSimulator(seed=args.seed)

    # 1. Realistic fleet simulation (target: < 1% Tier 2 escalation rate)
    n_vms = max(1, int(args.n_vms))
    abuse_rate = max(0.0, min(1.0, float(args.abuse_rate)))
    n_mal_vms = int(round(n_vms * abuse_rate))
    if abuse_rate > 0.0 and n_vms >= 20 and n_mal_vms == 0:
        n_mal_vms = 1
    n_ben_vms = max(0, n_vms - n_mal_vms)

    tracker = TrustTracker(scorer=scorer)
    controller = GraduatedPolicyController()
    escalator = Tier2Escalator()

    window_band_counts: dict[str, int] = {b.value: 0 for b in EnforcementBand}
    final_vm_band_counts: dict[str, int] = {b.value: 0 for b in EnforcementBand}
    escalated_vms: set[str] = set()
    benign_escalated_vms: set[str] = set()
    malicious_escalated_vms: set[str] = set()
    escalated_windows = 0
    total_windows = 0

    def _run_fleet_vm(scenario: str, *, is_mal: bool, plan_tier: str) -> None:
        nonlocal escalated_windows, total_windows
        traj = sim.generate_vm_trajectory(
            scenario,
            n_windows=args.n_windows,
            plan_tier=plan_tier,
        )
        final_band = EnforcementBand.FULL_EGRESS.value
        for w in traj:
            upd = tracker.update(w)
            controller.apply_verdict(w)
            band_val = upd.band.value
            window_band_counts[band_val] += 1
            final_band = band_val
            total_windows += 1
            if upd.tier2_escalated:
                escalator.escalate(w)
                escalated_windows += 1
                escalated_vms.add(upd.vm_id)
                if is_mal:
                    malicious_escalated_vms.add(upd.vm_id)
                else:
                    benign_escalated_vms.add(upd.vm_id)
        final_vm_band_counts[final_band] += 1

    for i in range(n_ben_vms):
        scen = BENIGN_SCENARIOS[i % len(BENIGN_SCENARIOS)]
        plan = "pro" if i % 2 == 0 else "free"
        _run_fleet_vm(scen, is_mal=False, plan_tier=plan)

    for i in range(n_mal_vms):
        scen = MALICIOUS_SCENARIOS[i % len(MALICIOUS_SCENARIOS)]
        _run_fleet_vm(scen, is_mal=True, plan_tier="free")

    # 2. Dedicated case-study probes across all 12 canonical scenarios
    cs_tracker = TrustTracker(scorer=scorer)
    cs_controller = GraduatedPolicyController()
    cs_escalator = Tier2Escalator()
    case_study_summaries: list[dict[str, Any]] = []

    for scen in BENIGN_SCENARIOS + MALICIOUS_SCENARIOS:
        is_mal = scen in MALICIOUS_SCENARIOS
        plan = "free" if is_mal or scen != "benign_paid_scraper" else "pro"
        traj = sim.generate_vm_trajectory(scen, n_windows=max(args.n_windows, 10), plan_tier=plan)

        w_throttle: int | None = None
        w_allowlist: int | None = None
        w_cut: int | None = None
        t_0 = 0.0
        min_t = 1.0
        final_t = 1.0
        final_band = EnforcementBand.FULL_EGRESS.value
        t2_verdict_dict: dict[str, Any] | None = None
        triggered_set: set[str] = set()

        for idx, w in enumerate(traj, start=1):
            upd = cs_tracker.update(w)
            cs_controller.apply_verdict(w)
            if idx == 1:
                t_0 = upd.trust_prior_t0
            min_t = min(min_t, upd.trust_ema_tt)
            final_t = upd.trust_ema_tt
            final_band = upd.band.value
            triggered_set.update(upd.scoring_result.heuristic_eval.triggered_ids)

            if w_throttle is None and upd.trust_ema_tt <= 0.7:
                w_throttle = idx
            if w_allowlist is None and upd.trust_ema_tt <= 0.4:
                w_allowlist = idx
            if w_cut is None and upd.trust_ema_tt <= 0.2:
                w_cut = idx

            if upd.tier2_escalated and t2_verdict_dict is None:
                v = cs_escalator.escalate(w)
                t2_verdict_dict = {
                    "confirmed_abuse": v.confirmed_abuse,
                    "abuse_category": v.abuse_category.value,
                    "tls_cluster_state": v.tls_cluster_state,
                }

        case_study_summaries.append(
            {
                "scenario": scen,
                "expected_category": SCENARIO_TO_CATEGORY[scen].value,
                "is_malicious": is_mal,
                "initial_trust_t0": round(t_0, 4),
                "min_trust_tt": round(min_t, 4),
                "final_trust_tt": round(final_t, 4),
                "final_band": final_band,
                "windows_to_throttle": w_throttle,
                "windows_to_allowlist": w_allowlist,
                "windows_to_cut": w_cut,
                "tier2_escalated": t2_verdict_dict is not None,
                "tier2_confirmed_abuse": (
                    t2_verdict_dict["confirmed_abuse"] if t2_verdict_dict else None
                ),
                "tier2_category": (
                    t2_verdict_dict["abuse_category"] if t2_verdict_dict else None
                ),
                "triggered_heuristics": sorted(triggered_set),
            }
        )

    vm_esc_rate = len(escalated_vms) / max(1, n_vms)
    win_esc_rate = escalated_windows / max(1, total_windows)
    payload: dict[str, Any] = {
        "command": "simulate",
        "mode": scorer.mode,
        "seed": args.seed,
        "fleet": {
            "n_vms": n_vms,
            "n_benign_vms": n_ben_vms,
            "n_malicious_vms": n_mal_vms,
            "abuse_rate": round(n_mal_vms / max(1, n_vms), 6),
            "n_windows_per_vm": args.n_windows,
            "total_windows": total_windows,
            "band_distribution": window_band_counts,
            "final_vm_band_distribution": final_vm_band_counts,
            "tier2_escalated_vms": len(escalated_vms),
            "tier2_escalated_windows": escalated_windows,
            "tier2_escalation_rate": round(vm_esc_rate, 6),
            "tier2_escalation_window_rate": round(win_esc_rate, 6),
            "tier2_under_1pct_target": vm_esc_rate < 0.01,
            "benign_escalated_vms": len(benign_escalated_vms),
            "malicious_escalated_vms": len(malicious_escalated_vms),
            "policy_transitions": len(controller.audit_log),
        },
        "case_study_summaries": case_study_summaries,
    }
    return 0, payload


def _render_simulate(payload: dict[str, Any]) -> str:
    fleet = payload["fleet"]
    lines = [
        f"Reo Tier 0/1/2 Simulation (mode={payload['mode']}, seed={payload['seed']})",
        (
            f"Fleet: {fleet['n_vms']} VMs ({fleet['n_benign_vms']} benign, "
            f"{fleet['n_malicious_vms']} malicious; {fleet['total_windows']} windows)"
        ),
        (
            f"Tier 2 Escalation Rate: {fleet['tier2_escalation_rate']:.2%} "
            f"({fleet['tier2_escalated_vms']}/{fleet['n_vms']} VMs, "
            f"<1% target={'PASS' if fleet['tier2_under_1pct_target'] else 'FAIL'}) | "
            f"Benign Escalations: {fleet['benign_escalated_vms']}"
        ),
        "",
        "Band Distribution (Windows / Final VMs):",
    ]
    band_rows = [
        [
            b.value,
            fleet["band_distribution"][b.value],
            fleet["final_vm_band_distribution"][b.value],
        ]
        for b in EnforcementBand
    ]
    lines.append(_format_table(["Band", "Windows", "Final VMs"], band_rows))
    lines.append("")
    lines.append("Case-Study Trajectory Summaries:")
    cs_rows = [
        [
            cs["scenario"],
            cs["expected_category"],
            f"{cs['initial_trust_t0']:.2f}",
            f"{cs['min_trust_tt']:.3f}",
            f"{cs['final_trust_tt']:.3f}",
            cs["final_band"],
            cs["windows_to_throttle"] if cs["windows_to_throttle"] is not None else "-",
            cs["windows_to_cut"] if cs["windows_to_cut"] is not None else "-",
            "yes" if cs["tier2_escalated"] else "no",
        ]
        for cs in payload["case_study_summaries"]
    ]
    lines.append(
        _format_table(
            ["Scenario", "Category", "T0", "Min T", "Final T", "Final Band", "W->Thr", "W->Cut", "T2"],
            cs_rows,
        )
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand: audit
# ---------------------------------------------------------------------------


def _run_audit(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    scorer = _build_fitted_scorer("gbdt", seed=args.seed)
    tracker = TrustTracker(scorer=scorer)

    if args.input is not None:
        raw_records = _load_jsonl(Path(args.input))
        windows = []
        for rec in raw_records:
            win = rec["window"] if "window" in rec and isinstance(rec["window"], dict) else rec
            validate_window(win)
            windows.append(win)
    else:
        sim = SandboxTrafficSimulator(seed=args.seed)
        windows, _ = sim.generate_dataset(
            n_samples=args.n_windows,
            abuse_ratio=args.abuse_ratio,
            seed=args.seed,
        )

    for w in windows:
        if not w.get("realtime_verdict"):
            tracker.update(w, mutate_window=True)

    sampler = StratifiedAuditSampler(budget=args.budget, seed=args.seed)
    grader = ContinuousHeuristicGrader(sampler=sampler)
    report = grader.run_audit_cycle(windows)

    exported_path: str | None = None
    if args.export_silver is not None:
        out_path = Path(args.export_silver)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        silver_records = grader.export_silver_dataset(report)
        if out_path.suffix.lower() == ".json":
            out_path.write_text(json.dumps(silver_records, indent=2), encoding="utf-8")
        else:
            with out_path.open("w", encoding="utf-8") as fh:
                for rec in silver_records:
                    fh.write(json.dumps(rec) + "\n")
        exported_path = str(out_path)

    payload: dict[str, Any] = {
        "command": "audit",
        "cycle_index": report.cycle_index,
        "total_pool_size": report.total_pool_size,
        "total_sampled": report.total_sampled,
        "total_audited": report.total_audited,
        "failed_audit_count": report.failed_audit_count,
        "stratum_counts": dict(report.stratum_counts),
        "fleet_silent_fn_rate": report.fleet_silent_fn_rate,
        "fleet_fp_rate": report.fleet_fp_rate,
        "near_threshold_leakage_rate": report.near_threshold_leakage_rate,
        "tier1_ml_mcc": report.tier1_ml_mcc,
        "tier1_ml_brier": report.tier1_ml_brier,
        "novel_cluster_mean_p_malicious": report.novel_cluster_mean_p_malicious,
        "scorecards": {
            rule_id: asdict(card)
            for rule_id, card in sorted(report.heuristic_scorecards.items())
        },
        "alerts": [
            {
                "alert_type": a.alert_type.value,
                "target": a.target,
                "severity": a.severity,
                "metric_value": a.metric_value,
                "threshold": a.threshold,
                "message": a.message,
            }
            for a in report.alerts
        ],
        "silver_label_count": len(report.silver_labels),
        "exported_silver_path": exported_path,
    }
    return 0, payload


def _render_audit(payload: dict[str, Any]) -> str:
    lines = [
        f"Reo Periodic 4-Stratum Jev Audit (cycle={payload['cycle_index']})",
        (
            f"Pool: {payload['total_pool_size']} | Sampled: {payload['total_sampled']} | "
            f"Audited: {payload['total_audited']} | Failed/Fail-open: {payload['failed_audit_count']}"
        ),
        (
            f"Fleet Silent FN: {payload['fleet_silent_fn_rate']:.2%} | "
            f"Fleet FP: {payload['fleet_fp_rate']:.2%} | "
            f"Near-Threshold Leakage: {payload['near_threshold_leakage_rate']:.2%}"
        ),
        (
            f"Tier 1 ML Rolling MCC: {payload['tier1_ml_mcc']:.4f} | "
            f"Brier: {payload['tier1_ml_brier']:.4f} | "
            f"Silver Labels: {payload['silver_label_count']}"
        ),
        "",
        "Stratum Allocation:",
    ]
    stratum_rows = [[k, v] for k, v in payload["stratum_counts"].items()]
    lines.append(_format_table(["Stratum", "Count"], stratum_rows))
    lines.append("")
    lines.append("Per-Heuristic Scorecards:")
    sc_rows = [
        [
            rid,
            card["total_audited"],
            f"{card['silent_fn_count']} ({card['silent_fn_rate']:.2%})",
            f"{card['over_trigger_fp_count']} ({card['over_trigger_fp_rate']:.2%})",
            f"{card['mcc']:.3f}",
            card["status"],
            card["recommended_delta"],
        ]
        for rid, card in payload["scorecards"].items()
    ]
    lines.append(
        _format_table(
            ["Rule ID", "Audited", "Silent FN", "Over-Trigger FP", "MCC", "Status", "Recommended Delta"],
            sc_rows,
        )
    )
    if payload["alerts"]:
        lines.append("")
        lines.append("Alerts:")
        for a in payload["alerts"]:
            lines.append(f"  - [{a['severity'].upper()}] {a['alert_type']}: {a['message']}")
    if payload["exported_silver_path"]:
        lines.append("")
        lines.append(f"Exported silver labels to: {payload['exported_silver_path']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand: train
# ---------------------------------------------------------------------------


def _run_train(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if args.input is not None:
        raw_records = _load_jsonl(Path(args.input))
        windows: list[dict[str, Any]] = []
        labels: list[str] = []
        for rec in raw_records:
            win = rec["window"] if "window" in rec and isinstance(rec["window"], dict) else rec
            validate_window(win)
            if "abuse_category" in rec:
                lbl = str(rec["abuse_category"])
            elif "label" in rec:
                raw_lbl = rec["label"]
                if isinstance(raw_lbl, int):
                    lbl = AbuseCategory.UNKNOWN_SUSPICIOUS.value if raw_lbl == 1 else AbuseCategory.BENIGN.value
                else:
                    lbl = str(raw_lbl)
            else:
                raise ValueError("Training JSONL record must include 'abuse_category' or 'label'")
            windows.append(win)
            labels.append(lbl)
    else:
        sim = SandboxTrafficSimulator(seed=args.seed)
        windows, labels = sim.generate_dataset(
            n_samples=args.n_samples,
            abuse_ratio=args.abuse_ratio,
            seed=args.seed,
        )

    result = train_and_validate_tier1(
        windows,
        labels,
        categories=labels,
        leakage_threshold=args.leakage_threshold,
        min_mcc=args.min_mcc,
        max_benign_fpr=args.max_benign_fpr,
        max_latency_us=args.max_latency_us,
        seed=args.seed,
    )

    exported_lgb_path: str | None = None
    saved_dir_path: str | None = None
    exit_code = 0

    if args.export_lgb_json is not None:
        if result.promoted and result.promoted_model is not None:
            out_path = Path(args.export_lgb_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            dump = result.promoted_model.booster_.dump_model()
            out_path.write_text(json.dumps(dump, indent=2), encoding="utf-8")
            exported_lgb_path = str(out_path)
        else:
            exit_code = 1

    if args.save_dir is not None:
        if result.promoted and result.promoted_model is not None:
            result.save_promoted_artifact(args.save_dir)
            saved_dir_path = str(args.save_dir)
        else:
            exit_code = 1

    max_l_star = max((r.l_star for r in result.leakage_report.results), default=0.0)
    payload: dict[str, Any] = {
        "command": "train",
        "promoted": result.promoted,
        "gate_failures": list(result.gate_failures),
        "gates": {
            "leakage_threshold": args.leakage_threshold,
            "min_mcc": args.min_mcc,
            "max_benign_fpr": args.max_benign_fpr,
            "max_latency_us": args.max_latency_us,
        },
        "leakage_report": {
            "passed": result.leakage_report.passed,
            "kept_count": len(result.kept_feature_indices),
            "rejected_names": list(result.leakage_report.rejected_names),
            "max_l_star": round(max_l_star, 4),
        },
        "feature_names": list(result.feature_names),
        "temporal_gbdt_metrics": asdict(result.temporal_gbdt_metrics),
        "temporal_if_metrics": asdict(result.temporal_if_metrics),
        "unseen_attack_results": [
            {
                "held_out_class": f.held_out_class,
                "n_train": f.n_train,
                "n_test": f.n_test,
                "smote_applied": f.smote_applied,
                "gbdt_mcc": f.gbdt_metrics.mcc if f.gbdt_metrics else None,
                "gbdt_recall": f.gbdt_metrics.recall_attack if f.gbdt_metrics else None,
                "gbdt_benign_fpr": f.gbdt_metrics.benign_fpr if f.gbdt_metrics else None,
                "if_mcc": f.isolation_forest_metrics.mcc,
                "if_recall": f.isolation_forest_metrics.recall_attack,
            }
            for f in result.unseen_attack_results
        ],
        "latency_benchmark": asdict(result.latency_benchmark),
        "exported_lgb_json_path": exported_lgb_path,
        "saved_artifact_dir": saved_dir_path,
    }
    return exit_code, payload


def _render_train(payload: dict[str, Any]) -> str:
    tg = payload["temporal_gbdt_metrics"]
    ti = payload["temporal_if_metrics"]
    lb = payload["latency_benchmark"]
    lr = payload["leakage_report"]
    gates = payload["gates"]
    lines = [
        f"Reo Tier 1 Anti-Leakage Training & Validation (promoted={payload['promoted']})",
        (
            f"Leakage Gate (L* <= {gates['leakage_threshold']:.2f}): "
            f"{'PASS' if lr['passed'] else 'FAIL'} "
            f"(kept={lr['kept_count']}, max L*={lr['max_l_star']:.4f}, rejected={lr['rejected_names']})"
        ),
        (
            f"Temporal GBDT: MCC={tg['mcc']:.4f} (gate >= {gates['min_mcc']:.2f}), "
            f"FPR={tg['benign_fpr']:.4f} (gate <= {gates['max_benign_fpr']:.2f}), "
            f"Recall={tg['recall_attack']:.4f}, PR-AUC={tg['pr_auc']:.4f}"
        ),
        (
            f"Temporal IF:   MCC={ti['mcc']:.4f}, FPR={ti['benign_fpr']:.4f}, "
            f"Recall={ti['recall_attack']:.4f}, PR-AUC={ti['pr_auc']:.4f}"
        ),
        (
            f"CPU Latency:   single median={lb['single_vm_us_median']:.2f} us, "
            f"p95={lb['single_vm_us_p95']:.2f} us (gate <= {gates['max_latency_us']:.1f} us), "
            f"batch={lb['batch_us_per_vm']:.2f} us/VM, "
            f"throughput={lb['vms_per_sec_single_core']:.0f} VMs/sec/core"
        ),
    ]
    if payload["gate_failures"]:
        lines.append(f"Gate Failures: {payload['gate_failures']}")
    if payload["unseen_attack_results"]:
        lines.append("")
        lines.append("Unseen-Attack (Leave-One-Abuse-Class-Out) Holdout:")
        rows = [
            [
                r["held_out_class"],
                r["n_train"],
                r["n_test"],
                "yes" if r["smote_applied"] else "no",
                f"{r['gbdt_mcc']:.3f}" if r["gbdt_mcc"] is not None else "-",
                f"{r['gbdt_recall']:.3f}" if r["gbdt_recall"] is not None else "-",
                f"{r['if_mcc']:.3f}",
                f"{r['if_recall']:.3f}",
            ]
            for r in payload["unseen_attack_results"]
        ]
        lines.append(
            _format_table(
                ["Held-Out Class", "Train", "Test", "SMOTE", "GBDT MCC", "GBDT Rec", "IF MCC", "IF Rec"],
                rows,
            )
        )
    if payload["exported_lgb_json_path"]:
        lines.append("")
        lines.append(f"Exported LightGBM JSON model for Go daemon: {payload['exported_lgb_json_path']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand: bench
# ---------------------------------------------------------------------------


def _benchmark_scorer(
    scorer: Tier1Scorer,
    windows: list[dict[str, Any]],
    *,
    n_iterations: int,
    batch_size: int,
) -> dict[str, Any]:
    sample_win = windows[0]
    for _ in range(25):
        scorer.score_window(sample_win)

    latencies_us = np.empty(n_iterations, dtype=np.float64)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(n_iterations):
            win = windows[i % len(windows)]
            t0 = time.perf_counter_ns()
            scorer.score_window(win)
            t1 = time.perf_counter_ns()
            latencies_us[i] = (t1 - t0) / 1_000.0
    finally:
        if gc_was_enabled:
            gc.enable()

    reps = (batch_size // len(windows)) + 1
    batch_windows = (windows * reps)[:batch_size]
    scorer.score_batch(batch_windows)

    n_batch_runs = 15
    t0 = time.perf_counter_ns()
    for _ in range(n_batch_runs):
        scorer.score_batch(batch_windows)
    t1 = time.perf_counter_ns()

    batch_us_per_vm = ((t1 - t0) / 1_000.0) / (n_batch_runs * len(batch_windows))
    single_mean = float(np.mean(latencies_us))
    single_p50 = float(np.median(latencies_us))
    single_p95 = float(np.percentile(latencies_us, 95))
    single_p99 = float(np.percentile(latencies_us, 99))

    return {
        "single_vm_us_mean": round(single_mean, 3),
        "single_vm_us_median": round(single_p50, 3),
        "single_vm_us_p95": round(single_p95, 3),
        "single_vm_us_p99": round(single_p99, 3),
        "single_vms_per_sec_core": round(1_000_000.0 / max(single_p50, 1e-6), 1),
        "batch_us_per_vm": round(float(batch_us_per_vm), 3),
        "batch_vms_per_sec_core": round(1_000_000.0 / max(batch_us_per_vm, 1e-6), 1),
    }


def _run_bench(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    sim = SandboxTrafficSimulator(seed=args.seed)
    eval_windows, _ = sim.generate_dataset(n_samples=256, abuse_ratio=0.15, seed=args.seed)

    modes: tuple[ScorerMode, ...]
    if args.mode == "all":
        modes = ("heuristic_only", "cold_start", "gbdt")
    else:
        modes = (args.mode,)

    results: dict[str, dict[str, Any]] = {}
    for m in modes:
        scorer = _build_fitted_scorer(m, seed=args.seed)
        results[m] = _benchmark_scorer(
            scorer,
            eval_windows,
            n_iterations=args.n_iterations,
            batch_size=args.batch_size,
        )

    primary_mode = "gbdt" if "gbdt" in results else modes[-1]
    payload: dict[str, Any] = {
        "command": "bench",
        "n_iterations": args.n_iterations,
        "batch_size": args.batch_size,
        "results": results,
        "primary": {
            "mode": primary_mode,
            **results[primary_mode],
        },
    }
    return 0, payload


def _render_bench(payload: dict[str, Any]) -> str:
    lines = [
        (
            f"Reo Tier 1 CPU Latency Benchmark "
            f"(n_iterations={payload['n_iterations']}, batch_size={payload['batch_size']})"
        ),
        "",
    ]
    rows = [
        [
            mode,
            f"{m['single_vm_us_mean']:.2f}",
            f"{m['single_vm_us_median']:.2f}",
            f"{m['single_vm_us_p95']:.2f}",
            f"{m['single_vm_us_p99']:.2f}",
            f"{m['single_vms_per_sec_core']:.0f}",
            f"{m['batch_us_per_vm']:.2f}",
            f"{m['batch_vms_per_sec_core']:.0f}",
        ]
        for mode, m in payload["results"].items()
    ]
    lines.append(
        _format_table(
            [
                "Mode",
                "Single Mean (us)",
                "Single p50 (us)",
                "Single p95 (us)",
                "Single p99 (us)",
                "Single VMs/s",
                "Batch (us/VM)",
                "Batch VMs/s",
            ],
            rows,
        )
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Argument Parser & Entry Point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the unified Reo argparse CLI."""
    json_parent = argparse.ArgumentParser(add_help=False)
    json_parent.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON instead of human-readable tables",
    )

    parser = argparse.ArgumentParser(
        prog="reo",
        description="Reo Tier 0/1/2 VM sandbox network abuse defense & periodic Jev grader CLI.",
        parents=[json_parent],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # simulate
    p_sim = subparsers.add_parser(
        "simulate",
        parents=[json_parent],
        help="Simulate benign & malicious VM trajectories through Tier 1, policy controller, and Tier 2",
    )
    p_sim.add_argument("--n-vms", type=int, default=500, help="Total fleet VMs to simulate (default: 500)")
    p_sim.add_argument(
        "--abuse-rate",
        type=float,
        default=0.008,
        help="Malicious VM fraction in the fleet (default: 0.008)",
    )
    p_sim.add_argument("--n-windows", type=int, default=10, help="Windows per VM trajectory (default: 10)")
    p_sim.add_argument(
        "--mode",
        choices=("gbdt", "cold_start", "heuristic_only"),
        default="gbdt",
        help="Tier 1 scorer mode (default: gbdt)",
    )
    p_sim.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    # audit
    p_aud = subparsers.add_parser(
        "audit",
        parents=[json_parent],
        help="Run a periodic 4-stratum Jev audit cycle and print per-heuristic scorecards",
    )
    p_aud.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional JSONL file of scored (or unscored) TelemetryWindow records",
    )
    p_aud.add_argument("--n-windows", type=int, default=500, help="Simulated pool size if --input omitted")
    p_aud.add_argument("--abuse-ratio", type=float, default=0.15, help="Abuse ratio if --input omitted")
    p_aud.add_argument("--budget", type=int, default=100, help="Audit sample budget (default: 100)")
    p_aud.add_argument(
        "--export-silver",
        type=Path,
        default=None,
        help="Optional path to export silver-labeled windows (.jsonl or .json)",
    )
    p_aud.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    # train
    p_trn = subparsers.add_parser(
        "train",
        parents=[json_parent],
        help="Run anti-leakage Tier 1 training, temporal/unseen-attack validation, and promotion gates",
    )
    p_trn.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional JSONL file of labeled records ({window, label/abuse_category})",
    )
    p_trn.add_argument("--n-samples", type=int, default=600, help="Simulated dataset size if --input omitted")
    p_trn.add_argument("--abuse-ratio", type=float, default=0.15, help="Simulated abuse ratio")
    p_trn.add_argument("--leakage-threshold", type=float, default=0.85, help="Max allowed L*(f) (default: 0.85)")
    p_trn.add_argument("--min-mcc", type=float, default=0.60, help="Minimum temporal MCC gate (default: 0.60)")
    p_trn.add_argument("--max-benign-fpr", type=float, default=0.005, help="Max temporal benign FPR (default: 0.005)")
    p_trn.add_argument("--max-latency-us", type=float, default=50.0, help="Max single-VM p95 us (default: 50.0)")
    p_trn.add_argument(
        "--export-lgb-json",
        type=Path,
        default=None,
        help="Optional path to export LightGBM dump_model() JSON for the Go Tier 1 daemon",
    )
    p_trn.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory to persist promoted Python model artifacts",
    )
    p_trn.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    # bench
    p_bnc = subparsers.add_parser(
        "bench",
        parents=[json_parent],
        help="Benchmark Tier 1 single-VM and batch CPU scoring latency",
    )
    p_bnc.add_argument(
        "--mode",
        choices=("all", "gbdt", "cold_start", "heuristic_only"),
        default="all",
        help="Tier 1 scorer mode(s) to benchmark (default: all)",
    )
    p_bnc.add_argument("--n-iterations", type=int, default=500, help="Single-VM timing iterations (default: 500)")
    p_bnc.add_argument("--batch-size", type=int, default=256, help="Batch size per timed call (default: 256)")
    p_bnc.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    # Allow `--json` both before and after the subcommand without conflict:
    # parse known args twice if needed, or handle subparser default carefully.
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    global_json = False
    if "--json" in raw_argv:
        global_json = True
        # Leave `--json` in raw_argv so subparser accepts it too; strip any leading `--json`
        # before subcommand if placed globally.
        if raw_argv and raw_argv[0] == "--json":
            raw_argv = raw_argv[1:]

    args = parser.parse_args(raw_argv)
    as_json = bool(getattr(args, "json", False) or global_json)

    handlers = {
        "simulate": (_run_simulate, _render_simulate),
        "audit": (_run_audit, _render_audit),
        "train": (_run_train, _render_train),
        "bench": (_run_bench, _render_bench),
    }
    runner, renderer = handlers[args.command]
    code, payload = runner(args)
    _emit_output(payload, as_json=as_json, text_renderer=renderer)
    return code
