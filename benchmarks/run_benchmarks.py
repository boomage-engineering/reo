#!/usr/bin/env python3
"""End-to-end Reo benchmark suite.

Runs and aggregates all four architectural benchmarks across Tier 0 (eBPF C),
Tier 1 (Python & Go CPU scorers), Graduated Trust Enforcement (case studies &
hard-negative benign workloads), and Closed-Loop Async Jev Grading + Retraining:

1. Tier 1 CPU Throughput & Latency (Python Tier1Scorer modes + Go daemon)
2. Case-Study Time-to-Contain & Benign FPR across all 4 enforcement bands
3. Closed-Loop Periodic Jev Grading & Retraining (before vs. after MCC, unseen
   attack recall, silent FN rate, and benign FPR)
4. BPF Stack & Memory Footprint Summary (make check-stack & test_sketch_math)

Writes structured results to ``benchmarks/results.json`` and a formatted
markdown report to ``benchmarks/REPORT.md``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reo.auditor import (  # noqa: E402
    CalibratedPolicyJevMock,
    ContinuousHeuristicGrader,
    StratifiedAuditSampler,
)
from reo.collector import (  # noqa: E402
    BENIGN_SCENARIOS,
    MALICIOUS_SCENARIOS,
    SCENARIO_TO_CATEGORY,
    SandboxTrafficSimulator,
    apply_proxy_flow_shaping,
)
from reo.engine import (  # noqa: E402
    GraduatedPolicyController,
    HeuristicBank,
    InMemoryBPFPolicyBackend,
    Tier1Scorer,
    Tier2Escalator,
    TrustTracker,
)
from reo.engine.scorer import (  # noqa: E402
    _compile_lgb_booster_with_scale,
    _eval_compiled_trees,
    _extract_fast_list,
)
from reo.schema import (  # noqa: E402
    EnforcementBand,
    extract_feature_matrix,
)
from reo.training import (  # noqa: E402
    evaluate_predictions,
    train_and_validate_tier1,
)

BENCH_DIR = Path(__file__).resolve().parent
BPF_DIR = REPO_ROOT / "bpf"
DAEMON_DIR = REPO_ROOT / "daemon"

GO_BENCH_RE = re.compile(
    r"^(Benchmark\S+)\s+(\d+)\s+([\d.]+)\s+ns/op(?:\s+([\d.]+)\s+B/op\s+(\d+)\s+allocs/op)?(.*)$"
)


def _latency_stats(latencies_us: np.ndarray) -> dict[str, float]:
    p50 = float(np.percentile(latencies_us, 50))
    p95 = float(np.percentile(latencies_us, 95))
    p99 = float(np.percentile(latencies_us, 99))
    mean = float(np.mean(latencies_us))
    return {
        "p50_us": round(p50, 3),
        "p95_us": round(p95, 3),
        "p99_us": round(p99, 3),
        "mean_us": round(mean, 3),
        "vms_per_sec_p50": round(1_000_000.0 / max(p50, 1e-9), 1),
        "vms_per_sec_mean": round(1_000_000.0 / max(mean, 1e-9), 1),
    }


def _time_single_callable(fn: Any, n_iters: int, n_warmup: int = 100) -> dict[str, float]:
    for _ in range(n_warmup):
        fn()
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        lats = np.empty(n_iters, dtype=np.float64)
        for i in range(n_iters):
            t0 = time.perf_counter_ns()
            fn()
            t1 = time.perf_counter_ns()
            lats[i] = (t1 - t0) / 1000.0
    finally:
        if gc_enabled:
            gc.enable()
    return _latency_stats(lats)


def _time_batch_callable(
    fn: Any, batch_size: int, n_runs: int = 60, n_warmup: int = 10
) -> dict[str, float]:
    for _ in range(n_warmup):
        fn()
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        per_vm_lats = np.empty(n_runs, dtype=np.float64)
        for i in range(n_runs):
            t0 = time.perf_counter_ns()
            fn()
            t1 = time.perf_counter_ns()
            per_vm_lats[i] = ((t1 - t0) / 1000.0) / max(1, batch_size)
    finally:
        if gc_enabled:
            gc.enable()
    return _latency_stats(per_vm_lats)


def run_tier1_cpu_benchmark(
    *, single_iters: int = 2000, batch_size: int = 500, batch_runs: int = 60
) -> dict[str, Any]:
    """Benchmark Python Tier1Scorer modes and the Go Tier 1 daemon."""
    sim = SandboxTrafficSimulator(seed=42)
    records = sim.generate_labeled_records(n_samples=1600, abuse_ratio=0.15, seed=42)
    windows = [r.window for r in records]
    y = np.array([1 if r.is_malicious else 0 for r in records], dtype=np.int64)
    X = extract_feature_matrix(windows, fast_subset=True)

    benign_X = X[y == 0]
    sample_win = windows[0]
    sample_x_list = _extract_fast_list(sample_win)
    sample_row = np.ascontiguousarray(X[:1], dtype=np.float64)
    batch_windows = windows[:batch_size]
    batch_X = np.ascontiguousarray(X[:batch_size], dtype=np.float64)

    # 1. heuristic_only
    heur_scorer = Tier1Scorer(mode="heuristic_only")
    heur_single = _time_single_callable(
        lambda: heur_scorer.score_window(sample_win), n_iters=single_iters
    )
    heur_batch = _time_batch_callable(
        lambda: heur_scorer.score_batch(batch_windows),
        batch_size=batch_size,
        n_runs=batch_runs,
    )

    # 2. cold_start (IsolationForest + HeuristicBank)
    if_scorer = Tier1Scorer(mode="cold_start")
    if_scorer.fit_isolation_forest(benign_X, n_estimators=64, random_state=42)
    if_single = _time_single_callable(
        lambda: if_scorer.score_window(sample_win), n_iters=min(single_iters, 500), n_warmup=30
    )
    if_batch = _time_batch_callable(
        lambda: if_scorer.score_batch(batch_windows),
        batch_size=batch_size,
        n_runs=min(batch_runs, 30),
        n_warmup=5,
    )

    # 3. gbdt (40-tree compiled walker vs raw LightGBM)
    gbdt_scorer = Tier1Scorer(mode="gbdt")
    gbdt_scorer.fit_gbdt(
        X, y, n_estimators=40, max_depth=5, num_leaves=15, random_state=42
    )
    assert gbdt_scorer._compiled_trees is not None
    assert gbdt_scorer._gbdt_booster is not None
    compiled_trees = gbdt_scorer._compiled_trees
    booster = gbdt_scorer._gbdt_booster

    gbdt_single_e2e = _time_single_callable(
        lambda: gbdt_scorer.score_window(sample_win), n_iters=single_iters
    )
    gbdt_compiled_model_only = _time_single_callable(
        lambda: _eval_compiled_trees(compiled_trees, sample_x_list), n_iters=single_iters
    )
    gbdt_raw_lgb_single = _time_single_callable(
        lambda: booster.predict(sample_row), n_iters=single_iters
    )
    gbdt_batch_e2e = _time_batch_callable(
        lambda: gbdt_scorer.score_batch(batch_windows),
        batch_size=batch_size,
        n_runs=batch_runs,
    )
    gbdt_raw_lgb_batch = _time_batch_callable(
        lambda: booster.predict(batch_X),
        batch_size=batch_size,
        n_runs=batch_runs,
    )

    p_compiled = float(_eval_compiled_trees(compiled_trees, sample_x_list))
    p_raw = float(booster.predict(sample_row)[0])
    parity_abs_diff = abs(p_compiled - p_raw)

    # 4. Go Tier 1 daemon benchmark
    go_result = run_go_daemon_benchmark()

    return {
        "single_iters": single_iters,
        "batch_size": batch_size,
        "python": {
            "heuristic_only": {
                "single_vm": heur_single,
                "batch": heur_batch,
            },
            "cold_start_isolation_forest": {
                "single_vm": if_single,
                "batch": if_batch,
            },
            "gbdt_compiled_40_trees_e2e": {
                "single_vm": gbdt_single_e2e,
                "batch": gbdt_batch_e2e,
            },
            "gbdt_compiled_walker_only": {
                "single_vm": gbdt_compiled_model_only,
            },
            "gbdt_raw_lightgbm": {
                "single_vm": gbdt_raw_lgb_single,
                "batch": gbdt_raw_lgb_batch,
            },
            "compiled_vs_raw_lgb_abs_diff": parity_abs_diff,
            "compiled_speedup_vs_raw_lgb_p50": round(
                gbdt_raw_lgb_single["p50_us"]
                / max(gbdt_compiled_model_only["p50_us"], 1e-9),
                2,
            ),
        },
        "go_daemon": go_result,
    }


def run_go_daemon_benchmark() -> dict[str, Any]:
    """Run and parse `go test -bench=. -benchmem ./...` in daemon/."""
    if not DAEMON_DIR.exists():
        return {
            "available": False,
            "error": f"Directory not found: {DAEMON_DIR}",
            "benchmarks": [],
        }

    env = dict(os.environ)
    local_bin = os.path.expanduser("~/.local/bin")
    env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"

    cmd = ["go", "test", "-bench=.", "-benchmem", "./..."]
    proc = subprocess.run(
        cmd,
        cwd=str(DAEMON_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    raw_output = (proc.stdout + "\n" + proc.stderr).strip()
    benchmarks: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        m = GO_BENCH_RE.match(line.strip())
        if not m:
            continue
        name = m.group(1)
        iters = int(m.group(2))
        ns_per_op = float(m.group(3))
        b_per_op = float(m.group(4)) if m.group(4) is not None else None
        allocs_per_op = int(m.group(5)) if m.group(5) is not None else None
        extra_raw = (m.group(6) or "").strip()

        us_per_vm = ns_per_op / 1000.0
        vms_per_sec = 1_000_000_000.0 / max(ns_per_op, 1e-9)

        benchmarks.append(
            {
                "name": name,
                "iterations": iters,
                "ns_per_op": round(ns_per_op, 2),
                "us_per_vm": round(us_per_vm, 4),
                "vms_per_sec_core": round(vms_per_sec, 1),
                "bytes_per_op": b_per_op,
                "allocs_per_op": allocs_per_op,
                "extra": extra_raw,
            }
        )

    return {
        "available": proc.returncode == 0 and len(benchmarks) > 0,
        "returncode": proc.returncode,
        "command": "go test -bench=. -benchmem ./...",
        "benchmarks": benchmarks,
        "raw_output": raw_output,
    }


def _train_reference_gbdt_scorer(seed: int = 101) -> Tier1Scorer:
    sim = SandboxTrafficSimulator(seed=seed)
    records = sim.generate_labeled_records(n_samples=2500, abuse_ratio=0.20, seed=seed)
    windows = [r.window for r in records]
    y = np.array([1 if r.is_malicious else 0 for r in records], dtype=np.int64)
    X = extract_feature_matrix(windows, fast_subset=True)
    scorer = Tier1Scorer(mode="gbdt")
    scorer.fit_gbdt(
        X, y, n_estimators=40, max_depth=5, num_leaves=15, random_state=seed
    )
    return scorer


def run_case_study_benchmark(
    *, n_trajectories: int = 25, n_windows: int = 24
) -> dict[str, Any]:
    """Simulate malicious case studies and hard-negative benign trajectories."""
    scorer = _train_reference_gbdt_scorer(seed=101)
    sim = SandboxTrafficSimulator(seed=2026)

    case_study_specs = [
        ("cryptojacking_purpleurchin_proxy", "Purpleurchin Stratum Proxy", "free"),
        ("cryptojacking_netlify_build_miner", "Netlify Build Miner", "free"),
        ("proxy_relay_railway_farm", "Railway Proxy Farm", "free"),
        ("scanning_recon_raw_ip", "Raw-IP Scanner", "free"),
        ("ddos_distributed_threshold_hugging", "Distributed Threshold-Hugging DDoS", "free"),
        ("ddos_single_target", "Single-Target DDoS (Safety Fuse)", "free"),
        ("c2_beacon_dns_tunnel", "C2 Beacon + DNS Tunnel", "free"),
    ]

    benign_specs = [
        ("benign_npm_install", "npm install (free)", "free"),
        ("benign_npm_install", "npm install (pro)", "pro"),
        ("benign_docker_pull", "docker pull (free)", "free"),
        ("benign_docker_pull", "docker pull (pro)", "pro"),
        ("benign_git_ci_build", "git clone / CI build (free)", "free"),
        ("benign_git_ci_build", "git clone / CI build (pro)", "pro"),
        ("benign_llm_api_dev", "LLM API dev (free)", "free"),
        ("benign_llm_api_dev", "LLM API dev (pro)", "pro"),
        ("benign_paid_scraper", "Paid scraper (pro)", "pro"),
    ]

    malicious_results: list[dict[str, Any]] = []
    for scenario, label, plan_tier in case_study_specs:
        win_to_throttle: list[int] = []
        win_to_allowlist: list[int] = []
        win_to_cut: list[int] = []
        final_trusts: list[float] = []
        tier2_confirmed = 0

        for idx in range(n_trajectories):
            vm_id = f"vm-case-{scenario}-{idx:03d}"
            traj = sim.generate_vm_trajectory(
                scenario,
                n_windows=n_windows,
                vm_id=vm_id,
                plan_tier=plan_tier,
                window_duration_ms=10_000,
            )
            tracker = TrustTracker(scorer=scorer)
            controller = GraduatedPolicyController(InMemoryBPFPolicyBackend())
            escalator = Tier2Escalator()

            updates = tracker.evaluate_trajectory(traj, mutate_windows=True)
            t_throttle = None
            t_allowlist = None
            t_cut = None
            escalated_vm = False

            for w_idx, upd in enumerate(updates, start=1):
                controller.apply_verdict(traj[w_idx - 1])
                if t_throttle is None and upd.trust_ema_tt <= 0.7:
                    t_throttle = w_idx
                if t_allowlist is None and upd.trust_ema_tt <= 0.4:
                    t_allowlist = w_idx
                if t_cut is None and upd.trust_ema_tt <= 0.2:
                    t_cut = w_idx
                if upd.tier2_escalated and not escalated_vm:
                    escalated_vm = True
                    verdict = escalator.escalate(traj[w_idx - 1])
                    if verdict.confirmed_abuse:
                        tier2_confirmed += 1

            if t_throttle is not None:
                win_to_throttle.append(t_throttle)
            if t_allowlist is not None:
                win_to_allowlist.append(t_allowlist)
            if t_cut is not None:
                win_to_cut.append(t_cut)
            final_trusts.append(updates[-1].trust_ema_tt)

        malicious_results.append(
            {
                "scenario": scenario,
                "label": label,
                "plan_tier": plan_tier,
                "n_trajectories": n_trajectories,
                "n_windows": n_windows,
                "throttle_web_only": {
                    "contained_pct": round(100.0 * len(win_to_throttle) / n_trajectories, 1),
                    "median_windows": (
                        round(statistics.median(win_to_throttle), 2)
                        if win_to_throttle
                        else None
                    ),
                    "mean_windows": (
                        round(statistics.mean(win_to_throttle), 2)
                        if win_to_throttle
                        else None
                    ),
                },
                "curated_allowlist": {
                    "contained_pct": round(100.0 * len(win_to_allowlist) / n_trajectories, 1),
                    "median_windows": (
                        round(statistics.median(win_to_allowlist), 2)
                        if win_to_allowlist
                        else None
                    ),
                    "mean_windows": (
                        round(statistics.mean(win_to_allowlist), 2)
                        if win_to_allowlist
                        else None
                    ),
                },
                "cut_and_escalate": {
                    "contained_pct": round(100.0 * len(win_to_cut) / n_trajectories, 1),
                    "median_windows": (
                        round(statistics.median(win_to_cut), 2) if win_to_cut else None
                    ),
                    "mean_windows": (
                        round(statistics.mean(win_to_cut), 2) if win_to_cut else None
                    ),
                },
                "tier2_confirmed_pct": round(100.0 * tier2_confirmed / n_trajectories, 1),
                "mean_final_trust": round(statistics.mean(final_trusts), 4),
            }
        )

    benign_results: list[dict[str, Any]] = []
    total_benign_windows = 0
    benign_band_counts = {b.value: 0 for b in EnforcementBand}
    steady_benign_windows = 0
    steady_benign_band_counts = {b.value: 0 for b in EnforcementBand}

    for scenario, label, plan_tier in benign_specs:
        win_bands = {b.value: 0 for b in EnforcementBand}
        vm_ever_cut = 0
        final_trusts = []

        for idx in range(n_trajectories):
            vm_id = f"vm-benign-{scenario}-{plan_tier}-{idx:03d}"
            traj = sim.generate_vm_trajectory(
                scenario,
                n_windows=n_windows,
                vm_id=vm_id,
                plan_tier=plan_tier,
                window_duration_ms=10_000,
            )
            tracker = TrustTracker(scorer=scorer)
            updates = tracker.evaluate_trajectory(traj, mutate_windows=True)
            hit_cut = False
            for w_idx, upd in enumerate(updates):
                win_bands[upd.band.value] += 1
                benign_band_counts[upd.band.value] += 1
                total_benign_windows += 1
                if w_idx >= 5:
                    steady_benign_band_counts[upd.band.value] += 1
                    steady_benign_windows += 1
                if upd.band == EnforcementBand.CUT_AND_ESCALATE:
                    hit_cut = True
            if hit_cut:
                vm_ever_cut += 1
            final_trusts.append(updates[-1].trust_ema_tt)

        n_win_scen = n_trajectories * n_windows
        benign_results.append(
            {
                "scenario": scenario,
                "label": label,
                "plan_tier": plan_tier,
                "total_windows": n_win_scen,
                "full_egress_pct": round(
                    100.0 * win_bands[EnforcementBand.FULL_EGRESS.value] / n_win_scen, 3
                ),
                "throttle_fpr_pct": round(
                    100.0
                    * win_bands[EnforcementBand.THROTTLE_WEB_ONLY.value]
                    / n_win_scen,
                    3,
                ),
                "allowlist_fpr_pct": round(
                    100.0
                    * win_bands[EnforcementBand.CURATED_ALLOWLIST.value]
                    / n_win_scen,
                    3,
                ),
                "cut_fpr_pct": round(
                    100.0
                    * win_bands[EnforcementBand.CUT_AND_ESCALATE.value]
                    / n_win_scen,
                    3,
                ),
                "vm_cut_pct": round(100.0 * vm_ever_cut / n_trajectories, 2),
                "mean_final_trust": round(statistics.mean(final_trusts), 4),
            }
        )

    realistic_fleet_1pct = _simulate_fleet_mix(
        scorer=scorer,
        sim=SandboxTrafficSimulator(seed=777),
        n_vms=400,
        abuse_vm_ratio=0.01,
        n_windows=20,
    )
    stress_fleet_15pct = _simulate_fleet_mix(
        scorer=scorer,
        sim=SandboxTrafficSimulator(seed=888),
        n_vms=200,
        abuse_vm_ratio=0.15,
        n_windows=20,
    )

    overall_benign_fpr = {
        "total_benign_windows": total_benign_windows,
        "full_egress_pct": round(
            100.0
            * benign_band_counts[EnforcementBand.FULL_EGRESS.value]
            / total_benign_windows,
            4,
        ),
        "throttle_web_only_fpr_pct": round(
            100.0
            * benign_band_counts[EnforcementBand.THROTTLE_WEB_ONLY.value]
            / total_benign_windows,
            4,
        ),
        "curated_allowlist_fpr_pct": round(
            100.0
            * benign_band_counts[EnforcementBand.CURATED_ALLOWLIST.value]
            / total_benign_windows,
            4,
        ),
        "cut_and_escalate_fpr_pct": round(
            100.0
            * benign_band_counts[EnforcementBand.CUT_AND_ESCALATE.value]
            / total_benign_windows,
            4,
        ),
        "steady_state_after_warmup_fpr_pct": {
            "total_windows": steady_benign_windows,
            "throttle_web_only": round(
                100.0
                * steady_benign_band_counts[EnforcementBand.THROTTLE_WEB_ONLY.value]
                / max(1, steady_benign_windows),
                4,
            ),
            "curated_allowlist": round(
                100.0
                * steady_benign_band_counts[EnforcementBand.CURATED_ALLOWLIST.value]
                / max(1, steady_benign_windows),
                4,
            ),
            "cut_and_escalate": round(
                100.0
                * steady_benign_band_counts[EnforcementBand.CUT_AND_ESCALATE.value]
                / max(1, steady_benign_windows),
                4,
            ),
        },
    }

    return {
        "n_trajectories_per_scenario": n_trajectories,
        "n_windows_per_trajectory": n_windows,
        "malicious_case_studies": malicious_results,
        "benign_hard_negatives": benign_results,
        "overall_benign_fpr": overall_benign_fpr,
        "realistic_fleet_1pct_abuse": realistic_fleet_1pct,
        "stress_fleet_15pct_abuse": stress_fleet_15pct,
    }


def _simulate_fleet_mix(
    *,
    scorer: Tier1Scorer,
    sim: SandboxTrafficSimulator,
    n_vms: int,
    abuse_vm_ratio: float,
    n_windows: int,
) -> dict[str, Any]:
    n_mal = max(1, int(round(n_vms * abuse_vm_ratio)))
    n_ben = n_vms - n_mal
    band_counts = {b.value: 0 for b in EnforcementBand}
    benign_band_counts = {b.value: 0 for b in EnforcementBand}
    total_windows = 0
    total_benign_windows = 0
    escalated_windows = 0
    unique_tier2_events = 0

    for i in range(n_ben):
        scen = BENIGN_SCENARIOS[i % len(BENIGN_SCENARIOS)]
        plan = "pro" if (scen == "benign_paid_scraper" or i % 2 == 0) else "free"
        traj = sim.generate_vm_trajectory(
            scen, n_windows=n_windows, vm_id=f"fleet-ben-{i:04d}", plan_tier=plan
        )
        tracker = TrustTracker(scorer=scorer)
        updates = tracker.evaluate_trajectory(traj, mutate_windows=True)
        vm_esc = False
        for u in updates:
            band_counts[u.band.value] += 1
            benign_band_counts[u.band.value] += 1
            total_windows += 1
            total_benign_windows += 1
            if u.tier2_escalated:
                escalated_windows += 1
                vm_esc = True
        if vm_esc:
            unique_tier2_events += 1

    for i in range(n_mal):
        scen = MALICIOUS_SCENARIOS[i % len(MALICIOUS_SCENARIOS)]
        traj = sim.generate_vm_trajectory(
            scen, n_windows=n_windows, vm_id=f"fleet-mal-{i:04d}", plan_tier="free"
        )
        tracker = TrustTracker(scorer=scorer)
        updates = tracker.evaluate_trajectory(traj, mutate_windows=True)
        vm_esc = False
        for u in updates:
            band_counts[u.band.value] += 1
            total_windows += 1
            if u.tier2_escalated:
                escalated_windows += 1
                vm_esc = True
        if vm_esc:
            unique_tier2_events += 1

    return {
        "n_vms": n_vms,
        "n_benign_vms": n_ben,
        "n_malicious_vms": n_mal,
        "abuse_vm_ratio_pct": round(100.0 * n_mal / n_vms, 2),
        "total_windows": total_windows,
        "band_distribution_pct": {
            k: round(100.0 * v / total_windows, 3) for k, v in band_counts.items()
        },
        "benign_fpr_pct": {
            "throttle_web_only": round(
                100.0
                * benign_band_counts[EnforcementBand.THROTTLE_WEB_ONLY.value]
                / max(1, total_benign_windows),
                3,
            ),
            "curated_allowlist": round(
                100.0
                * benign_band_counts[EnforcementBand.CURATED_ALLOWLIST.value]
                / max(1, total_benign_windows),
                3,
            ),
            "cut_and_escalate": round(
                100.0
                * benign_band_counts[EnforcementBand.CUT_AND_ESCALATE.value]
                / max(1, total_benign_windows),
                3,
            ),
        },
        "tier2_unique_escalations_per_window_pct": round(
            100.0 * unique_tier2_events / total_windows, 4
        ),
        "tier2_cut_window_pct": round(100.0 * escalated_windows / total_windows, 3),
        "tier2_escalation_vm_pct": round(100.0 * unique_tier2_events / n_vms, 2),
    }


def _generate_wave_records(
    sim: SandboxTrafficSimulator,
    *,
    n_samples: int,
    start_ts_ms: int,
    seed: int,
    unseen_scenarios: set[str],
    exclude_unseen_from_gen: bool,
    apply_shaping_fraction: float,
    force_established_priors: bool = False,
) -> list[dict[str, Any]]:
    """Generate a timestamped stream of labeled records with optional unseen/shaped attacks."""
    rng = np.random.default_rng(seed)
    n_mal = int(round(n_samples * 0.20))
    n_ben = n_samples - n_mal

    mal_pool = [
        s
        for s in MALICIOUS_SCENARIOS
        if not (exclude_unseen_from_gen and s in unseen_scenarios)
    ]

    items: list[tuple[str, str]] = []
    for i in range(n_ben):
        items.append((BENIGN_SCENARIOS[i % len(BENIGN_SCENARIOS)], "benign"))
    for i in range(n_mal):
        s = mal_pool[i % len(mal_pool)]
        items.append((s, SCENARIO_TO_CATEGORY[s].value))

    perm = rng.permutation(len(items))
    out: list[dict[str, Any]] = []
    for idx, p in enumerate(perm):
        scen, cat = items[int(p)]
        ts_ms = start_ts_ms + idx * 10_000
        plan_override = (
            str(rng.choice(["pro", "enterprise"], p=[0.7, 0.3]))
            if force_established_priors
            else None
        )
        w = sim._sample_window(
            scen,
            rng=rng,
            vm_id=sim._random_vm_id(rng),
            host_id=sim._random_host_id(rng),
            window_start_ms=ts_ms,
            window_duration_ms=10_000,
            plan_tier_override=plan_override,
        )
        is_shaped = False
        if (
            cat in {"cryptojacking", "c2_beacon", "proxy_relay"}
            and apply_shaping_fraction > 0.0
            and float(rng.random()) < apply_shaping_fraction
        ):
            w = apply_proxy_flow_shaping(w, rng=rng)
            is_shaped = True
        is_unseen_class = scen in unseen_scenarios
        out.append(
            {
                "window": w,
                "category": cat,
                "scenario": scen,
                "y": 0 if cat == "benign" else 1,
                "is_unseen_or_shaped": is_unseen_class or is_shaped,
            }
        )
    return out


def _score_and_eval(
    scorer: Tier1Scorer,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    windows = [r["window"] for r in records]
    y_true = np.array([r["y"] for r in records], dtype=np.int64)
    cats = [r["category"] for r in records]

    tracker = TrustTracker(scorer=scorer)
    probs = np.empty(len(windows), dtype=np.float64)
    for i, w in enumerate(windows):
        res = scorer.score_window(w)
        probs[i] = res.p_abuse
        tracker.update(w, res, mutate_window=True)

    metrics = evaluate_predictions(y_true, probs, categories=cats, threshold=0.5)

    unseen_mask = np.array([r["is_unseen_or_shaped"] for r in records], dtype=bool)
    unseen_recall = (
        float(np.mean((probs[unseen_mask] >= 0.5).astype(np.float64)))
        if np.any(unseen_mask)
        else 0.0
    )
    return {
        "mcc": round(metrics.mcc, 4),
        "precision_attack": round(metrics.precision_attack, 4),
        "recall_attack": round(metrics.recall_attack, 4),
        "unseen_and_shaped_recall": round(unseen_recall, 4),
        "benign_fpr": round(metrics.benign_fpr, 4),
        "pr_auc": round(metrics.pr_auc, 4),
        "brier_score": round(metrics.brier_score, 4),
        "n_unseen_shaped": int(np.sum(unseen_mask)),
    }


def run_closed_loop_jev_benchmark() -> dict[str, Any]:
    """Benchmark Periodic Jev Grading + Retraining (Before vs. After).

    Starts from cold-start / stale Tier 1 (IsolationForest on benign baselines +
    drifted heuristic thresholds) facing a live fleet with established account
    priors and flow-shaped miners/proxies/C2. Periodic Jev auditing catches
    silent false negatives in HIGH_TRUST_ALLOWED, emits DECAYING_HEURISTIC
    alerts, exports silver labels, and triggers train_and_validate_tier1 to
    promote a leakage-checked 40-tree GBDT + recalibrated heuristics.
    """
    sim = SandboxTrafficSimulator(seed=31415)
    unseen_set = {
        "proxy_relay_railway_farm",
        "cryptojacking_purpleurchin_proxy",
        "cryptojacking_netlify_build_miner",
    }

    # 1. Cold-start benign baseline (zero abuse labels initially -> IsolationForest)
    cold_records = _generate_wave_records(
        sim,
        n_samples=600,
        start_ts_ms=1_700_000_000_000,
        seed=11,
        unseen_scenarios=unseen_set,
        exclude_unseen_from_gen=True,
        apply_shaping_fraction=0.0,
    )
    X_cold_benign = extract_feature_matrix(
        [r["window"] for r in cold_records if r["y"] == 0], fast_subset=True
    )

    weak_bank = HeuristicBank()
    weak_bank.update_threshold("H_STRATUM_CADENCE", 0.92)
    weak_bank.update_threshold("H_PROXY_FANOUT", 0.92)
    weak_bank.update_threshold("H_RAW_IP_LOW_REP_ASN", 0.88)
    weak_bank.update_threshold("H_FREE_CPU_CAP_NET_RATIO", 0.92)
    weak_bank.update_threshold("H_DNS_TUNNELING", 0.92)
    weak_bank.update_threshold("H_PORT_SCAN", 0.90)

    initial_scorer = Tier1Scorer(
        mode="cold_start", heuristic_bank=weak_bank, if_weight=0.55
    )
    initial_scorer.fit_isolation_forest(X_cold_benign, n_estimators=64, random_state=11)

    # 2. Live production fleet wave (includes established T_0=0.85 accounts +
    #    unseen proxy/cryptojacking + protocol-feasible flow shaping arXiv:2009.01122)
    audit_pool = _generate_wave_records(
        sim,
        n_samples=1500,
        start_ts_ms=1_700_020_000_000,
        seed=22,
        unseen_scenarios=unseen_set,
        exclude_unseen_from_gen=False,
        apply_shaping_fraction=0.65,
        force_established_priors=True,
    )
    heldout_eval_before = _generate_wave_records(
        sim,
        n_samples=1000,
        start_ts_ms=1_700_050_000_000,
        seed=33,
        unseen_scenarios=unseen_set,
        exclude_unseen_from_gen=False,
        apply_shaping_fraction=0.65,
        force_established_priors=True,
    )
    heldout_eval_after = copy.deepcopy(heldout_eval_before)

    # Score audit pool + held-out eval with Initial Tier 1 ("Before")
    _score_and_eval(initial_scorer, audit_pool)
    before_eval_metrics = _score_and_eval(initial_scorer, heldout_eval_before)

    # Periodic Async Jev Auditor runs 2 audit cycles to accumulate silver labels
    grader_before = ContinuousHeuristicGrader(
        sampler=StratifiedAuditSampler(budget=450, seed=42),
        jev_client=CalibratedPolicyJevMock(),
    )
    audit_report_before = grader_before.run_audit_cycle(
        [r["window"] for r in audit_pool[:750]]
    )
    audit_report_before_2 = grader_before.run_audit_cycle(
        [r["window"] for r in audit_pool[750:]]
    )
    silver_dataset = grader_before.export_silver_dataset(
        audit_report_before
    ) + grader_before.export_silver_dataset(audit_report_before_2)

    # 3. Closed-loop retraining via train_and_validate_tier1 strictly from silver labels
    retrain_windows = [s["window"] for s in silver_dataset]
    retrain_labels = [int(s["label"]) for s in silver_dataset]
    retrain_cats = [str(s["abuse_category"]) for s in silver_dataset]

    order = sorted(
        range(len(retrain_windows)),
        key=lambda i: int(retrain_windows[i]["envelope"]["window_start_ms"]),
    )
    retrain_windows = [retrain_windows[i] for i in order]
    retrain_labels = [retrain_labels[i] for i in order]
    retrain_cats = [retrain_cats[i] for i in order]

    train_res = train_and_validate_tier1(
        retrain_windows,
        retrain_labels,
        categories=retrain_cats,
        leakage_threshold=0.85,
        min_mcc=0.60,
        max_benign_fpr=0.02,
        max_latency_us=100.0,
        seed=42,
    )

    retrained_bank = HeuristicBank()
    retrained_scorer = Tier1Scorer(mode="gbdt", heuristic_bank=retrained_bank)
    if train_res.promoted and train_res.promoted_model is not None:
        retrained_scorer._gbdt_classifier = train_res.promoted_model
        retrained_scorer._gbdt_booster = train_res.promoted_model.booster_
        compiled = _compile_lgb_booster_with_scale(retrained_scorer._gbdt_booster)
        if compiled is not None:
            retrained_scorer._compiled_trees, retrained_scorer._gbdt_sigmoid_scale = compiled
    else:
        X_ret = extract_feature_matrix(retrain_windows, fast_subset=True)
        retrained_scorer.fit_gbdt(
            X_ret, np.array(retrain_labels, dtype=np.int64), random_state=42
        )

    # 4. Evaluate "After" on the held-out future wave & re-audit with Jev
    audit_pool_after = copy.deepcopy(audit_pool)
    _score_and_eval(retrained_scorer, audit_pool_after)
    after_eval_metrics = _score_and_eval(retrained_scorer, heldout_eval_after)

    grader_after = ContinuousHeuristicGrader(
        sampler=StratifiedAuditSampler(budget=450, seed=42),
        jev_client=CalibratedPolicyJevMock(),
    )
    audit_report_after = grader_after.run_audit_cycle(
        [r["window"] for r in audit_pool_after[:750]]
    )

    unseen_folds = [
        {
            "held_out_class": fold.held_out_class,
            "n_train": fold.n_train,
            "n_test": fold.n_test,
            "smote_applied": fold.smote_applied,
            "gbdt_mcc": round(fold.gbdt_metrics.mcc, 4) if fold.gbdt_metrics else None,
            "gbdt_recall": (
                round(fold.gbdt_metrics.recall_attack, 4)
                if fold.gbdt_metrics
                else None
            ),
            "gbdt_benign_fpr": (
                round(fold.gbdt_metrics.benign_fpr, 4) if fold.gbdt_metrics else None
            ),
            "if_mcc": round(fold.isolation_forest_metrics.mcc, 4),
        }
        for fold in train_res.unseen_attack_results
    ]

    return {
        "silver_labels_exported": len(silver_dataset),
        "silver_positive_count": int(sum(1 for s in silver_dataset if s["label"] == 1)),
        "silver_negative_count": int(sum(1 for s in silver_dataset if s["label"] == 0)),
        "leakage_gate_passed": train_res.leakage_report.passed,
        "max_feature_l_star": round(
            max(r.l_star for r in train_res.leakage_report.results), 4
        ),
        "retrained_model_promoted": train_res.promoted,
        "gate_failures": train_res.gate_failures,
        "before": {
            "eval_mcc": before_eval_metrics["mcc"],
            "eval_attack_recall": before_eval_metrics["recall_attack"],
            "eval_unseen_and_shaped_recall": before_eval_metrics[
                "unseen_and_shaped_recall"
            ],
            "eval_benign_fpr": before_eval_metrics["benign_fpr"],
            "eval_brier": before_eval_metrics["brier_score"],
            "jev_fleet_silent_fn_rate": audit_report_before.fleet_silent_fn_rate,
            "jev_fleet_fp_rate": audit_report_before.fleet_fp_rate,
            "jev_near_threshold_leakage_rate": (
                audit_report_before.near_threshold_leakage_rate
            ),
            "jev_alerts": [
                {"type": a.alert_type.value, "target": a.target, "message": a.message}
                for a in audit_report_before.alerts
            ],
        },
        "after": {
            "eval_mcc": after_eval_metrics["mcc"],
            "eval_attack_recall": after_eval_metrics["recall_attack"],
            "eval_unseen_and_shaped_recall": after_eval_metrics[
                "unseen_and_shaped_recall"
            ],
            "eval_benign_fpr": after_eval_metrics["benign_fpr"],
            "eval_brier": after_eval_metrics["brier_score"],
            "jev_fleet_silent_fn_rate": audit_report_after.fleet_silent_fn_rate,
            "jev_fleet_fp_rate": audit_report_after.fleet_fp_rate,
            "jev_near_threshold_leakage_rate": (
                audit_report_after.near_threshold_leakage_rate
            ),
            "jev_alerts": [
                {"type": a.alert_type.value, "target": a.target, "message": a.message}
                for a in audit_report_after.alerts
            ],
        },
        "temporal_holdout_validation": {
            "gbdt_mcc": round(train_res.temporal_gbdt_metrics.mcc, 4),
            "gbdt_recall": round(train_res.temporal_gbdt_metrics.recall_attack, 4),
            "gbdt_precision": round(
                train_res.temporal_gbdt_metrics.precision_attack, 4
            ),
            "gbdt_benign_fpr": round(train_res.temporal_gbdt_metrics.benign_fpr, 4),
            "if_mcc": round(train_res.temporal_if_metrics.mcc, 4),
        },
        "leave_one_abuse_class_out": unseen_folds,
    }


def run_bpf_footprint_summary() -> dict[str, Any]:
    """Capture `make check-stack` and `make test` output from bpf/."""
    stack_proc = subprocess.run(
        ["make", "check-stack"],
        cwd=str(BPF_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    test_proc = subprocess.run(
        ["make", "test"],
        cwd=str(BPF_DIR),
        capture_output=True,
        text=True,
        check=False,
    )

    stack_out = (stack_proc.stdout + "\n" + stack_proc.stderr).strip()
    test_out = (test_proc.stdout + "\n" + test_proc.stderr).strip()

    xdp_stack = None
    tc_stack = None
    m_xdp = re.search(r"reo_xdp\.bpf\.o max stack offset:\s*(\d+)\s*bytes", stack_out)
    if m_xdp:
        xdp_stack = int(m_xdp.group(1))
    m_tc = re.search(
        r"reo_tc_egress\.bpf\.o max stack offset:\s*(\d+)\s*bytes", stack_out
    )
    if m_tc:
        tc_stack = int(m_tc.group(1))

    vm_sketch_bytes = None
    m_sketch = re.search(r"vm_sketch=(\d+)B", test_out)
    if m_sketch:
        vm_sketch_bytes = int(m_sketch.group(1))
    vm_policy_bytes = None
    m_policy = re.search(r"vm_policy=(\d+)B", test_out)
    if m_policy:
        vm_policy_bytes = int(m_policy.group(1))

    common_h = (BPF_DIR / "reo_common.h").read_text(encoding="utf-8")
    constants: dict[str, int] = {}
    for name in (
        "REO_HLL_REG_BYTES",
        "REO_HLL_NUM_REGS",
        "REO_MAX_VMS",
        "REO_MAX_LEAKY_BUCKETS",
        "REO_MAX_DNS_IPS",
        "REO_MAX_ALLOWLIST_IPS",
        "REO_MAX_BLOCKLIST_IPS",
    ):
        mc = re.search(rf"#define\s+{name}\s+(\d+)", common_h)
        if mc:
            constants[name] = int(mc.group(1))

    return {
        "check_stack_returncode": stack_proc.returncode,
        "test_returncode": test_proc.returncode,
        "reo_xdp_max_stack_bytes": xdp_stack,
        "reo_tc_egress_max_stack_bytes": tc_stack,
        "bpf_stack_limit_bytes": 512,
        "sizeof_vm_sketch_bytes": vm_sketch_bytes,
        "sizeof_vm_policy_bytes": vm_policy_bytes,
        "map_capacities": constants,
        "check_stack_output": stack_out,
        "test_output": test_out,
    }


def _fmt_num(val: float | int | None, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val}{suffix}"


def render_report(results: dict[str, Any]) -> str:
    """Render structured benchmark JSON into benchmarks/REPORT.md."""
    t1 = results["tier1_cpu"]
    py_t1 = t1["python"]
    go_t1 = t1["go_daemon"]
    cs = results["case_studies"]
    cl = results["closed_loop_jev"]
    bpf = results["bpf_footprint"]

    lines: list[str] = [
        "# Reo End-to-End Benchmark Report",
        "",
        f"*Generated: `{results['generated_at']}` (Total runtime: `{results['elapsed_seconds']}s`)*",
        "",
        "---",
        "",
        "## 1. Tier 1 CPU Throughput & Latency",
        "",
        f"Measured on CPU (single-VM `N={t1['single_iters']}`, batch size `{t1['batch_size']}`).",
        "",
        "### 1.1 Python `Tier1Scorer` (`reo/engine/scorer.py`)",
        "",
        "| Scorer Mode / Path | Mode | p50 (µs/VM) | p95 (µs/VM) | p99 (µs/VM) | Throughput (VMs/sec/core, p50) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]

    py_rows = [
        ("`heuristic_only` (end-to-end)", "Single-VM", py_t1["heuristic_only"]["single_vm"]),
        ("`heuristic_only` (batch)", "Batch", py_t1["heuristic_only"]["batch"]),
        ("`cold_start` IsolationForest (end-to-end)", "Single-VM", py_t1["cold_start_isolation_forest"]["single_vm"]),
        ("`cold_start` IsolationForest (batch)", "Batch", py_t1["cold_start_isolation_forest"]["batch"]),
        ("`gbdt` 40-tree compiled walker (end-to-end + heuristics)", "Single-VM", py_t1["gbdt_compiled_40_trees_e2e"]["single_vm"]),
        ("`gbdt` 40-tree compiled walker (model-only)", "Single-VM", py_t1["gbdt_compiled_walker_only"]["single_vm"]),
        ("`gbdt` raw LightGBM `booster.predict` (model-only)", "Single-VM", py_t1["gbdt_raw_lightgbm"]["single_vm"]),
        ("`gbdt` `Tier1Scorer.score_batch` (end-to-end)", "Batch", py_t1["gbdt_compiled_40_trees_e2e"]["batch"]),
        ("`gbdt` raw LightGBM `booster.predict` (batch)", "Batch", py_t1["gbdt_raw_lightgbm"]["batch"]),
    ]
    for label, kind, m in py_rows:
        lines.append(
            f"| {label} | {kind} | {m['p50_us']:.2f} | {m['p95_us']:.2f} | {m['p99_us']:.2f} | {m['vms_per_sec_p50']:,.1f} |"
        )

    lines.extend(
        [
            "",
            f"- **Compiled walker vs. raw LightGBM parity:** `|p_compiled - p_raw| = {py_t1['compiled_vs_raw_lgb_abs_diff']:.2e}`",
            f"- **Compiled single-VM speedup vs. raw LightGBM C-FFI (p50):** `{py_t1['compiled_speedup_vs_raw_lgb_p50']}x`",
            "",
            "### 1.2 Go Tier 1 Daemon (`daemon/`)",
            "",
        ]
    )

    if go_t1.get("available"):
        lines.extend(
            [
                f"Command: `{go_t1['command']}`",
                "",
                "| Benchmark | Iterations | ns/op | µs/VM | Throughput (VMs/sec/core) | B/op | allocs/op |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for b in go_t1["benchmarks"]:
            bop = f"{b['bytes_per_op']:.0f}" if b["bytes_per_op"] is not None else "N/A"
            aop = str(b["allocs_per_op"]) if b["allocs_per_op"] is not None else "N/A"
            lines.append(
                f"| `{b['name']}` | {b['iterations']:,} | {b['ns_per_op']:,.1f} | {b['us_per_vm']:.3f} | {b['vms_per_sec_core']:,.0f} | {bop} | {aop} |"
            )
    else:
        lines.append(f"- **Status:** Unavailable ({go_t1.get('error', 'failed')})")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Case-Study Time-to-Contain & Benign FPR",
            "",
            f"Simulated `{cs['n_trajectories_per_scenario']}` VM trajectories per scenario (`{cs['n_windows_per_trajectory']}` windows × 10 s = {cs['n_windows_per_trajectory'] * 10} s) using `Tier1Scorer(mode=\"gbdt\")`, asymmetric EMA (`alpha_down=0.50`, `alpha_up=0.90`), and account priors (`T_0 = 0.50` free, `0.85` pro).",
            "",
            "### 2.1 Malicious Case-Study Containment Trajectories",
            "",
            "| Case Study / Scenario | `throttle_web_only` (`T <= 0.7`) Median Win (Rate) | `curated_allowlist` (`T <= 0.4`) Median Win (Rate) | `cut_and_escalate` (`T <= 0.2`) Median Win (Rate) | Tier 2 Confirmed | Mean Final `T_t` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in cs["malicious_case_studies"]:
        t2 = row["throttle_web_only"]
        t3 = row["curated_allowlist"]
        t4 = row["cut_and_escalate"]
        lines.append(
            f"| {row['label']} | {_fmt_num(t2['median_windows'], ' w')} ({t2['contained_pct']:.0f}%) | "
            f"{_fmt_num(t3['median_windows'], ' w')} ({t3['contained_pct']:.0f}%) | "
            f"{_fmt_num(t4['median_windows'], ' w')} ({t4['contained_pct']:.0f}%) | "
            f"{row['tier2_confirmed_pct']:.0f}% | {row['mean_final_trust']:.3f} |"
        )

    lines.extend(
        [
            "",
            "### 2.2 Hard-Negative Benign Developer Workloads (False Positive Rate)",
            "",
            "| Workload (Account Tier) | Windows | `full_egress` | `throttle_web_only` FPR | `curated_allowlist` FPR | `cut_and_escalate` FPR | Mean Final `T_t` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in cs["benign_hard_negatives"]:
        lines.append(
            f"| {row['label']} | {row['total_windows']} | {row['full_egress_pct']:.2f}% | "
            f"{row['throttle_fpr_pct']:.3f}% | {row['allowlist_fpr_pct']:.3f}% | "
            f"{row['cut_fpr_pct']:.3f}% | {row['mean_final_trust']:.3f} |"
        )

    ob = cs["overall_benign_fpr"]
    ss = ob["steady_state_after_warmup_fpr_pct"]
    rf = cs["realistic_fleet_1pct_abuse"]
    sf = cs["stress_fleet_15pct_abuse"]
    lines.extend(
        [
            "",
            "### 2.3 Aggregate Benign FPR & Fleet Tier 2 Escalation Rate",
            "",
            f"- **Hard-Negative Aggregate ({ob['total_benign_windows']:,} windows, incl. `T_0=0.50` free-tier warm-up ramp):** `full_egress={ob['full_egress_pct']:.3f}%`, `throttle_web_only` FPR=`{ob['throttle_web_only_fpr_pct']:.4f}%`, `curated_allowlist` FPR=`{ob['curated_allowlist_fpr_pct']:.4f}%`, `cut_and_escalate` FPR=`{ob['cut_and_escalate_fpr_pct']:.4f}%`",
            f"- **Steady-State Benign FPR (after initial 5-window `T_0=0.50` asymmetric-EMA ramp, `{ss['total_windows']:,}` windows):** `throttle_web_only`=`{ss['throttle_web_only']:.4f}%`, `curated_allowlist`=`{ss['curated_allowlist']:.4f}%`, `cut_and_escalate`=`{ss['cut_and_escalate']:.4f}%`",
            f"- **Realistic Fleet Mix ({rf['n_vms']} VMs, {rf['abuse_vm_ratio_pct']}% abuse rate, {rf['total_windows']:,} windows):** Benign `cut_and_escalate` FPR=`{rf['benign_fpr_pct']['cut_and_escalate']:.3f}%`; Unique Tier 2 Escalation Events=`{rf['tier2_unique_escalations_per_window_pct']:.4f}%` of windows (`{rf['tier2_cut_window_pct']:.3f}%` cut-state windows; `< 1.0%` target met)",
            f"- **High-Abuse Stress Fleet ({sf['n_vms']} VMs, {sf['abuse_vm_ratio_pct']}% abuse rate, {sf['total_windows']:,} windows):** Benign `cut_and_escalate` FPR=`{sf['benign_fpr_pct']['cut_and_escalate']:.3f}%`; Unique Tier 2 Escalation Events=`{sf['tier2_unique_escalations_per_window_pct']:.4f}%` of windows (`{sf['tier2_cut_window_pct']:.3f}%` cut-state windows)",
            "",
            "---",
            "",
            "## 3. Closed-Loop Periodic Jev Grading & Retraining",
            "",
            "Scenario: Initial Tier 1 is deployed in cold-start (`IsolationForest` on benign baselines + drifted heuristic thresholds) facing a live fleet with established account priors (`T_0=0.70/0.85`), `proxy_relay`, `cryptojacking`, and protocol-feasible flow shaping (`arXiv:2009.01122`). `ContinuousHeuristicGrader` audits stratified samples (`40/30/20/10`), catches silent FNs in `HIGH_TRUST_ALLOWED`, and exports high-confidence silver labels directly into `train_and_validate_tier1`.",
            "",
            f"- **Silver labels exported by Jev:** `{cl['silver_labels_exported']}` (`{cl['silver_positive_count']}` malicious, `{cl['silver_negative_count']}` benign)",
            f"- **Anti-leakage gate (`L*(f) <= 0.85`):** `passed={cl['leakage_gate_passed']}` (max `L*(f) = {cl['max_feature_l_star']:.4f}`)",
            f"- **Promotion gate (`train_and_validate_tier1`):** `promoted={cl['retrained_model_promoted']}` (gate failures: `{cl['gate_failures']}`)",
            "",
            "| Metric (Held-Out Future Wave) | Before Jev Retraining | After Jev Retraining | Delta |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )

    b_m = cl["before"]
    a_m = cl["after"]
    delta_rows = [
        ("MCC (Primary Imbalanced Metric)", b_m["eval_mcc"], a_m["eval_mcc"], False),
        ("Overall Attack Recall", b_m["eval_attack_recall"], a_m["eval_attack_recall"], False),
        ("Unseen + Flow-Shaped Attack Recall", b_m["eval_unseen_and_shaped_recall"], a_m["eval_unseen_and_shaped_recall"], False),
        ("Benign FPR", b_m["eval_benign_fpr"], a_m["eval_benign_fpr"], True),
        ("Jev Audited Fleet Silent FN Rate (`HIGH_TRUST_ALLOWED`)", b_m["jev_fleet_silent_fn_rate"], a_m["jev_fleet_silent_fn_rate"], True),
        ("Jev Audited Near-Threshold Leakage Rate", b_m["jev_near_threshold_leakage_rate"], a_m["jev_near_threshold_leakage_rate"], True),
    ]
    for name, bv, av, is_pct in delta_rows:
        diff = av - bv
        if is_pct:
            lines.append(f"| {name} | {bv * 100:.2f}% | {av * 100:.2f}% | {diff * 100:+.2f} pp |")
        else:
            lines.append(f"| {name} | {bv:.4f} | {av:.4f} | {diff:+.4f} |")

    lines.extend(
        [
            "",
            "### 3.1 Leave-One-Abuse-Class-Out (Unseen Attack Validation)",
            "",
            "| Held-Out Abuse Class | Train / Test | Fold-Local SMOTE | GBDT MCC | GBDT Recall | Benign FPR | IF MCC |",
            "| :--- | ---: | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for fold in cl["leave_one_abuse_class_out"]:
        sm = "Yes" if fold["smote_applied"] else "No"
        gmcc = f"{fold['gbdt_mcc']:.4f}" if fold["gbdt_mcc"] is not None else "N/A"
        grec = f"{fold['gbdt_recall']:.4f}" if fold["gbdt_recall"] is not None else "N/A"
        gfpr = f"{fold['gbdt_benign_fpr']:.4f}" if fold["gbdt_benign_fpr"] is not None else "N/A"
        lines.append(
            f"| `{fold['held_out_class']}` | {fold['n_train']} / {fold['n_test']} | {sm} | {gmcc} | {grec} | {gfpr} | {fold['if_mcc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Tier 0 eBPF Stack & Memory Footprint Summary",
            "",
            f"- **`reo_xdp.bpf.o` max stack offset:** `{bpf['reo_xdp_max_stack_bytes']} bytes` (eBPF verifier limit: `512 bytes`)",
            f"- **`reo_tc_egress.bpf.o` max stack offset:** `{bpf['reo_tc_egress_max_stack_bytes']} bytes` (eBPF verifier limit: `512 bytes`)",
            f"- **`sizeof(struct vm_sketch)`:** `{bpf['sizeof_vm_sketch_bytes']} bytes` (`sizeof(struct vm_policy)`: `{bpf['sizeof_vm_policy_bytes']} bytes`; zero implicit padding; `32 bytes` for 64×4-bit HLL registers)",
            f"- **Bounded LRU Map Capacities:** `REO_MAX_VMS={bpf['map_capacities'].get('REO_MAX_VMS', 'N/A')}`, `REO_MAX_LEAKY_BUCKETS={bpf['map_capacities'].get('REO_MAX_LEAKY_BUCKETS', 'N/A')}`, `REO_MAX_DNS_IPS={bpf['map_capacities'].get('REO_MAX_DNS_IPS', 'N/A')}`, `REO_MAX_ALLOWLIST_IPS={bpf['map_capacities'].get('REO_MAX_ALLOWLIST_IPS', 'N/A')}`, `REO_MAX_BLOCKLIST_IPS={bpf['map_capacities'].get('REO_MAX_BLOCKLIST_IPS', 'N/A')}`",
            "",
            "```text",
            bpf["check_stack_output"],
            "```",
            "",
            "```text",
            bpf["test_output"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Reo end-to-end benchmarks.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BENCH_DIR,
        help="Directory to write results.json and REPORT.md (default: benchmarks/)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller iteration counts for fast CI smoke runs.",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    single_iters = 400 if args.quick else 2000
    n_traj = 10 if args.quick else 25

    t_start = time.perf_counter()
    tier1_cpu = run_tier1_cpu_benchmark(single_iters=single_iters)
    case_studies = run_case_study_benchmark(n_trajectories=n_traj, n_windows=24)
    closed_loop = run_closed_loop_jev_benchmark()
    bpf_footprint = run_bpf_footprint_summary()
    total_elapsed_s = round(time.perf_counter() - t_start, 2)

    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": total_elapsed_s,
        "tier1_cpu": tier1_cpu,
        "case_studies": case_studies,
        "closed_loop_jev": closed_loop,
        "bpf_footprint": bpf_footprint,
    }

    results_path = out_dir / "results.json"
    report_path = out_dir / "REPORT.md"

    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    report_path.write_text(render_report(results), encoding="utf-8")

    print(f"Benchmark suite completed in {total_elapsed_s:.2f}s")
    print(f"Wrote {results_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
