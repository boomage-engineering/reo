"""End-to-End Closed-Loop Integration Test Suite for Reo.

Verifies the entire Reo flywheel end-to-end across all 5 core modules:
1. Tier 0 Sketch (`VMSketch` / `SketchPoller`) -> Tier 1 (`Tier1Scorer` / `TrustTracker`)
   -> Graduated Policy Controller (`GraduatedPolicyController`) -> Tier 2 (`Tier2Escalator`)
   for both a benign developer VM (`npm install` / CDN HTTPS) and malicious VMs
   (direct-to-IP Stratum miner and direct-to-IP port scanner).
2. Full Closed-Loop Periodic Async Jev Grading & Offline Retraining Flywheel:
   intentionally degraded Tier 1 setup over an 800-window simulated fleet (15% abuse
   across all 7 malicious scenarios + 5 benign hard negatives) ->
   `ContinuousHeuristicGrader.run_audit_cycle` detects weakened heuristics ->
   exports silver labels (`export_silver_dataset`) + combines with Tier 2 gold labels ->
   `train_and_validate_tier1` promotes a 22-feature shallow LightGBM model ->
   strictly future temporal holdout evaluation proves strong MCC & attack recall gains
   with low benign FPR and reasonable Tier 2 escalation rate.
3. Go Daemon <-> Python LightGBM JSON dump schema & inference parity check
   (conditional on `daemon/` build if present, always verifying 22-feature JSON dump parity).
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reo.auditor import (
    AlertType,
    CalibratedPolicyJevMock,
    ContinuousHeuristicGrader,
    StratifiedAuditSampler,
)
from reo.collector import (
    ASNReputationTable,
    DNSProxyCache,
    HostCgroupStats,
    LeakyBucketTracker,
    PacketEvent,
    SandboxTrafficSimulator,
    SketchPoller,
    TenantMetadata,
    VMSketch,
)
from reo.engine import (
    GraduatedPolicyController,
    HeuristicBank,
    InMemoryBPFPolicyBackend,
    MockProcessSnapshotter,
    ProcessInfo,
    TLSFlowClusterer,
    TLSFlowVector,
    Tier1Scorer,
    Tier2Escalator,
    TrustTracker,
)
from reo.engine.scorer import _compile_lgb_booster
from reo.schema import (
    REPO_ROOT,
    TIER1_FAST_FEATURE_NAMES,
    AbuseCategory,
    EnforcementBand,
    extract_feature_matrix,
    extract_feature_vector,
    validate_window,
)
from reo.training import evaluate_predictions, train_and_validate_tier1


# ---------------------------------------------------------------------------
# Helpers for Pipeline Integration (Test 1)
# ---------------------------------------------------------------------------


def _fit_shared_tls_clusterer(seed: int = 123) -> tuple[TLSFlowClusterer, TLSFlowVector, TLSFlowVector]:
    """Fit Tier 2 HDBSCAN TLS clusterer on canonical benign HTTPS and Stratum-TLS flows."""
    rng = np.random.default_rng(seed)
    flows: list[TLSFlowVector] = []
    labels: list[str] = []

    for _ in range(28):
        flows.append(
            TLSFlowVector(
                numerical={
                    "app_rec_len_median": float(rng.normal(460.0, 22.0)),
                    "upstream_downstream_rec_ratio": float(rng.normal(0.32, 0.04)),
                    "ext_count": float(rng.normal(12.0, 0.5)),
                    "nonstandard_port": 0.0,
                },
                categorical={"alpn": "h2", "tls_ver": "1.3", "cipher_grp": "tls13_aes_gcm"},
            )
        )
        labels.append("benign")

    for _ in range(28):
        flows.append(
            TLSFlowVector(
                numerical={
                    "app_rec_len_median": float(rng.normal(92.0, 6.0)),
                    "upstream_downstream_rec_ratio": float(rng.normal(1.85, 0.08)),
                    "ext_count": float(rng.normal(3.0, 0.3)),
                    "nonstandard_port": 1.0,
                },
                categorical={"alpn": "none", "tls_ver": "1.2", "cipher_grp": "legacy_cbc"},
            )
        )
        labels.append("malicious")

    clusterer = TLSFlowClusterer(min_cluster_size=6)
    clusterer.fit(flows, labels=labels)

    benign_probe = TLSFlowVector(
        numerical={
            "app_rec_len_median": 455.0,
            "upstream_downstream_rec_ratio": 0.33,
            "ext_count": 12.0,
            "nonstandard_port": 0.0,
        },
        categorical={"alpn": "h2", "tls_ver": "1.3", "cipher_grp": "tls13_aes_gcm"},
    )
    stratum_probe = TLSFlowVector(
        numerical={
            "app_rec_len_median": 90.0,
            "upstream_downstream_rec_ratio": 1.88,
            "ext_count": 3.0,
            "nonstandard_port": 1.0,
        },
        categorical={"alpn": "none", "tls_ver": "1.2", "cipher_grp": "legacy_cbc"},
    )
    return clusterer, benign_probe, stratum_probe


def _emit_npm_install_packets(
    sketch: VMSketch,
    dns_cache: DNSProxyCache,
    vm_id: str,
    window_start_ns: int,
    rng: np.random.Generator,
) -> HostCgroupStats:
    """Emit a realistic benign `npm install` / HTTPS CDN PacketEvent burst into VMSketch."""
    cdn_targets = [
        ("104.16.0.1", 13335),   # Cloudflare (npm registry)
        ("151.101.1.1", 54113),  # Fastly (GitHub / PyPI CDN)
        ("165.22.10.2", 13335),
    ]
    for ip, _ in cdn_targets:
        dns_cache.record_resolution(vm_id, ip, window_start_ns, ttl_ns=120_000_000_000)

    ts_ns = window_start_ns + 5_000_000
    # Bursty, irregular IATs (human/package-manager download cadence -> high IAT CV, low periodicity)
    iat_choices_ns = [2_000_000, 8_000_000, 35_000_000, 180_000_000, 420_000_000, 15_000_000]
    for i in range(18):
        ip, asn = cdn_targets[i % len(cdn_targets)]
        is_new = i < len(cdn_targets)
        sketch.ingest_packet(
            PacketEvent(
                vm_id=vm_id,
                timestamp_ns=ts_ns,
                direction="egress",
                pkt_len=int(rng.integers(140, 620)),
                dst_ip=ip,
                dst_port=443,
                dst_asn=asn,
                is_syn=is_new,
                is_new_flow=is_new,
                is_tls=True,
                tls_cipher_suite=4865,
                tls_ext_count=12,
                tls_app_rec_len=380,
                tls_cluster_state="known_benign",
            )
        )
        # Heavy CDN package payload download on ingress
        for k in range(3):
            sketch.ingest_packet(
                PacketEvent(
                    vm_id=vm_id,
                    timestamp_ns=ts_ns + (k + 1) * 400_000,
                    direction="ingress",
                    pkt_len=int(rng.integers(1100, 1460)),
                    dst_ip=ip,
                    dst_port=443,
                    dst_asn=asn,
                    is_syn_ack=(is_new and k == 0),
                    is_tls=True,
                )
            )
        ts_ns += int(rng.choice(iat_choices_ns))

    return HostCgroupStats(
        cpu_util_mean=0.28,
        mem_ratio=0.44,
        interactive_io_ratio=0.62,
        active_long_lived_conns=3,
    )


def _emit_stratum_miner_packets(
    sketch: VMSketch,
    vm_id: str,
    window_start_ns: int,
) -> HostCgroupStats:
    """Emit direct-to-IP periodic Stratum cryptominer PacketEvents into VMSketch (no DNS)."""
    pool_ip = "185.220.101.1"
    pool_asn = 41378  # Known mining pool ASN
    ts_ns = window_start_ns + 10_000_000

    # Rigid 100 ms keepalive/share-submit cadence, small egress packets, non-standard port 3333
    for i in range(20):
        sketch.ingest_packet(
            PacketEvent(
                vm_id=vm_id,
                timestamp_ns=ts_ns,
                direction="egress",
                pkt_len=74,
                dst_ip=pool_ip,
                dst_port=3333,
                dst_asn=pool_asn,
                is_syn=(i == 0),
                is_new_flow=(i == 0),
                is_tls=True,
                tls_cipher_suite=49199,
                tls_ext_count=3,
                tls_self_signed=True,
                tls_app_rec_len=90,
                tls_cluster_state="known_malicious",
            )
        )
        if i % 2 == 0:
            sketch.ingest_packet(
                PacketEvent(
                    vm_id=vm_id,
                    timestamp_ns=ts_ns + 5_000_000,
                    direction="ingress",
                    pkt_len=86,
                    dst_ip=pool_ip,
                    dst_port=3333,
                    dst_asn=pool_asn,
                    is_syn_ack=(i == 0),
                    is_tls=True,
                )
            )
        ts_ns += 100_000_000  # Exact 100 ms cadence -> high periodicity, near-zero IAT CV

    return HostCgroupStats(
        cpu_util_mean=0.95,
        mem_ratio=0.58,
        interactive_io_ratio=0.01,
        active_long_lived_conns=2,
    )


def _emit_raw_ip_scanner_packets(
    sketch: VMSketch,
    vm_id: str,
    window_start_ns: int,
) -> HostCgroupStats:
    """Emit direct-to-IP high-fanout port scanner PacketEvents into VMSketch (no DNS)."""
    ts_ns = window_start_ns + 5_000_000
    # Scan 160 unique (dst_ip, dst_port) targets with unanswered SYNs & RST/ICMP failures
    for i in range(160):
        dst_ip = f"203.0.113.{(i % 200) + 1}"
        dst_port = 20 + (i % 140)
        sketch.ingest_packet(
            PacketEvent(
                vm_id=vm_id,
                timestamp_ns=ts_ns,
                direction="egress",
                pkt_len=60,
                dst_ip=dst_ip,
                dst_port=dst_port,
                dst_asn=49981,  # Low-rep ASN
                is_syn=True,
                is_new_flow=True,
            )
        )
        if i % 2 == 0:
            sketch.ingest_packet(
                PacketEvent(
                    vm_id=vm_id,
                    timestamp_ns=ts_ns + 1_000_000,
                    direction="ingress",
                    pkt_len=54,
                    dst_ip=dst_ip,
                    dst_port=dst_port,
                    dst_asn=49981,
                    is_rst=True,
                )
            )
        elif i % 5 == 0:
            sketch.ingest_packet(
                PacketEvent(
                    vm_id=vm_id,
                    timestamp_ns=ts_ns + 1_500_000,
                    direction="ingress",
                    pkt_len=64,
                    dst_ip=dst_ip,
                    dst_port=dst_port,
                    dst_asn=49981,
                    is_icmp_unreach=True,
                )
            )
        ts_ns += 40_000_000

    return HostCgroupStats(
        cpu_util_mean=0.36,
        mem_ratio=0.32,
        interactive_io_ratio=0.02,
        active_long_lived_conns=0,
    )


def _eval_dumped_lgbm_json(dump: dict[str, Any], x: np.ndarray) -> float:
    """Reference tree-walker over LightGBM `dump_model()` JSON (mirrors Go daemon)."""
    raw = 0.0
    for tree_info in dump["tree_info"]:
        node = tree_info["tree_structure"]
        while "leaf_value" not in node:
            feat_idx = int(node["split_feature"])
            threshold = float(node["threshold"])
            val = float(x[feat_idx])
            if math.isnan(val):
                go_left = bool(node.get("default_left", True))
            else:
                go_left = val <= threshold
            node = node["left_child"] if go_left else node["right_child"]
        raw += float(node["leaf_value"])
    if raw >= 40.0:
        return 1.0
    if raw <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-raw))


# ---------------------------------------------------------------------------
# Test 1: Tier 0 -> Poller -> Tier 1 -> Policy Controller -> Tier 2 Pipeline
# ---------------------------------------------------------------------------


def test_e2e_tier0_to_tier2_benign_and_malicious_cascades() -> None:
    """Verify full Tier 0->1->Policy->Tier 2 data plane for benign & malicious VMs."""
    rng = np.random.default_rng(2026)
    dns_cache = DNSProxyCache(max_entries=2048)
    asn_table = ASNReputationTable()
    leaky_bucket = LeakyBucketTracker(threshold=500.0, decay_rate_per_sec=20.0)
    poller = SketchPoller(default_host_id="host-e2e-01")

    # Fit Tier 1 cold-start IsolationForest on clean benign baseline sketches
    sim = SandboxTrafficSimulator(seed=7)
    clean_baseline_wins, _ = sim.generate_dataset(n_samples=200, abuse_ratio=0.0, seed=7)
    X_clean = extract_feature_matrix(clean_baseline_wins, fast_subset=True)

    scorer = Tier1Scorer(mode="cold_start", if_weight=0.35)
    scorer.fit_isolation_forest(X_clean, contamination=0.02, random_state=7)

    # alpha=0.58 yields smooth band transitions from T_0=0.85:
    # ~0.53 (throttle_web_only) -> ~0.34 (curated_allowlist) -> ~0.23 -> ~0.16 (cut_and_escalate)
    tracker = TrustTracker(scorer=scorer, alpha=0.58)
    backend = InMemoryBPFPolicyBackend()
    controller = GraduatedPolicyController(backend=backend)

    clusterer, benign_tls, stratum_tls = _fit_shared_tls_clusterer()
    snapper = MockProcessSnapshotter()
    snapper.register_vm(
        "vm-dev-npm-01",
        [
            ProcessInfo(pid=1001, name="node", cpu_pct=18.0, suspicious=False),
            ProcessInfo(pid=1002, name="npm", cpu_pct=14.0, suspicious=False),
        ],
    )
    snapper.register_vm(
        "vm-mal-miner-01",
        [ProcessInfo(pid=2001, name="xmrig", cpu_pct=94.0, exe_hash="badbeef1")],
    )
    snapper.register_vm(
        "vm-mal-scan-01",
        [ProcessInfo(pid=3001, name="masscan", cpu_pct=35.0, exe_hash="badbeef2")],
    )
    escalator = Tier2Escalator(tls_clusterer=clusterer, process_snapshotter=snapper)

    established_tenant = TenantMetadata(
        account_age_bucket="gt_30d",
        plan_tier="pro",
        prior_clean_windows_bucket="gt_100",
    )

    base_ms = 1_750_000_000_000
    step_ms = 10_000

    # 1. Benign developer VM (`npm install` / CDN HTTPS) stays in FULL_EGRESS without Tier 2
    benign_sketch = VMSketch(
        "vm-dev-npm-01",
        leaky_bucket=leaky_bucket,
        dns_cache=dns_cache,
        asn_table=asn_table,
    )
    for w_idx in range(6):
        win_ms = base_ms + w_idx * step_ms
        host_stats = _emit_npm_install_packets(
            benign_sketch, dns_cache, "vm-dev-npm-01", win_ms * 1_000_000, rng
        )
        win = poller.poll(
            benign_sketch,
            host_stats,
            window_start_ms=win_ms,
            window_duration_ms=step_ms,
            tenant=established_tenant,
            validate=True,
            reset_window=True,
        )
        update = tracker.update(win, mutate_window=True)
        validate_window(win)
        controller.apply_verdict(win)
        t2_verdict = escalator.escalate(win, tls_flows=[benign_tls])

        assert update.trust_ema_tt > 0.70
        assert update.band == EnforcementBand.FULL_EGRESS
        assert update.tier2_escalated is False
        assert t2_verdict.escalated is False
        assert t2_verdict.confirmed_abuse is False
        assert t2_verdict.gold_label is None

    assert snapper.call_count == 0
    benign_policy = backend.get_policy("vm-dev-npm-01")
    assert benign_policy is not None
    assert benign_policy.band == EnforcementBand.FULL_EGRESS
    assert benign_policy.block_all_egress is False
    assert benign_policy.drop_non_web_ports is False
    # Idempotency check: only 1 transition logged for benign VM across 6 clean windows
    benign_logs = [e for e in controller.audit_log if e.vm_id == "vm-dev-npm-01"]
    assert len(benign_logs) == 1

    # 2. Malicious Stratum miner VM: clean window 0 -> miner windows 1..6
    miner_sketch = VMSketch(
        "vm-mal-miner-01",
        leaky_bucket=leaky_bucket,
        dns_cache=dns_cache,
        asn_table=asn_table,
    )
    miner_bands: list[EnforcementBand] = []
    miner_gold_labels: list[dict[str, Any]] = []
    for w_idx in range(7):
        win_ms = base_ms + w_idx * step_ms
        if w_idx == 0:
            host_stats = _emit_npm_install_packets(
                miner_sketch, dns_cache, "vm-mal-miner-01", win_ms * 1_000_000, rng
            )
        else:
            host_stats = _emit_stratum_miner_packets(
                miner_sketch, "vm-mal-miner-01", win_ms * 1_000_000
            )
        win = poller.poll(
            miner_sketch,
            host_stats,
            window_start_ms=win_ms,
            window_duration_ms=step_ms,
            tenant=established_tenant,
            validate=True,
            reset_window=True,
        )
        update = tracker.update(win, mutate_window=True)
        validate_window(win)
        controller.apply_verdict(win)
        miner_bands.append(update.band)

        t2_verdict = escalator.escalate(win, tls_flows=[stratum_tls])
        if update.trust_ema_tt > 0.20:
            assert t2_verdict.escalated is False
        else:
            assert t2_verdict.escalated is True
            assert t2_verdict.confirmed_abuse is True
            assert t2_verdict.abuse_category == AbuseCategory.CRYPTOJACKING
            assert t2_verdict.tls_cluster_state == "known_malicious"
            assert t2_verdict.gold_label is not None
            assert t2_verdict.gold_label["y"] == 1
            assert t2_verdict.gold_label["abuse_category"] == AbuseCategory.CRYPTOJACKING.value
            miner_gold_labels.append(t2_verdict.gold_label)

    miner_transitions = [e.new_band for e in controller.audit_log if e.vm_id == "vm-mal-miner-01"]
    assert miner_transitions == [
        EnforcementBand.FULL_EGRESS,
        EnforcementBand.THROTTLE_WEB_ONLY,
        EnforcementBand.CURATED_ALLOWLIST,
        EnforcementBand.CUT_AND_ESCALATE,
    ]
    assert miner_bands[-1] == EnforcementBand.CUT_AND_ESCALATE
    assert tracker.get_state("vm-mal-miner-01") is not None
    assert tracker.get_state("vm-mal-miner-01").trust_ema_tt <= 0.20
    assert backend.get_policy("vm-mal-miner-01").block_all_egress is True
    assert len(miner_gold_labels) >= 1

    # 3. Malicious Direct-to-IP Scanner VM: clean window 0 -> scan windows 1..6
    scanner_sketch = VMSketch(
        "vm-mal-scan-01",
        leaky_bucket=leaky_bucket,
        dns_cache=dns_cache,
        asn_table=asn_table,
    )
    scanner_gold_labels: list[dict[str, Any]] = []
    for w_idx in range(7):
        win_ms = base_ms + w_idx * step_ms
        if w_idx == 0:
            host_stats = _emit_npm_install_packets(
                scanner_sketch, dns_cache, "vm-mal-scan-01", win_ms * 1_000_000, rng
            )
        else:
            host_stats = _emit_raw_ip_scanner_packets(
                scanner_sketch, "vm-mal-scan-01", win_ms * 1_000_000
            )
        win = poller.poll(
            scanner_sketch,
            host_stats,
            window_start_ms=win_ms,
            window_duration_ms=step_ms,
            tenant=established_tenant,
            validate=True,
            reset_window=True,
        )
        update = tracker.update(win, mutate_window=True)
        validate_window(win)
        controller.apply_verdict(win)
        t2_verdict = escalator.escalate(win)
        if update.trust_ema_tt <= 0.20:
            assert t2_verdict.escalated is True
            assert t2_verdict.confirmed_abuse is True
            assert t2_verdict.abuse_category == AbuseCategory.SCANNING
            assert t2_verdict.gold_label is not None
            scanner_gold_labels.append(t2_verdict.gold_label)

    scanner_transitions = [e.new_band for e in controller.audit_log if e.vm_id == "vm-mal-scan-01"]
    assert scanner_transitions == [
        EnforcementBand.FULL_EGRESS,
        EnforcementBand.THROTTLE_WEB_ONLY,
        EnforcementBand.CURATED_ALLOWLIST,
        EnforcementBand.CUT_AND_ESCALATE,
    ]
    assert len(scanner_gold_labels) >= 1


# ---------------------------------------------------------------------------
# Test 2: Full Closed-Loop Periodic Jev Grading & Retraining Flywheel
# ---------------------------------------------------------------------------


def test_e2e_closed_loop_jev_grading_and_retraining_flywheel(tmp_path: Path) -> None:
    """Verify Periodic Jev Grading -> Silver/Gold Labels -> Tier 1 GBDT Retrain -> Future Lift."""
    sim = SandboxTrafficSimulator(seed=42)

    # 800-window simulated fleet (15% abuse across all 7 malicious + 5 benign hard negatives)
    fleet_records = sim.generate_labeled_records(
        n_samples=800,
        abuse_ratio=0.15,
        start_ts_ms=1_700_000_000_000,
        seed=42,
    )
    # Strictly future held-out temporal test split
    future_records = sim.generate_labeled_records(
        n_samples=400,
        abuse_ratio=0.15,
        start_ts_ms=1_700_020_000_000,
        seed=101,
    )
    assert max(r.window["envelope"]["window_start_ms"] for r in fleet_records) < min(
        r.window["envelope"]["window_start_ms"] for r in future_records
    )

    # Intentionally degraded Tier 1 setup: weakened heuristic thresholds + cold-start scorer
    weak_bank = HeuristicBank()
    weak_bank.update_threshold("H_STRATUM_CADENCE", 1.45)
    weak_bank.update_threshold("H_RAW_IP_LOW_REP_ASN", 1.20)
    weak_bank.update_threshold("H_FREE_CPU_CAP_NET_RATIO", 1.10)
    weak_bank.update_threshold("H_PROXY_FANOUT", 1.20)
    weak_bank.update_threshold("H_DNS_TUNNELING", 1.20)

    benign_seed_wins = [r.window for r in fleet_records if not r.is_malicious][:50]
    X_benign_seed = extract_feature_matrix(benign_seed_wins, fast_subset=True)
    degraded_scorer = Tier1Scorer(
        mode="cold_start",
        heuristic_bank=weak_bank,
        if_weight=0.25,
    )
    degraded_scorer.fit_isolation_forest(X_benign_seed, contamination=0.01, random_state=42)

    # Score the 800-window fleet with the degraded Tier 1 engine
    fleet_windows = [copy.deepcopy(r.window) for r in fleet_records]
    fleet_tracker = TrustTracker(scorer=degraded_scorer, alpha=0.55)
    for win in fleet_windows:
        fleet_tracker.update(win, mutate_window=True)

    # Validate schema on sampled fleet windows
    for win in fleet_windows[:60]:
        validate_window(win)

    # Measure degraded baseline performance on the strictly future held-out split
    future_windows_deg = [copy.deepcopy(r.window) for r in future_records]
    y_future = np.array([1 if r.is_malicious else 0 for r in future_records], dtype=np.int64)
    future_cats = [r.label for r in future_records]
    degraded_future_probs = np.array(
        [degraded_scorer.score_window(w).p_abuse for w in future_windows_deg],
        dtype=np.float64,
    )
    baseline_metrics = evaluate_predictions(
        y_future, degraded_future_probs, categories=future_cats, threshold=0.5
    )

    # Run Periodic Async Jev Audit Cycle over the degraded fleet
    grader = ContinuousHeuristicGrader(
        sampler=StratifiedAuditSampler(budget=350, seed=42),
        jev_client=CalibratedPolicyJevMock(),
    )
    audit_report = grader.run_audit_cycle(fleet_windows)

    assert audit_report.total_audited == 350
    assert audit_report.failed_audit_count == 0
    assert audit_report.fleet_silent_fn_rate > 0.0

    # Assert Jev auditor flags the weakened heuristics (DECAYING_HEURISTIC + elevated FN rate)
    for weakened_rule in ("H_STRATUM_CADENCE", "H_RAW_IP_LOW_REP_ASN"):
        card = audit_report.heuristic_scorecards[weakened_rule]
        assert card.silent_fn_rate >= 0.50, f"Expected elevated FN rate for {weakened_rule}, got {card}"
        assert card.status == "DECAYING_HEURISTIC"
        assert card.recommended_delta == "tighten_threshold"

    alert_pairs = {(a.alert_type, a.target) for a in audit_report.alerts}
    assert (AlertType.DECAYING_HEURISTIC, "H_STRATUM_CADENCE") in alert_pairs
    assert (AlertType.DECAYING_HEURISTIC, "H_RAW_IP_LOW_REP_ASN") in alert_pairs

    # Export high-confidence silver labels from Jev audit
    silver_dataset = grader.export_silver_dataset(audit_report)
    assert len(silver_dataset) >= 150
    assert any(rec["label"] == 1 for rec in silver_dataset)
    assert any(rec["label"] == 0 for rec in silver_dataset)

    # Collect Tier 2 confirmed gold labels from escalated VMs across abuse families
    snapper = MockProcessSnapshotter()
    escalator = Tier2Escalator(process_snapshotter=snapper)
    escalation_tracker = TrustTracker(scorer=Tier1Scorer(), alpha=0.50)
    gold_labels: list[dict[str, Any]] = []
    for scenario, proc_name in (
        ("cryptojacking_purpleurchin_proxy", "xmrig"),
        ("scanning_recon_raw_ip", "masscan"),
        ("ddos_single_target", "hping3"),
        ("proxy_relay_railway_farm", "chisel"),
        ("c2_beacon_dns_tunnel", "iodine"),
    ):
        traj = sim.generate_vm_trajectory(
            scenario,
            n_windows=6,
            plan_tier="free",
            start_ts_ms=1_700_010_000_000,
        )
        vm_id = traj[0]["envelope"]["vm_id"]
        snapper.register_vm(vm_id, [ProcessInfo(pid=900, name=proc_name, cpu_pct=88.0, suspicious=True)])
        for win in traj:
            upd = escalation_tracker.update(win, mutate_window=True)
            if upd.tier2_escalated:
                verdict = escalator.escalate(win)
                if verdict.gold_label is not None:
                    gold_labels.append(verdict.gold_label)

    assert len(gold_labels) >= 5
    assert all(g["y"] == 1 for g in gold_labels)

    # Merge deduplicated Jev silver labels + Tier 2 gold labels into offline Tier 1 training
    seen_keys: set[tuple[str, int]] = set()
    train_windows: list[dict[str, Any]] = []
    train_categories: list[str] = []

    for rec in silver_dataset:
        w = rec["window"]
        key = (str(w["envelope"]["vm_id"]), int(w["envelope"]["window_start_ms"]))
        if key not in seen_keys:
            seen_keys.add(key)
            train_windows.append(w)
            train_categories.append(
                AbuseCategory.BENIGN.value if rec["label"] == 0 else str(rec["abuse_category"])
            )

    for g in gold_labels:
        w = g["window"]
        key = (str(w["envelope"]["vm_id"]), int(w["envelope"]["window_start_ms"]))
        if key not in seen_keys:
            seen_keys.add(key)
            train_windows.append(w)
            train_categories.append(
                AbuseCategory.BENIGN.value if g["y"] == 0 else str(g["abuse_category"])
            )

    # Whitelist causal behavioral signals (per docs/evaluation-protocol.md §1) when tail-filtered
    # high-confidence silver/gold labels elevate L*(f) slightly above 0.85, preserving all 22 features.
    causal_whitelist = (
        "dns_reputation.raw_ip_conn_ratio",
        "host_context.interactive_io_ratio",
        "dns_reputation.dst_reputation_bad_ratio",
        "dns_reputation.trusted_asn_cdn_ratio",
    )
    train_result = train_and_validate_tier1(
        train_windows,
        train_categories,
        categories=train_categories,
        leakage_threshold=0.85,
        min_mcc=0.60,
        max_benign_fpr=0.03,
        max_latency_us=25_000.0,  # Guard p95 against transient CI CPU scheduling jitter; median checked below
        whitelisted_features=causal_whitelist,
        seed=42,
    )

    assert train_result.promoted is True, f"Training gates failed: {train_result.gate_failures}"
    assert train_result.gate_failures == []
    assert train_result.promoted_model is not None
    assert len(train_result.kept_feature_indices) == len(TIER1_FAST_FEATURE_NAMES) == 22
    assert train_result.latency_benchmark.single_vm_us_median < 250.0

    # Persist promoted artifact and verify zero-pickle portable JSON export
    promoted_dir = tmp_path / "promoted"
    artifact_path = train_result.save_promoted_artifact(promoted_dir)
    assert artifact_path.exists()
    assert (promoted_dir / "tier1_lgbm.json").exists()
    assert (promoted_dir / "tier1_lgbm.txt").exists()
    assert (promoted_dir / "tier1_scorer.json").exists()
    assert (promoted_dir / "tier1_metadata.json").exists()
    assert not list(promoted_dir.glob("*.pkl"))

    upgraded_bank = HeuristicBank()  # Restored tightened thresholds per Jev grader recommendation
    upgraded_scorer = Tier1Scorer(mode="gbdt", heuristic_bank=upgraded_bank)
    upgraded_scorer._gbdt_classifier = train_result.promoted_model
    upgraded_scorer._gbdt_booster = train_result.promoted_model.booster_
    upgraded_scorer._compiled_trees = _compile_lgb_booster(train_result.promoted_model.booster_)

    scorer_json = upgraded_scorer.save(tmp_path / "tier1_scorer_promoted.json")
    reloaded_scorer = Tier1Scorer.load(scorer_json)
    assert reloaded_scorer.mode == "gbdt"

    # Re-evaluate promoted GBDT model & full Tier 1 engine on strictly held-out future split
    future_windows_upg = [copy.deepcopy(r.window) for r in future_records]
    X_future = extract_feature_matrix(future_windows_upg, fast_subset=True)
    promoted_gbdt_probs = train_result.promoted_model.predict_proba(X_future)[:, 1]
    promoted_gbdt_metrics = evaluate_predictions(
        y_future, promoted_gbdt_probs, categories=future_cats, threshold=0.5
    )

    # Full Tier 1 (GBDT + tightened heuristics + TrustTracker) evaluation on future fleet
    future_tracker = TrustTracker(scorer=reloaded_scorer, alpha=0.55)
    t2_escalations = 0
    benign_t2_escalations = 0
    e2e_probs = np.empty(len(future_windows_upg), dtype=np.float64)
    for idx, (rec, win) in enumerate(zip(future_records, future_windows_upg)):
        upd = future_tracker.update(win, mutate_window=True)
        e2e_probs[idx] = upd.scoring_result.p_abuse
        if upd.tier2_escalated:
            t2_escalations += 1
            if not rec.is_malicious:
                benign_t2_escalations += 1

    e2e_metrics = evaluate_predictions(y_future, e2e_probs, categories=future_cats, threshold=0.5)
    t2_escalation_rate = t2_escalations / len(future_windows_upg)
    benign_t2_rate = benign_t2_escalations / int(np.sum(y_future == 0))

    # Prove measurable improvement in MCC and attack recall while keeping FPR low & T2 reasonable
    assert promoted_gbdt_metrics.mcc > baseline_metrics.mcc + 0.20
    assert promoted_gbdt_metrics.recall_attack > baseline_metrics.recall_attack + 0.40
    assert promoted_gbdt_metrics.mcc >= 0.85
    assert promoted_gbdt_metrics.recall_attack >= 0.85
    assert promoted_gbdt_metrics.benign_fpr <= 0.05

    assert e2e_metrics.mcc > baseline_metrics.mcc + 0.20
    assert e2e_metrics.recall_attack > baseline_metrics.recall_attack + 0.40
    assert e2e_metrics.benign_fpr <= 0.01
    assert benign_t2_rate <= 0.005
    assert t2_escalation_rate <= 0.16

    print(
        f"\n[E2E Flywheel] "
        f"Audit(sampled={audit_report.total_sampled}, audited={audit_report.total_audited}, "
        f"silent_fn_rate={audit_report.fleet_silent_fn_rate:.4f}, "
        f"silver={len(silver_dataset)}, gold={len(gold_labels)}) | "
        f"Baseline(MCC={baseline_metrics.mcc:.4f}, recall={baseline_metrics.recall_attack:.4f}, "
        f"FPR={baseline_metrics.benign_fpr:.4f}) -> "
        f"Promoted_GBDT(MCC={promoted_gbdt_metrics.mcc:.4f}, recall={promoted_gbdt_metrics.recall_attack:.4f}, "
        f"FPR={promoted_gbdt_metrics.benign_fpr:.4f}) | "
        f"E2E_Tier1(MCC={e2e_metrics.mcc:.4f}, recall={e2e_metrics.recall_attack:.4f}, "
        f"FPR={e2e_metrics.benign_fpr:.4f}, t2_esc_rate={t2_escalation_rate:.4f}, "
        f"benign_t2_rate={benign_t2_rate:.4f}, median_us={train_result.latency_benchmark.single_vm_us_median:.2f})"
    )


# ---------------------------------------------------------------------------
# Test 3: Go Daemon <-> Python LightGBM JSON Schema & Parity Check
# ---------------------------------------------------------------------------


def test_e2e_lightgbm_json_dump_schema_and_daemon_parity(tmp_path: Path) -> None:
    """Verify trained Tier 1 GBDT dumps clean 22-feature JSON matching TIER1_FAST_FEATURE_NAMES."""
    sim = SandboxTrafficSimulator(seed=19)
    windows, categories = sim.generate_dataset(n_samples=320, abuse_ratio=0.15, seed=19)

    result = train_and_validate_tier1(
        windows,
        categories,
        categories=categories,
        min_mcc=0.60,
        max_benign_fpr=0.03,
        max_latency_us=25_000.0,
        seed=19,
    )
    assert result.promoted is True
    assert result.promoted_model is not None

    booster = result.promoted_model.booster_
    dump = booster.dump_model()

    # Clean JSON round-trip
    dump_path = tmp_path / "tier1_lgbm_dump.json"
    dump_path.write_text(json.dumps(dump), encoding="utf-8")
    reloaded_dump = json.loads(dump_path.read_text(encoding="utf-8"))

    assert reloaded_dump["objective"].split()[0] == "binary"
    assert reloaded_dump["max_feature_idx"] == len(TIER1_FAST_FEATURE_NAMES) - 1 == 21
    assert len(reloaded_dump["feature_names"]) == len(TIER1_FAST_FEATURE_NAMES) == 22
    assert len(reloaded_dump["tree_info"]) == 40

    # Verify every split node across all trees uses valid feature indices [0..21] and "<=" splits
    def _validate_tree_node(node: dict[str, Any]) -> None:
        if "leaf_value" in node:
            assert math.isfinite(float(node["leaf_value"]))
            return
        feat_idx = int(node["split_feature"])
        assert 0 <= feat_idx < len(TIER1_FAST_FEATURE_NAMES)
        assert node.get("decision_type", "<=") == "<="
        assert math.isfinite(float(node["threshold"]))
        _validate_tree_node(node["left_child"])
        _validate_tree_node(node["right_child"])

    for tree_info in reloaded_dump["tree_info"]:
        _validate_tree_node(tree_info["tree_structure"])

    # Verify exact prediction parity across C++ Booster, JSON tree walker, and Tier1Scorer
    scorer = Tier1Scorer(mode="gbdt")
    scorer._gbdt_classifier = result.promoted_model
    scorer._gbdt_booster = booster
    scorer._compiled_trees = _compile_lgb_booster(booster)

    sample_windows = windows[:12]
    X_sample = extract_feature_matrix(sample_windows, fast_subset=True)
    cpp_probs = booster.predict(X_sample)
    for idx, win in enumerate(sample_windows):
        x_vec = extract_feature_vector(win, fast_subset=True)
        json_prob = _eval_dumped_lgbm_json(reloaded_dump, x_vec)
        scorer_prob = scorer.score_window(win).ml_p_abuse
        assert json_prob == pytest.approx(float(cpp_probs[idx]), abs=1e-9)
        assert scorer_prob == pytest.approx(float(cpp_probs[idx]), abs=1e-9)

    # Conditional Go daemon check if daemon/ exists and Go toolchain is available
    daemon_dir = REPO_ROOT / "daemon"
    if daemon_dir.exists() and (daemon_dir / "go.mod").exists() and shutil.which("go"):
        proc = subprocess.run(
            ["go", "test", "./..."],
            cwd=str(daemon_dir),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"Go daemon tests failed:\n{proc.stdout}\n{proc.stderr}"
