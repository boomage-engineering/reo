"""Comprehensive unit and benchmark tests for Reo Tier 1 & Tier 2 engine."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pytest

from reo.engine import (
    GraduatedPolicyController,
    HeuristicBank,
    InMemoryBPFPolicyBackend,
    MockProcessSnapshotter,
    ProcessInfo,
    SubprocessNftBpfBackend,
    TLSFlowClusterer,
    TLSFlowVector,
    Tier1Scorer,
    Tier2Escalator,
    TrustTracker,
    prior_from_tenant,
)
from reo.schema import (
    TIER1_FAST_FEATURES,
    AbuseCategory,
    EnforcementBand,
    extract_feature_matrix,
    validate_window,
)


def _make_benign_window(
    vm_id: str = "vm_benign_001",
    window_start_ms: int = 1_700_000_000_000,
    tenant_context: dict | None = None,
) -> dict:
    win = {
        "schema_version": "0.1.0",
        "envelope": {
            "vm_id": vm_id,
            "host_id": "host_01",
            "window_start_ms": window_start_ms,
            "window_duration_ms": 10_000,
            "capture_mode": "ebpf_sketch_poll",
        },
        "directional_flow": {
            "egress_pkts": 140,
            "ingress_pkts": 320,
            "egress_bytes": 42_000,
            "ingress_bytes": 280_000,
            "egress_pkt_len_median": 280.0,
            "egress_pkt_len_p90": 950.0,
            "egress_pkt_len_std": 210.0,
            "ingress_pkt_len_median": 880.0,
            "egress_iat_ms_median": 45.0,
            "egress_iat_ms_p10": 4.0,
            "egress_iat_ms_p90": 260.0,
            "egress_iat_cv": 1.45,
            "small_pkt_ratio_egress": 0.25,
            "bytes_out_in_ratio": 0.15,
            "pkts_out_in_ratio": 0.44,
            "periodicity_score": 0.12,
        },
        "fanout_scan": {
            "unique_dst_ips": 12,
            "unique_dst_subnets_24": 8,
            "unique_dst_asns": 4,
            "unique_dst_ports": 2,
            "unique_dst_ip_port_pairs": 16,
            "dst_port_entropy": 0.45,
            "syn_ack_ratio": 1.05,
            "rst_ratio": 0.01,
            "icmp_unreachable_ratio": 0.0,
            "failed_conn_ratio": 0.02,
            "new_flows_per_sec": 3.5,
            "active_tcp_udp_conns": 24,
            "max_dst_ip_bucket_level": 48.0,
            "leaky_bucket_overflows": 0,
        },
        "tls_profile": {
            "tls_flow_count": 12,
            "tls_nonstandard_port_ratio": 0.0,
            "tls_cipher_suite_mean": 4865.0,
            "tls_ext_count_mean": 11.0,
            "tls_self_signed_ratio": 0.0,
            "tls_app_rec_len_median": 420.0,
            "tls_upstream_downstream_rec_ratio": 0.35,
            "tls_hdbscan_cluster_state": "known_benign",
        },
        "dns_reputation": {
            "dns_query_rate": 2.2,
            "dns_nxdomain_ratio": 0.01,
            "dns_high_entropy_label_count": 0,
            "dns_preceded_conn_ratio": 0.96,
            "raw_ip_conn_ratio": 0.04,
            "trusted_asn_cdn_ratio": 0.92,
            "dst_reputation_bad_ratio": 0.0,
            "dst_known_mining_pool_hits": 0,
        },
        "host_context": {
            "cgroup_cpu_util_mean": 0.28,
            "cgroup_mem_ratio": 0.40,
            "cpu_to_egress_kbps_ratio": 0.85,
            "interactive_io_ratio": 0.65,
            "active_long_lived_conns": 3,
        },
    }
    if tenant_context is not None:
        win["tenant_context"] = tenant_context
    return win


def _make_dataset(n_per_class: int = 120, seed: int = 42) -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(seed)
    windows: list[dict] = []
    labels: list[int] = []

    for i in range(n_per_class):
        w = _make_benign_window(vm_id=f"vm_b_{i:04d}", window_start_ms=1_700_000_000_000 + i * 1000)
        w["directional_flow"]["egress_iat_cv"] = float(rng.uniform(1.0, 2.2))
        w["directional_flow"]["periodicity_score"] = float(rng.uniform(0.05, 0.28))
        w["directional_flow"]["small_pkt_ratio_egress"] = float(rng.uniform(0.10, 0.40))
        w["fanout_scan"]["active_tcp_udp_conns"] = int(rng.integers(5, 70))
        w["fanout_scan"]["unique_dst_ip_port_pairs"] = int(rng.integers(4, 40))
        w["dns_reputation"]["raw_ip_conn_ratio"] = float(rng.uniform(0.0, 0.12))
        w["dns_reputation"]["trusted_asn_cdn_ratio"] = float(rng.uniform(0.75, 0.99))
        w["host_context"]["cgroup_cpu_util_mean"] = float(rng.uniform(0.08, 0.60))
        w["host_context"]["interactive_io_ratio"] = float(rng.uniform(0.35, 0.90))
        windows.append(w)
        labels.append(0)

    # Mix of cryptojacking, scanning, ddos, proxy relay, and dns tunneling
    for i in range(n_per_class):
        kind = i % 5
        w = _make_benign_window(vm_id=f"vm_m_{i:04d}", window_start_ms=1_700_000_500_000 + i * 1000)
        if kind == 0:  # cryptojacking
            w["directional_flow"]["periodicity_score"] = float(rng.uniform(0.80, 0.97))
            w["directional_flow"]["small_pkt_ratio_egress"] = float(rng.uniform(0.75, 0.95))
            w["directional_flow"]["egress_iat_cv"] = float(rng.uniform(0.05, 0.25))
            w["dns_reputation"]["raw_ip_conn_ratio"] = float(rng.uniform(0.65, 0.98))
            w["dns_reputation"]["trusted_asn_cdn_ratio"] = float(rng.uniform(0.0, 0.10))
            w["host_context"]["cgroup_cpu_util_mean"] = float(rng.uniform(0.82, 0.99))
            w["host_context"]["interactive_io_ratio"] = float(rng.uniform(0.0, 0.06))
        elif kind == 1:  # port scan
            w["fanout_scan"]["unique_dst_ip_port_pairs"] = int(rng.integers(140, 600))
            w["fanout_scan"]["failed_conn_ratio"] = float(rng.uniform(0.55, 0.92))
            w["fanout_scan"]["rst_ratio"] = float(rng.uniform(0.45, 0.85))
            w["fanout_scan"]["active_tcp_udp_conns"] = int(rng.integers(180, 420))
            w["dns_reputation"]["raw_ip_conn_ratio"] = float(rng.uniform(0.80, 1.0))
        elif kind == 2:  # ddos flood
            w["fanout_scan"]["max_dst_ip_bucket_level"] = float(rng.uniform(1200.0, 3500.0))
            w["fanout_scan"]["leaky_bucket_overflows"] = int(rng.integers(2, 10))
            w["fanout_scan"]["syn_ack_ratio"] = float(rng.uniform(12.0, 45.0))
            w["fanout_scan"]["new_flows_per_sec"] = float(rng.uniform(120.0, 500.0))
        elif kind == 3:  # proxy relay
            w["directional_flow"]["bytes_out_in_ratio"] = float(rng.uniform(0.88, 1.12))
            w["fanout_scan"]["unique_dst_asns"] = int(rng.integers(22, 65))
            w["host_context"]["cgroup_cpu_util_mean"] = float(rng.uniform(0.03, 0.16))
            w["dns_reputation"]["raw_ip_conn_ratio"] = float(rng.uniform(0.60, 0.95))
            w["dns_reputation"]["trusted_asn_cdn_ratio"] = float(rng.uniform(0.05, 0.25))
        else:  # dns tunneling
            w["dns_reputation"]["dns_high_entropy_label_count"] = int(rng.integers(10, 40))
            w["dns_reputation"]["dns_nxdomain_ratio"] = float(rng.uniform(0.35, 0.75))
            w["dns_reputation"]["dns_query_rate"] = float(rng.uniform(18.0, 60.0))
            w["dns_reputation"]["trusted_asn_cdn_ratio"] = float(rng.uniform(0.05, 0.30))
        windows.append(w)
        labels.append(1)

    return windows, np.array(labels, dtype=np.int32)


# ---------------------------------------------------------------------------
# 1. Heuristics Bank Tests
# ---------------------------------------------------------------------------


def test_all_nine_heuristics_fire_and_respect_benign() -> None:
    bank = HeuristicBank()
    assert len(bank.rule_ids) == 9

    benign = _make_benign_window()
    benign_eval = bank.evaluate(benign)
    assert benign_eval.triggered_ids == []
    assert benign_eval.min_margin > 0.20
    assert benign_eval.heuristic_risk_score < 0.20
    assert all(not r.fired and r.margin > 0.0 for r in benign_eval.results)

    # Crafted trigger scenarios for every single rule
    cases: dict[str, dict] = {}

    w = copy.deepcopy(benign)
    w["fanout_scan"]["max_dst_ip_bucket_level"] = 1400.0
    w["fanout_scan"]["leaky_bucket_overflows"] = 2
    cases["H_DST_IP_LEAKY_BUCKET"] = w

    w = copy.deepcopy(benign)
    w["fanout_scan"]["active_tcp_udp_conns"] = 320
    cases["H_FREE_CONN_CAP"] = w

    w = copy.deepcopy(benign)
    w["host_context"]["cgroup_cpu_util_mean"] = 0.94
    w["host_context"]["interactive_io_ratio"] = 0.01
    w["directional_flow"]["egress_pkts"] = 120
    w["directional_flow"]["egress_iat_cv"] = 0.20
    cases["H_FREE_CPU_CAP_NET_RATIO"] = w

    w = copy.deepcopy(benign)
    w["dns_reputation"]["raw_ip_conn_ratio"] = 0.92
    w["dns_reputation"]["dst_reputation_bad_ratio"] = 0.45
    w["dns_reputation"]["trusted_asn_cdn_ratio"] = 0.02
    cases["H_RAW_IP_LOW_REP_ASN"] = w

    w = copy.deepcopy(benign)
    w["fanout_scan"]["unique_dst_ip_port_pairs"] = 260
    w["fanout_scan"]["failed_conn_ratio"] = 0.72
    w["fanout_scan"]["rst_ratio"] = 0.60
    cases["H_PORT_SCAN"] = w

    w = copy.deepcopy(benign)
    w["fanout_scan"]["syn_ack_ratio"] = 18.0
    w["fanout_scan"]["new_flows_per_sec"] = 220.0
    cases["H_SYN_FLOOD"] = w

    w = copy.deepcopy(benign)
    w["directional_flow"]["periodicity_score"] = 0.91
    w["directional_flow"]["small_pkt_ratio_egress"] = 0.85
    w["directional_flow"]["egress_iat_cv"] = 0.12
    w["host_context"]["interactive_io_ratio"] = 0.02
    w["dns_reputation"]["dst_known_mining_pool_hits"] = 1
    cases["H_STRATUM_CADENCE"] = w

    w = copy.deepcopy(benign)
    w["directional_flow"]["bytes_out_in_ratio"] = 1.01
    w["directional_flow"]["egress_pkts"] = 300
    w["fanout_scan"]["unique_dst_asns"] = 32
    w["host_context"]["cgroup_cpu_util_mean"] = 0.08
    cases["H_PROXY_FANOUT"] = w

    w = copy.deepcopy(benign)
    w["dns_reputation"]["dns_high_entropy_label_count"] = 16
    w["dns_reputation"]["dns_nxdomain_ratio"] = 0.48
    w["dns_reputation"]["dns_query_rate"] = 35.0
    cases["H_DNS_TUNNELING"] = w

    for rule_id, window in cases.items():
        ev = bank.evaluate(window)
        assert rule_id in ev.triggered_ids, f"{rule_id} failed to fire"
        res = next(r for r in ev.results if r.rule_id == rule_id)
        assert res.fired is True
        assert res.margin <= 0.0
        assert ev.heuristic_risk_score >= 0.55
        assert res.barred_pattern in ev.suggested_barred_patterns


def test_heuristic_near_threshold_margin_and_update() -> None:
    bank = HeuristicBank()
    gray = _make_benign_window()
    gray["fanout_scan"]["active_tcp_udp_conns"] = 240  # just under 256 cap

    ev = bank.evaluate(gray)
    conn_res = next(r for r in ev.results if r.rule_id == "H_FREE_CONN_CAP")
    assert conn_res.fired is False
    assert 0.0 < conn_res.margin < 0.10
    assert ev.min_margin == pytest.approx(conn_res.margin)

    # Tighten threshold via Jev grader update -> now fires
    old_ver = bank.version
    bank.update_threshold("H_FREE_CONN_CAP", 200.0)
    assert bank.version != old_ver
    ev2 = bank.evaluate(gray)
    assert "H_FREE_CONN_CAP" in ev2.triggered_ids


# ---------------------------------------------------------------------------
# 2. Tier 1 Scorer Tests (Heuristic, IsolationForest, Shallow LightGBM, Speed)
# ---------------------------------------------------------------------------


def test_scorer_cold_start_isolation_forest() -> None:
    windows, y = _make_dataset(n_per_class=100, seed=7)
    X = extract_feature_matrix(windows, fast_subset=True)
    assert X.shape[1] == len(TIER1_FAST_FEATURES) == 22

    X_benign = X[y == 0]
    scorer = Tier1Scorer()
    scorer.fit_isolation_forest(X_benign)
    assert scorer.mode == "cold_start"

    benign_res = scorer.score_window(windows[0])
    malicious_res = scorer.score_window(windows[100])
    assert malicious_res.p_abuse > benign_res.p_abuse + 0.30
    assert benign_res.s_t > 0.70
    assert malicious_res.s_t < 0.50


def test_scorer_shallow_gbdt_save_load_and_cpu_benchmark(tmp_path: Path) -> None:
    windows, y = _make_dataset(n_per_class=150, seed=11)
    X = extract_feature_matrix(windows, fast_subset=True)

    scorer = Tier1Scorer()
    scorer.fit_gbdt(X, y, n_estimators=40, max_depth=5, num_leaves=15)
    assert scorer.mode == "gbdt"
    assert scorer._compiled_trees is not None
    assert len(scorer._compiled_trees) == 40

    # Verify compiled single-window GBDT matches vectorized LightGBM batch predict
    single = scorer.score_window(windows[150])
    batch = scorer.score_batch([windows[0], windows[150]])
    assert single.ml_p_abuse == pytest.approx(batch[1].ml_p_abuse, abs=1e-9)
    assert batch[0].p_abuse < 0.25
    assert batch[1].p_abuse > 0.80

    # Save / Load round-trip
    artifact = tmp_path / "tier1_gbdt.json"
    scorer.save(artifact)
    reloaded = Tier1Scorer.load(artifact)
    assert reloaded.mode == "gbdt"
    assert reloaded.score_window(windows[150]).p_abuse == pytest.approx(single.p_abuse, abs=1e-9)

    # CPU speed benchmark: single-window and batch throughput
    sample_win = windows[10]
    n_single = 1000
    t0 = time.perf_counter()
    for _ in range(n_single):
        reloaded.score_window(sample_win)
    single_us = (time.perf_counter() - t0) / n_single * 1e6

    batch_wins = windows[:200]
    t1 = time.perf_counter()
    for _ in range(10):
        reloaded.score_batch(batch_wins)
    batch_us_per_vm = (time.perf_counter() - t1) / (10 * len(batch_wins)) * 1e6

    print(
        f"\n[CPU Benchmark] Tier1 GBDT single={single_us:.2f} us/VM, "
        f"batch={batch_us_per_vm:.2f} us/VM"
    )
    assert single_us < 100.0
    assert batch_us_per_vm < 50.0


# ---------------------------------------------------------------------------
# 3. TrustTracker (Priors, EMA Decay, 4 Bands, Safety Fuse, Schema Validation)
# ---------------------------------------------------------------------------


def test_account_priors() -> None:
    assert prior_from_tenant(None) == pytest.approx(0.50)
    assert prior_from_tenant({"plan_tier": "anonymous", "account_age_bucket": "lt_1h"}) == pytest.approx(0.50)
    assert prior_from_tenant({"plan_tier": "free", "account_age_bucket": "1h_24h"}) == pytest.approx(0.50)
    assert prior_from_tenant({"plan_tier": "free", "account_age_bucket": "7d_30d"}) == pytest.approx(0.70)
    assert prior_from_tenant({"plan_tier": "pro", "account_age_bucket": "1h_24h"}) == pytest.approx(0.70)
    assert prior_from_tenant({"plan_tier": "pro", "account_age_bucket": "7d_30d"}) == pytest.approx(0.85)
    assert prior_from_tenant({"plan_tier": "enterprise", "prior_clean_windows_bucket": "gt_100"}) == pytest.approx(0.85)


def test_ema_decay_across_all_four_bands_and_schema_validation() -> None:
    tracker = TrustTracker(alpha=0.55)
    established_tenant = {
        "plan_tier": "pro",
        "account_age_bucket": "gt_30d",
        "prior_clean_windows_bucket": "gt_100",
    }

    # Window 0: clean -> stays in full_egress (T > 0.7)
    clean = _make_benign_window(vm_id="vm_traj_01", window_start_ms=1000, tenant_context=established_tenant)
    u0 = tracker.update(clean)
    validate_window(clean)
    assert u0.trust_prior_t0 == pytest.approx(0.85)
    assert u0.band == EnforcementBand.FULL_EGRESS
    assert u0.tier2_escalated is False

    # Subsequent sustained malicious mining windows decay T_t across all remaining 3 bands
    miner_template = _make_benign_window(vm_id="vm_traj_01", tenant_context=established_tenant)
    miner_template["directional_flow"]["periodicity_score"] = 0.92
    miner_template["directional_flow"]["small_pkt_ratio_egress"] = 0.88
    miner_template["directional_flow"]["egress_iat_cv"] = 0.10
    miner_template["host_context"]["cgroup_cpu_util_mean"] = 0.95
    miner_template["host_context"]["interactive_io_ratio"] = 0.01
    miner_template["dns_reputation"]["raw_ip_conn_ratio"] = 0.90
    miner_template["dns_reputation"]["trusted_asn_cdn_ratio"] = 0.02
    miner_template["dns_reputation"]["dst_known_mining_pool_hits"] = 1

    observed_bands = [u0.band]
    for step in range(1, 10):
        w = copy.deepcopy(miner_template)
        w["envelope"]["window_start_ms"] = 1000 + step * 10_000
        upd = tracker.update(w)
        validate_window(w)
        observed_bands.append(upd.band)

    assert EnforcementBand.FULL_EGRESS in observed_bands
    assert EnforcementBand.THROTTLE_WEB_ONLY in observed_bands
    assert EnforcementBand.CURATED_ALLOWLIST in observed_bands
    assert EnforcementBand.CUT_AND_ESCALATE in observed_bands
    assert observed_bands[-1] == EnforcementBand.CUT_AND_ESCALATE
    assert tracker.get_state("vm_traj_01").trust_ema_tt <= 0.20


def test_hard_safety_fuse_immediate_dst_ip_flood_barring() -> None:
    tracker = TrustTracker(alpha=0.90)  # slow EMA decay
    established = {"plan_tier": "enterprise", "account_age_bucket": "gt_30d"}
    win = _make_benign_window(vm_id="vm_fuse_01", tenant_context=established)
    win["fanout_scan"]["max_dst_ip_bucket_level"] = 2500.0
    win["fanout_scan"]["leaky_bucket_overflows"] = 5

    upd = tracker.update(win)
    validate_window(win)
    # Even if EMA hasn't decayed below 0.7 yet, hard safety fuse immediately bars dst_ip_flood
    assert upd.trust_ema_tt > 0.70
    assert upd.band == EnforcementBand.FULL_EGRESS
    assert upd.safety_fuse_tripped is True
    assert "dst_ip_flood" in upd.barred_patterns
    assert "dst_ip_flood" in win["realtime_verdict"]["barred_patterns"]


# ---------------------------------------------------------------------------
# 4. Graduated Policy Controller Tests
# ---------------------------------------------------------------------------


def test_controller_idempotency_audit_log_and_backends() -> None:
    inmem = InMemoryBPFPolicyBackend()
    ctrl = GraduatedPolicyController(backend=inmem)

    t1 = ctrl.apply("vm_ctrl_01", EnforcementBand.FULL_EGRESS, [], timestamp_ms=1000)
    assert t1.changed is True
    assert inmem.apply_count == 1
    assert len(ctrl.audit_log) == 1

    # Idempotent repeat does not write to backend or log duplicate transition
    t_dup = ctrl.apply("vm_ctrl_01", EnforcementBand.FULL_EGRESS, [], timestamp_ms=2000)
    assert t_dup.changed is False
    assert inmem.apply_count == 1
    assert len(ctrl.audit_log) == 1

    # Transition across bands
    t2 = ctrl.apply(
        "vm_ctrl_01",
        EnforcementBand.THROTTLE_WEB_ONLY,
        ["direct_raw_ip", "non_80_443_ports"],
        timestamp_ms=3000,
    )
    assert t2.changed is True
    assert t2.prev_band == EnforcementBand.FULL_EGRESS
    assert t2.new_band == EnforcementBand.THROTTLE_WEB_ONLY
    assert inmem.current_policy("vm_ctrl_01") if hasattr(inmem, "current_policy") else True
    p2 = inmem.get_policy("vm_ctrl_01")
    assert p2 is not None and p2.drop_raw_ip and p2.drop_non_web_ports and not p2.allowlist_only

    ctrl.apply("vm_ctrl_01", EnforcementBand.CURATED_ALLOWLIST, ["non_allowlist_egress"], timestamp_ms=4000)
    assert inmem.get_policy("vm_ctrl_01").allowlist_only is True

    ctrl.apply("vm_ctrl_01", EnforcementBand.CUT_AND_ESCALATE, ["non_allowlist_egress"], timestamp_ms=5000)
    assert inmem.get_policy("vm_ctrl_01").block_all_egress is True
    assert len(ctrl.audit_log) == 4

    # SubprocessNftBpfBackend command generation (dry_run=True)
    nft_backend = SubprocessNftBpfBackend(dry_run=True)
    nft_ctrl = GraduatedPolicyController(backend=nft_backend)
    tr = nft_ctrl.apply("vm_ctrl_01", EnforcementBand.THROTTLE_WEB_ONLY, ["direct_raw_ip"])
    assert any(cmd[0] == "bpftool" for cmd in nft_backend.command_history)
    assert any(cmd[0] == "nft" for cmd in nft_backend.command_history)
    assert any("80," in c for c in tr.commands)


# ---------------------------------------------------------------------------
# 5. Tier 2 HDBSCAN TLS Clustering & Escalator Tests
# ---------------------------------------------------------------------------


def test_tls_hdbscan_clusterer_and_tier2_gating() -> None:
    rng = np.random.default_rng(123)
    flows: list[TLSFlowVector] = []
    labels: list[str] = []

    # Benign TLS cluster (standard 443 web/API)
    for _ in range(30):
        flows.append(
            TLSFlowVector(
                numerical={
                    "app_rec_len_median": float(rng.normal(450.0, 20.0)),
                    "upstream_downstream_rec_ratio": float(rng.normal(0.35, 0.04)),
                    "ext_count": float(rng.normal(12.0, 0.5)),
                    "nonstandard_port": 0.0,
                },
                categorical={"alpn": "h2", "tls_ver": "1.3", "cipher_grp": "tls13_aes_gcm"},
            )
        )
        labels.append("benign")

    # Malicious Stratum-over-TLS cluster
    for _ in range(30):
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
    assert len(clusterer.cluster_ids) >= 2

    benign_test = TLSFlowVector(
        numerical={
            "app_rec_len_median": 445.0,
            "upstream_downstream_rec_ratio": 0.36,
            "ext_count": 12.0,
            "nonstandard_port": 0.0,
        },
        categorical={"alpn": "h2", "tls_ver": "1.3", "cipher_grp": "tls13_aes_gcm"},
    )
    mal_test = TLSFlowVector(
        numerical={
            "app_rec_len_median": 90.0,
            "upstream_downstream_rec_ratio": 1.88,
            "ext_count": 3.0,
            "nonstandard_port": 1.0,
        },
        categorical={"alpn": "none", "tls_ver": "1.2", "cipher_grp": "legacy_cbc"},
    )
    novel_test = TLSFlowVector(
        numerical={
            "app_rec_len_median": 1400.0,
            "upstream_downstream_rec_ratio": 4.5,
            "ext_count": 1.0,
            "nonstandard_port": 1.0,
        },
        categorical={"alpn": "custom", "tls_ver": "1.0", "cipher_grp": "export"},
    )

    assert clusterer.classify(benign_test).state == "known_benign"
    assert clusterer.classify(mal_test).state == "known_malicious"
    assert clusterer.classify(novel_test).state == "novel_outlier"

    # Tier2Escalator gating: MUST NOT invoke heavy inspection when T_t > 0.2
    snapper = MockProcessSnapshotter()
    snapper.register_vm(
        "vm_tier2_01",
        [ProcessInfo(pid=2024, name="xmrig", cpu_pct=96.0, exe_hash="deadbeef")],
    )
    escalator = Tier2Escalator(tls_clusterer=clusterer, process_snapshotter=snapper)

    high_trust_win = _make_benign_window(vm_id="vm_tier2_01")
    high_trust_win["realtime_verdict"] = {
        "enforcement_band": "full_egress",
        "trust_prior_t0": 0.85,
        "trust_instant_st": 0.90,
        "trust_ema_tt": 0.86,
        "ema_alpha": 0.70,
        "ml_abuse_prob": 0.10,
        "tier2_escalated": False,
        "barred_patterns": [],
        "triggered_heuristics": [],
        "min_heuristic_margin": 0.65,
    }
    validate_window(high_trust_win)

    skipped_verdict = escalator.escalate(high_trust_win, tls_flows=[mal_test])
    assert skipped_verdict.escalated is False
    assert skipped_verdict.confirmed_abuse is False
    assert skipped_verdict.gold_label is None
    assert snapper.call_count == 0

    # When T_t <= 0.2, Tier 2 runs TLS clustering, DNS check, and process snapshotter
    cut_win = copy.deepcopy(high_trust_win)
    cut_win["host_context"]["cgroup_cpu_util_mean"] = 0.96
    cut_win["host_context"]["interactive_io_ratio"] = 0.01
    cut_win["directional_flow"]["periodicity_score"] = 0.90
    cut_win["realtime_verdict"]["enforcement_band"] = "cut_and_escalate"
    cut_win["realtime_verdict"]["trust_ema_tt"] = 0.15
    cut_win["realtime_verdict"]["tier2_escalated"] = True
    cut_win["realtime_verdict"]["triggered_heuristics"] = ["H_STRATUM_CADENCE"]
    validate_window(cut_win)

    verdict = escalator.escalate(cut_win, tls_flows=[mal_test])
    assert verdict.escalated is True
    assert snapper.call_count == 1
    assert verdict.confirmed_abuse is True
    assert verdict.abuse_category == AbuseCategory.CRYPTOJACKING
    assert verdict.tls_cluster_state == "known_malicious"
    assert verdict.gold_label is not None
    assert verdict.gold_label["y"] == 1
    assert verdict.gold_label["abuse_category"] == "cryptojacking"

    # Explicit anomaly flag overrides T_t > 0.2 gating
    explicit_verdict = escalator.escalate(high_trust_win, tls_flows=[novel_test], explicit_anomaly=True)
    assert explicit_verdict.escalated is True
    assert explicit_verdict.tls_cluster_state == "novel_outlier"
    assert snapper.call_count == 2


def test_scorer_fallback_and_controller_apply_verdict() -> None:
    win = _make_benign_window(vm_id="vm_e2e_01")
    unfitted_gbdt = Tier1Scorer(mode="gbdt")
    res = unfitted_gbdt.score_window(win)
    assert res.mode == "heuristic_only"
    assert 0.0 <= res.s_t <= 1.0

    tracker = TrustTracker(scorer=unfitted_gbdt)
    upd = tracker.update(win)
    validate_window(win)

    ctrl = GraduatedPolicyController()
    tr = ctrl.apply_verdict(win)
    assert tr.new_band == upd.band

    nft_backend = SubprocessNftBpfBackend(dry_run=True)
    bad_win = _make_benign_window(vm_id="bad;id")
    bad_win["realtime_verdict"] = win["realtime_verdict"]
    with pytest.raises(ValueError, match="Invalid vm_id"):
        GraduatedPolicyController(backend=nft_backend).apply_verdict(bad_win)
