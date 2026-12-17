"""Comprehensive unit tests for reo.collector (Tier 0 sketch, poller, and simulator)."""

from __future__ import annotations

import time
import numpy as np
import pytest

from reo.collector import (
    ALL_SCENARIOS,
    BENIGN_SCENARIOS,
    MALICIOUS_SCENARIOS,
    SCENARIO_TO_CATEGORY,
    ASNReputationTable,
    ASNReputationTier,
    DNSProxyCache,
    HostCgroupStats,
    HyperLogLog64,
    LeakyBucketTracker,
    PacketEvent,
    SandboxTrafficSimulator,
    SketchPoller,
    TenantMetadata,
    VMSketch,
    apply_proxy_flow_shaping,
    generate_dataset,
)
from reo.schema import FEATURE_NAMES, extract_feature_matrix, validate_window


def _leakage_star(vals: np.ndarray, y_bin: np.ndarray, n_bins: int = 20) -> float:
    p_maj = max(float(y_bin.mean()), float(1.0 - y_bin.mean()))
    if p_maj >= 1.0:
        return 0.0
    if np.unique(vals).size <= n_bins:
        bins = vals
    else:
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(vals, qs))
        bins = np.digitize(vals, edges[1:-1]) if edges.size > 2 else np.zeros_like(vals)
    L = 0.0
    n = len(y_bin)
    for b in np.unique(bins):
        mask = bins == b
        p_pos = float(y_bin[mask].mean())
        L += (float(mask.sum()) / n) * max(p_pos, 1.0 - p_pos)
    return (L - p_maj) / (1.0 - p_maj)


def test_hll64_packing_and_cardinality() -> None:
    hll = HyperLogLog64()
    assert len(hll.raw_bytes) == 32
    assert hll.count() == 0

    # Test 4-bit register packing roundtrip
    for idx in range(64):
        val = (idx % 15) + 1
        hll.set_register(idx, val)
        assert hll.get_register(idx) == val
    assert len(hll.raw_bytes) == 32

    # Test cardinality estimation across scales
    for n_unique in (10, 50, 200, 1000):
        h = HyperLogLog64()
        for i in range(n_unique):
            ip = f"10.{(i >> 8) & 0xFF}.{i & 0xFF}.{(i * 7) & 0xFF}"
            port = 1024 + (i % 500)
            h.add_ip_port(ip, port)
        est = h.count()
        rel_err = abs(est - n_unique) / n_unique
        assert rel_err < 0.30, f"HLL64 estimate {est} drifted too far from {n_unique}"


def test_leaky_bucket_lazy_decay_and_lru() -> None:
    lb = LeakyBucketTracker(threshold=100.0, decay_rate_per_sec=20.0, max_entries=3)
    t0 = 1_000_000_000_000

    for i in range(100):
        lvl, overflow = lb.update("vm-0001", "198.51.100.1", t0 + i * 1_000_000, tokens=1.0)
        assert not overflow
        assert lvl <= 1.0

    # After 100ms, ~2 tokens decayed (20/s * 0.1s); 4 more burst packets cross 100.0 threshold
    for j in range(3):
        lvl, overflow = lb.update("vm-0001", "198.51.100.1", t0 + 100_000_000, tokens=1.0)
    assert overflow
    assert lvl > 1.0

    # After 3.0 seconds of silence, 60 tokens decay away (20/s * 3s)
    t_later = t0 + 100_000_000 + 3_000_000_000
    decayed_lvl = lb.peek_level("vm-0001", "198.51.100.1", t_later)
    assert 0.35 <= decayed_lvl <= 0.48

    # Bounded LRU eviction
    lb.update("vm-0001", "198.51.100.2", t_later, 1.0)
    lb.update("vm-0001", "198.51.100.3", t_later, 1.0)
    lb.update("vm-0001", "198.51.100.4", t_later, 1.0)
    assert len(lb) == 3


def test_dns_correlation_asn_and_crypto_aegis_sketch() -> None:
    dns = DNSProxyCache(max_entries=128)
    asn_table = ASNReputationTable()
    lb = LeakyBucketTracker(threshold=200.0, decay_rate_per_sec=20.0)
    sketch = VMSketch("vm-test01", leaky_bucket=lb, dns_cache=dns, asn_table=asn_table)

    t0 = 1_700_000_000_000_000_000
    # 2 DNS resolutions -> 2 trusted CDN connections, 1 raw IP to low-rep ASN, 1 to mining pool
    dns.record_resolution("vm-test01", "104.16.0.1", t0, ttl_ns=60_000_000_000)
    dns.record_resolution("vm-test01", "151.101.1.1", t0, ttl_ns=60_000_000_000)

    events = [
        PacketEvent("vm-test01", t0 + 10_000_000, "egress", 72, "104.16.0.1", 443, dst_asn=13335, is_syn=True, is_new_flow=True, is_tls=True, tls_cipher_suite=4865, tls_ext_count=12, tls_app_rec_len=120, tls_cluster_state="known_benign"),
        PacketEvent("vm-test01", t0 + 110_000_000, "egress", 80, "151.101.1.1", 443, dst_asn=54113, is_syn=True, is_new_flow=True, is_tls=True, tls_cipher_suite=4865, tls_ext_count=12, tls_app_rec_len=140, tls_cluster_state="known_benign"),
        PacketEvent("vm-test01", t0 + 210_000_000, "egress", 64, "185.220.101.1", 3333, dst_asn=49981, is_syn=True, is_new_flow=True),
        PacketEvent("vm-test01", t0 + 310_000_000, "egress", 64, "198.51.100.77", 4444, dst_asn=41378, is_syn=True, is_new_flow=True),
        # Additional periodic follow-up packets (same 100ms cadence, not new flows)
        PacketEvent("vm-test01", t0 + 410_000_000, "egress", 70, "185.220.101.1", 3333, dst_asn=49981),
        PacketEvent("vm-test01", t0 + 510_000_000, "egress", 70, "185.220.101.1", 3333, dst_asn=49981),
        PacketEvent("vm-test01", t0 + 610_000_000, "egress", 70, "185.220.101.1", 3333, dst_asn=49981),
        PacketEvent("vm-test01", t0 + 710_000_000, "egress", 70, "185.220.101.1", 3333, dst_asn=49981),
        PacketEvent("vm-test01", t0 + 810_000_000, "egress", 70, "185.220.101.1", 3333, dst_asn=49981),
        PacketEvent("vm-test01", t0 + 910_000_000, "egress", 70, "185.220.101.1", 3333, dst_asn=49981),
        PacketEvent("vm-test01", t0 + 920_000_000, "ingress", 1200, "104.16.0.1", 443, dst_asn=13335, is_syn_ack=True, is_tls=True),
        PacketEvent("vm-test01", t0 + 930_000_000, "ingress", 1200, "151.101.1.1", 443, dst_asn=54113, is_syn_ack=True, is_tls=True),
    ]
    for ev in events:
        sketch.ingest_packet(ev)

    # Confirm zero raw packets stored
    assert not hasattr(sketch, "packets")

    poller = SketchPoller()
    host = HostCgroupStats(cpu_util_mean=0.45, mem_ratio=0.50, interactive_io_ratio=0.25, active_long_lived_conns=2)
    tenant = TenantMetadata(account_age_bucket="7d_30d", plan_tier="pro", prior_clean_windows_bucket="11_100")
    w = poller.poll(sketch, host, window_start_ms=1_700_000_000_000, window_duration_ms=10_000, tenant=tenant, validate=True)

    assert w["dns_reputation"]["dns_preceded_conn_ratio"] == pytest.approx(0.5)
    assert w["dns_reputation"]["raw_ip_conn_ratio"] == pytest.approx(0.5)
    assert w["dns_reputation"]["trusted_asn_cdn_ratio"] == pytest.approx(0.5)
    assert w["dns_reputation"]["dst_reputation_bad_ratio"] == pytest.approx(0.5)
    assert w["dns_reputation"]["dst_known_mining_pool_hits"] == 1
    assert w["directional_flow"]["small_pkt_ratio_egress"] == pytest.approx(1.0)
    # Periodic 100ms spacing -> high periodicity & low CV
    assert w["directional_flow"]["egress_iat_cv"] < 0.2
    assert w["directional_flow"]["periodicity_score"] > 0.4

    # Expired DNS TTL should count as raw IP
    dns.record_resolution("vm-test01", "203.0.113.5", t0, ttl_ns=1_000_000)
    assert not dns.is_resolved("vm-test01", "203.0.113.5", t0 + 5_000_000)


def test_poller_latency_under_100_us() -> None:
    sketch = VMSketch("vm-bench01")
    t0 = 1_700_000_000_000_000_000
    for i in range(50):
        sketch.ingest_packet(
            PacketEvent("vm-bench01", t0 + i * 50_000_000, "egress", 128, "104.16.0.1", 443, dst_asn=13335, is_new_flow=(i == 0))
        )
    poller = SketchPoller()
    host = HostCgroupStats(cpu_util_mean=0.2, mem_ratio=0.3, interactive_io_ratio=0.6)
    tenant = TenantMetadata()

    # Warmup
    for _ in range(50):
        poller.poll(sketch, host, window_start_ms=1_700_000_000_000, tenant=tenant)

    n_iters = 2000
    start = time.perf_counter()
    for _ in range(n_iters):
        poller.poll(sketch, host, window_start_ms=1_700_000_000_000, tenant=tenant)
    elapsed_us = ((time.perf_counter() - start) / n_iters) * 1e6
    assert elapsed_us < 100.0, f"SketchPoller.poll took {elapsed_us:.1f} us (>= 100 us)"


def test_simulator_all_scenarios_validate_and_case_studies() -> None:
    sim = SandboxTrafficSimulator(seed=42)

    for scenario in ALL_SCENARIOS:
        traj = sim.generate_vm_trajectory(scenario, n_windows=6, validate=True)
        assert len(traj) == 6
        # Chronological timestamps for trajectory
        for i in range(1, len(traj)):
            assert traj[i]["envelope"]["window_start_ms"] > traj[i - 1]["envelope"]["window_start_ms"]
            assert traj[i]["envelope"]["vm_id"] == traj[0]["envelope"]["vm_id"]

    # Case study invariants
    hug_traj = sim.generate_vm_trajectory("ddos_distributed_threshold_hugging", n_windows=10)
    for w in hug_traj:
        assert w["fanout_scan"]["leaky_bucket_overflows"] == 0
        assert 0.70 <= w["fanout_scan"]["max_dst_ip_bucket_level"] < 1.0

    purple_traj = sim.generate_vm_trajectory("cryptojacking_purpleurchin_proxy", n_windows=12)
    assert sum(w["dns_reputation"]["dst_known_mining_pool_hits"] for w in purple_traj) <= 3
    for w in purple_traj:
        assert w["host_context"]["cgroup_cpu_util_mean"] >= 0.65
        assert w["host_context"]["interactive_io_ratio"] <= 0.06
        assert w["directional_flow"]["periodicity_score"] >= 0.50

    netlify_traj = sim.generate_vm_trajectory("cryptojacking_netlify_build_miner", n_windows=8)
    assert netlify_traj[0]["directional_flow"]["ingress_bytes"] > netlify_traj[2]["directional_flow"]["ingress_bytes"] or netlify_traj[2]["host_context"]["cgroup_cpu_util_mean"] >= 0.70

    railway_traj = sim.generate_vm_trajectory("proxy_relay_railway_farm", n_windows=8)
    for w in railway_traj:
        assert 0.65 <= w["directional_flow"]["bytes_out_in_ratio"] <= 1.45
        assert w["fanout_scan"]["active_tcp_udp_conns"] < 64
        assert w["fanout_scan"]["unique_dst_asns"] >= 6


def test_apply_proxy_flow_shaping_protocol_feasible() -> None:
    sim = SandboxTrafficSimulator(seed=7)
    base = sim.generate_vm_trajectory("c2_beacon_dns_tunnel", n_windows=1, validate=True)[0]
    rng = np.random.default_rng(99)
    shaped = apply_proxy_flow_shaping(base, rng)
    validate_window(shaped)

    assert shaped["directional_flow"]["egress_pkt_len_median"] > base["directional_flow"]["egress_pkt_len_median"]
    assert shaped["directional_flow"]["small_pkt_ratio_egress"] <= base["directional_flow"]["small_pkt_ratio_egress"]
    assert shaped["directional_flow"]["egress_iat_cv"] > base["directional_flow"]["egress_iat_cv"]
    assert shaped["directional_flow"]["periodicity_score"] < base["directional_flow"]["periodicity_score"]

    # Protocol/physical constraints preserved
    assert shaped["host_context"]["interactive_io_ratio"] == base["host_context"]["interactive_io_ratio"]
    assert shaped["host_context"]["cgroup_cpu_util_mean"] == base["host_context"]["cgroup_cpu_util_mean"]
    assert shaped["dns_reputation"] == base["dns_reputation"]
    assert shaped["envelope"] == base["envelope"]


def test_dataset_zero_identifier_leakage_and_realistic_overlap() -> None:
    windows, labels = generate_dataset(n_samples=2000, abuse_ratio=0.15, seed=42)
    assert len(windows) == 2000
    assert len(labels) == 2000

    # Check schema on sample & label distribution
    for w in windows[:250]:
        validate_window(w)

    y = np.array([1 if lbl != "benign" else 0 for lbl in labels], dtype=np.float64)
    assert abs(y.mean() - 0.15) < 0.01

    # Envelope fields must NOT leak the label
    ts_vals = np.array([w["envelope"]["window_start_ms"] for w in windows], dtype=np.float64)
    vm_hashes = np.array([hash(w["envelope"]["vm_id"]) for w in windows], dtype=np.float64)
    assert _leakage_star(ts_vals, y) < 0.10
    assert _leakage_star(vm_hashes, y) < 0.10
    assert abs(np.corrcoef(ts_vals, y)[0, 1]) < 0.08

    # No single behavioral feature should exceed L*(f) = 0.85
    X = extract_feature_matrix(windows, fast_subset=False)
    for idx, name in enumerate(FEATURE_NAMES):
        ls = _leakage_star(X[:, idx], y)
        assert ls < 0.85, f"Feature {name} leaked with L*={ls:.4f}"

    # Verify generate_labeled_records matches scenarios & categories
    sim = SandboxTrafficSimulator(seed=42)
    records = sim.generate_labeled_records(n_samples=300, abuse_ratio=0.20)
    assert len(records) == 300
    seen_scenarios = {r.scenario for r in records}
    assert set(BENIGN_SCENARIOS).issubset(seen_scenarios)
    assert set(MALICIOUS_SCENARIOS).issubset(seen_scenarios)
    for r in records:
        assert r.label == SCENARIO_TO_CATEGORY[r.scenario].value
