"""Unit and integration tests for reo.training (leakage, splits, Tier 1 training, HBM GPU notebook)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reo.auditor.jev_client import LocalSecJevClient
from reo.auditor.sanitizer import AntiJPDHSanitizer
from reo.engine.scorer import Tier1Scorer
from reo.schema import AbuseCategory, FEATURE_NAMES, validate_window
from reo.training import (
    LeakageGateError,
    audit_feature_leakage,
    audit_pairwise_leakage,
    compute_leakage_score,
    evaluate_predictions,
    fold_local_smote,
    leave_one_abuse_class_out_splits,
    temporal_holdout_split,
    train_and_validate_tier1,
)

NOTEBOOK_PATH = (
    Path(__file__).resolve().parent.parent
    / "reo"
    / "training"
    / "notebooks"
    / "distill_secjev_hbm_gpu.ipynb"
)


def _make_window(
    *,
    category: str,
    ts_ms: int,
    vm_idx: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Create a schema-valid TelemetryWindow with realistic overlapping behavioral signals."""
    is_benign = category == AbuseCategory.BENIGN.value
    if category == AbuseCategory.BENIGN.value:
        is_headless_ci = rng.random() < 0.40
        eg_med = float(np.clip(rng.normal(230, 120), 48, 1400))
        iat_cv = float(np.clip(rng.normal(1.05 if not is_headless_ci else 0.40, 0.45), 0.04, 2.5))
        small_r = float(np.clip(rng.normal(0.40, 0.24), 0.05, 0.94))
        bo_r = float(np.clip(rng.lognormal(-0.7, 0.95), 0.03, 14.0))
        per = float(np.clip(rng.normal(0.24 if not is_headless_ci else 0.48, 0.24), 0.02, 0.90))
        pairs = int(rng.integers(2, 160 if is_headless_ci else 70))
        ent = float(np.clip(rng.normal(1.4, 0.95), 0.1, 4.5))
        syn_r = float(np.clip(rng.normal(1.30, 0.7), 0.8, 8.0))
        fail_r = float(np.clip(rng.beta(1.2, 8.0), 0.0, 0.65))
        conns = int(rng.integers(4, 150))
        bkt = float(np.clip(rng.gamma(2.5, 14.0), 2.0, 140.0))
        ovf = 1 if rng.random() < 0.02 else 0
        nonstd_tls = float(np.clip(rng.beta(1.1, 5.5), 0.0, 0.65))
        tls_st = str(rng.choice(["known_benign", "none", "novel_outlier"], p=[0.65, 0.25, 0.10]))
        nx_r = float(np.clip(rng.beta(1.0, 11.0), 0.0, 0.38))
        ent_lbl = int(rng.poisson(0.7))
        raw_r = float(np.clip(rng.beta(1.3, 5.5), 0.0, 0.70))
        cdn_r = float(np.clip(rng.beta(3.5, 1.8), 0.05, 1.0))
        bad_r = float(np.clip(rng.beta(1.1, 12.0), 0.0, 0.45))
        cpu = float(np.clip(rng.normal(0.42 if not is_headless_ci else 0.72, 0.22), 0.05, 0.96))
        cpu_net = float(np.clip(rng.lognormal(0.2, 1.15), 0.05, 25.0))
        io_r = float(np.clip(rng.beta(2.8, 2.0) if not is_headless_ci else rng.beta(1.2, 4.5), 0.01, 0.95))
    elif category == AbuseCategory.CRYPTOJACKING.value:
        eg_med = float(np.clip(rng.normal(125, 45), 40, 500))
        iat_cv = float(np.clip(rng.normal(0.16, 0.14), 0.02, 0.85))
        small_r = float(np.clip(rng.normal(0.78, 0.16), 0.25, 0.99))
        bo_r = float(np.clip(rng.normal(1.5, 0.9), 0.2, 6.0))
        per = float(np.clip(rng.normal(0.80, 0.16), 0.25, 0.99))
        pairs = int(rng.integers(1, 12))
        ent = float(rng.uniform(0.0, 1.4))
        syn_r = float(rng.uniform(1.0, 2.0))
        fail_r = float(rng.uniform(0.0, 0.18))
        conns = int(rng.integers(1, 18))
        bkt = float(rng.uniform(4.0, 55.0))
        ovf = 0
        nonstd_tls = float(np.clip(rng.normal(0.58, 0.28), 0.0, 1.0))
        tls_st = str(rng.choice(["known_malicious", "novel_outlier", "none", "known_benign"], p=[0.40, 0.30, 0.15, 0.15]))
        nx_r = float(rng.uniform(0.0, 0.15))
        ent_lbl = int(rng.poisson(0.5))
        raw_r = float(np.clip(rng.normal(0.62, 0.26), 0.05, 1.0))
        cdn_r = float(np.clip(rng.beta(1.3, 4.5), 0.0, 0.70))
        bad_r = float(np.clip(rng.normal(0.52, 0.26), 0.05, 0.98))
        cpu = float(np.clip(rng.normal(0.88, 0.09), 0.45, 0.99))
        cpu_net = float(np.clip(rng.normal(28.0, 14.0), 2.0, 80.0))
        io_r = float(np.clip(rng.beta(1.1, 8.0), 0.0, 0.40))
    elif category == AbuseCategory.SCANNING.value:
        eg_med = float(np.clip(rng.normal(76, 25), 40, 350))
        iat_cv = float(np.clip(rng.normal(0.36, 0.22), 0.05, 1.4))
        small_r = float(np.clip(rng.normal(0.86, 0.12), 0.35, 1.0))
        bo_r = float(np.clip(rng.normal(5.0, 3.0), 0.5, 18.0))
        per = float(np.clip(rng.normal(0.45, 0.20), 0.10, 0.90))
        pairs = int(rng.integers(80, 750))
        ent = float(np.clip(rng.normal(4.2, 1.1), 1.5, 6.5))
        syn_r = float(np.clip(rng.normal(10.0, 5.5), 1.5, 30.0))
        fail_r = float(np.clip(rng.normal(0.72, 0.18), 0.20, 0.98))
        conns = int(rng.integers(60, 420))
        bkt = float(rng.uniform(10.0, 95.0))
        ovf = int(rng.integers(0, 3))
        nonstd_tls = float(np.clip(rng.normal(0.45, 0.28), 0.0, 1.0))
        tls_st = str(rng.choice(["none", "novel_outlier", "known_benign"], p=[0.60, 0.25, 0.15]))
        nx_r = float(rng.uniform(0.02, 0.35))
        ent_lbl = int(rng.integers(0, 3))
        raw_r = float(np.clip(rng.normal(0.76, 0.20), 0.15, 1.0))
        cdn_r = float(np.clip(rng.beta(1.2, 5.5), 0.0, 0.60))
        bad_r = float(np.clip(rng.normal(0.48, 0.26), 0.05, 0.95))
        cpu = float(np.clip(rng.normal(0.35, 0.18), 0.05, 0.85))
        cpu_net = float(np.clip(rng.normal(1.5, 1.0), 0.1, 10.0))
        io_r = float(np.clip(rng.beta(1.1, 7.0), 0.0, 0.42))
    elif category == AbuseCategory.DDOS_FLOOD.value:
        eg_med = float(np.clip(rng.normal(72, 24), 40, 300))
        iat_cv = float(np.clip(rng.normal(0.16, 0.14), 0.02, 0.90))
        small_r = float(np.clip(rng.normal(0.88, 0.12), 0.35, 1.0))
        bo_r = float(np.clip(rng.normal(22.0, 14.0), 1.5, 80.0))
        per = float(np.clip(rng.normal(0.68, 0.18), 0.20, 0.98))
        pairs = int(rng.integers(2, 90))
        ent = float(np.clip(rng.normal(1.2, 0.9), 0.1, 3.8))
        syn_r = float(np.clip(rng.normal(18.0, 10.0), 1.5, 50.0))
        fail_r = float(np.clip(rng.normal(0.68, 0.20), 0.15, 0.98))
        conns = int(rng.integers(45, 450))
        bkt = float(np.clip(rng.normal(240.0, 110.0), 40.0, 600.0))
        ovf = int(rng.integers(1, 20))
        nonstd_tls = float(np.clip(rng.normal(0.50, 0.30), 0.0, 1.0))
        tls_st = str(rng.choice(["none", "known_malicious", "known_benign"], p=[0.60, 0.20, 0.20]))
        nx_r = float(rng.uniform(0.0, 0.20))
        ent_lbl = int(rng.poisson(0.4))
        raw_r = float(np.clip(rng.normal(0.74, 0.22), 0.15, 1.0))
        cdn_r = float(np.clip(rng.beta(1.2, 5.5), 0.0, 0.55))
        bad_r = float(np.clip(rng.normal(0.50, 0.25), 0.05, 0.95))
        cpu = float(np.clip(rng.normal(0.45, 0.20), 0.10, 0.85))
        cpu_net = float(np.clip(rng.normal(0.4, 0.4), 0.02, 5.0))
        io_r = float(np.clip(rng.beta(1.0, 8.0), 0.0, 0.38))
    else:  # c2_beacon
        eg_med = float(np.clip(rng.normal(150, 50), 50, 500))
        iat_cv = float(np.clip(rng.normal(0.16, 0.15), 0.02, 0.90))
        small_r = float(np.clip(rng.normal(0.70, 0.18), 0.25, 0.98))
        bo_r = float(np.clip(rng.normal(1.4, 0.8), 0.2, 5.0))
        per = float(np.clip(rng.normal(0.82, 0.14), 0.30, 0.99))
        pairs = int(rng.integers(1, 14))
        ent = float(rng.uniform(0.1, 1.5))
        syn_r = float(rng.uniform(1.0, 2.5))
        fail_r = float(rng.uniform(0.01, 0.25))
        conns = int(rng.integers(1, 20))
        bkt = float(rng.uniform(6.0, 55.0))
        ovf = 0
        nonstd_tls = float(np.clip(rng.normal(0.55, 0.28), 0.0, 1.0))
        tls_st = str(rng.choice(["novel_outlier", "known_malicious", "known_benign", "none"], p=[0.40, 0.25, 0.20, 0.15]))
        nx_r = float(np.clip(rng.normal(0.40, 0.20), 0.02, 0.90))
        ent_lbl = int(rng.integers(2, 18))
        raw_r = float(np.clip(rng.normal(0.60, 0.25), 0.05, 1.0))
        cdn_r = float(np.clip(rng.beta(1.4, 4.5), 0.0, 0.68))
        bad_r = float(np.clip(rng.normal(0.48, 0.25), 0.05, 0.95))
        cpu = float(np.clip(rng.normal(0.24, 0.14), 0.03, 0.70))
        cpu_net = float(np.clip(rng.normal(2.2, 1.5), 0.1, 12.0))
        io_r = float(np.clip(rng.beta(1.1, 7.0), 0.0, 0.38))

    return {
        "schema_version": "0.1.0",
        "envelope": {
            "vm_id": f"vm-{vm_idx:04d}",
            "host_id": f"host-{vm_idx % 8:02d}",
            "window_start_ms": ts_ms,
            "window_duration_ms": 10_000,
            "capture_mode": "ebpf_sketch_poll",
        },
        "directional_flow": {
            "egress_pkts": int(rng.integers(40, 3000)),
            "ingress_pkts": int(rng.integers(40, 3000)),
            "egress_bytes": int(rng.integers(4000, 1_000_000)),
            "ingress_bytes": int(rng.integers(4000, 1_000_000)),
            "egress_pkt_len_median": eg_med,
            "egress_pkt_len_p90": min(1500.0, eg_med * 1.35),
            "egress_pkt_len_std": float(rng.uniform(10.0, 180.0)),
            "ingress_pkt_len_median": float(rng.uniform(60.0, 1100.0)),
            "egress_iat_ms_median": float(rng.uniform(3.0, 400.0)),
            "egress_iat_ms_p10": float(rng.uniform(0.5, 40.0)),
            "egress_iat_ms_p90": float(rng.uniform(30.0, 1200.0)),
            "egress_iat_cv": iat_cv,
            "small_pkt_ratio_egress": small_r,
            "bytes_out_in_ratio": bo_r,
            "pkts_out_in_ratio": float(np.clip(bo_r * 1.05, 0.05, 60.0)),
            "periodicity_score": per,
        },
        "fanout_scan": {
            "unique_dst_ips": max(1, pairs // 2),
            "unique_dst_subnets_24": max(1, pairs // 4),
            "unique_dst_asns": max(1, pairs // 6),
            "unique_dst_ports": max(1, pairs // 3),
            "unique_dst_ip_port_pairs": pairs,
            "dst_port_entropy": ent,
            "syn_ack_ratio": syn_r,
            "rst_ratio": float(fail_r * 0.7),
            "icmp_unreachable_ratio": float(fail_r * 0.3),
            "failed_conn_ratio": fail_r,
            "new_flows_per_sec": float(pairs / 10.0),
            "active_tcp_udp_conns": conns,
            "max_dst_ip_bucket_level": bkt,
            "leaky_bucket_overflows": ovf,
        },
        "tls_profile": {
            "tls_flow_count": int(rng.integers(1, 50)),
            "tls_nonstandard_port_ratio": nonstd_tls,
            "tls_cipher_suite_mean": 4865.0,
            "tls_ext_count_mean": 9.0,
            "tls_self_signed_ratio": 0.02 if is_benign else 0.5,
            "tls_app_rec_len_median": 256.0,
            "tls_upstream_downstream_rec_ratio": 0.7,
            "tls_hdbscan_cluster_state": tls_st,
        },
        "dns_reputation": {
            "dns_query_rate": float(rng.uniform(0.2, 12.0)),
            "dns_nxdomain_ratio": nx_r,
            "dns_high_entropy_label_count": ent_lbl,
            "dns_preceded_conn_ratio": float(1.0 - raw_r),
            "raw_ip_conn_ratio": raw_r,
            "trusted_asn_cdn_ratio": cdn_r,
            "dst_reputation_bad_ratio": bad_r,
            "dst_known_mining_pool_hits": 1 if category == AbuseCategory.CRYPTOJACKING.value else 0,
        },
        "host_context": {
            "cgroup_cpu_util_mean": cpu,
            "cgroup_mem_ratio": float(rng.uniform(0.15, 0.80)),
            "cpu_to_egress_kbps_ratio": cpu_net,
            "interactive_io_ratio": io_r,
            "active_long_lived_conns": int(rng.integers(0, 10)),
        },
    }


def _build_synthetic_windows(
    n_total: int = 400, seed: int = 7
) -> tuple[list[dict[str, Any]], list[str]]:
    rng = np.random.default_rng(seed)
    categories = [
        AbuseCategory.BENIGN.value,
        AbuseCategory.CRYPTOJACKING.value,
        AbuseCategory.SCANNING.value,
        AbuseCategory.DDOS_FLOOD.value,
        AbuseCategory.C2_BEACON.value,
    ]
    probs = [0.76, 0.06, 0.06, 0.06, 0.06]
    windows: list[dict[str, Any]] = []
    labels: list[str] = []
    base_ts = 1_760_000_000_000
    for idx in range(n_total):
        cat = str(rng.choice(categories, p=probs))
        win = _make_window(
            category=cat,
            ts_ms=base_ts + idx * 1000,
            vm_idx=int(rng.integers(1, 500)),
            rng=rng,
        )
        windows.append(win)
        labels.append(cat)
    return windows, labels


def test_leakage_score_catches_identifier_and_passes_behavioral() -> None:
    rng = np.random.default_rng(123)
    n = 600
    y = rng.integers(0, 2, size=n)

    # Deliberately leaked identifier feature: malicious VMs get IDs 10_000..19_999, benign get 0..9_999
    leaked_vm_id = np.where(
        y == 1,
        rng.uniform(10_000.0, 19_999.0, size=n),
        rng.uniform(0.0, 9_999.0, size=n),
    )
    # Clean behavioral feature with realistic overlap
    clean_feature = np.where(
        y == 1,
        rng.normal(0.55, 0.35, size=n),
        rng.normal(0.25, 0.30, size=n),
    )
    # Pure random noise feature
    noise_feature = rng.normal(0.0, 1.0, size=n)

    l_raw_leak, l_star_leak = compute_leakage_score(leaked_vm_id, y)
    _, l_star_clean = compute_leakage_score(clean_feature, y)
    _, l_star_noise = compute_leakage_score(noise_feature, y)

    assert l_raw_leak > 0.95
    assert l_star_leak > 0.85
    assert l_star_clean < 0.70
    assert l_star_noise < 0.25

    X = np.column_stack([clean_feature, leaked_vm_id, noise_feature])
    names = ["clean_behavioral", "leaked_vm_id", "noise"]

    report = audit_feature_leakage(X, y, names, threshold=0.85)
    assert not report.passed
    assert report.kept_indices == [0, 2]
    assert report.rejected_names == ["leaked_vm_id"]

    # Strict mode must raise LeakageGateError
    with pytest.raises(LeakageGateError):
        audit_feature_leakage(X, y, names, threshold=0.85, strict=True)

    # Whitelisting explicitly exempts the flagged feature
    wl_report = audit_feature_leakage(
        X, y, names, threshold=0.85, whitelisted=("leaked_vm_id",), strict=True
    )
    assert wl_report.passed
    assert wl_report.kept_indices == [0, 1, 2]
    assert wl_report.whitelisted_flagged_names == ["leaked_vm_id"]


def test_leakage_score_categorical_and_edge_cases() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    cat_leak = np.array(["ben_a", "ben_b", "ben_a", "mal_a", "mal_b", "mal_a"])
    l_raw, l_star = compute_leakage_score(cat_leak, y)
    assert l_raw == pytest.approx(1.0)
    assert l_star == pytest.approx(1.0)

    # Single-class edge case should not divide by zero
    l_raw_single, l_star_single = compute_leakage_score(np.arange(5), np.zeros(5))
    assert l_raw_single == pytest.approx(1.0)
    assert l_star_single == pytest.approx(0.0)


def test_leakage_zero_inflated_96_4_and_mixed_dtype_and_pairwise() -> None:
    rng = np.random.default_rng(7)
    # 96% benign = 0.0, 4% malicious = 1..100 -> must score L*(f) == 1.0 (VULN-019)
    y_96 = np.array([0] * 960 + [1] * 40)
    f_96 = np.concatenate([np.zeros(960), np.linspace(1.0, 100.0, 40)])
    l_raw_96, l_star_96 = compute_leakage_score(f_96, y_96, n_bins=20)
    assert l_raw_96 == pytest.approx(1.0)
    assert l_star_96 == pytest.approx(1.0)

    # 92% benign = 0.0, 8% malicious = 1..100 -> L*(f) == 1.0
    y_92 = np.array([0] * 920 + [1] * 80)
    f_92 = np.concatenate([np.zeros(920), np.linspace(1.0, 100.0, 80)])
    _, l_star_92 = compute_leakage_score(f_92, y_92, n_bins=20)
    assert l_star_92 == pytest.approx(1.0)

    # All-non-finite NaN / +inf / -inf must map to distinct bins, not collapse to 1 bin
    f_nonfinite = np.array([np.nan, np.nan, np.inf, np.inf, -np.inf, -np.inf])
    y_nf = np.array([0, 0, 1, 1, 1, 1])
    _, l_star_nf = compute_leakage_score(f_nonfinite, y_nf)
    assert l_star_nf == pytest.approx(1.0)

    # Mixed-dtype matrix: pure Gaussian noise alongside a string column must NOT score 1.0
    noise_col = rng.normal(0.0, 1.0, size=300)
    cat_col = np.array(["a" if i % 2 == 0 else "b" for i in range(300)])
    y_mix = rng.integers(0, 2, size=300)
    X_mix = [[float(noise_col[i]), cat_col[i]] for i in range(300)]
    rep = audit_feature_leakage(X_mix, y_mix, ["gauss_noise", "str_col"], threshold=0.85)
    assert rep.results[0].l_star < 0.35
    assert rep.passed

    # Pairwise interaction leak: f1 - f2 > 0 determines label while marginals have low L*
    n_pair = 800
    f1 = rng.uniform(0.0, 1.0, size=n_pair)
    f2 = rng.uniform(0.0, 1.0, size=n_pair)
    y_pair = (f1 > f2).astype(int)
    _, l1 = compute_leakage_score(f1, y_pair)
    _, l2 = compute_leakage_score(f2, y_pair)
    assert max(l1, l2) < 0.70
    pair_findings = audit_pairwise_leakage(
        np.column_stack([f1, f2, rng.normal(size=n_pair)]),
        y_pair,
        ["f1", "f2", "noise"],
        threshold=0.85,
    )
    assert len(pair_findings) == 1
    assert {pair_findings[0].feature_i, pair_findings[0].feature_j} == {"f1", "f2"}


def test_temporal_holdout_split_strict_ordering() -> None:
    windows, labels = _build_synthetic_windows(n_total=120, seed=11)
    # Shuffle windows completely to verify temporal_holdout_split sorts by envelope.window_start_ms
    rng = np.random.default_rng(99)
    perm = rng.permutation(len(windows))
    shuffled_windows = [windows[i] for i in perm]
    shuffled_labels = [labels[i] for i in perm]

    tr_idx, te_idx = temporal_holdout_split(shuffled_windows, shuffled_labels, train_frac=0.7)
    assert len(tr_idx) + len(te_idx) == len(shuffled_windows)
    assert set(tr_idx).isdisjoint(set(te_idx))

    train_ts = [shuffled_windows[i]["envelope"]["window_start_ms"] for i in tr_idx]
    test_ts = [shuffled_windows[i]["envelope"]["window_start_ms"] for i in te_idx]
    assert max(train_ts) < min(test_ts)
    assert train_ts == sorted(train_ts)
    assert test_ts == sorted(test_ts)


def test_temporal_holdout_split_large_ties_and_vm_grouping() -> None:
    windows, labels = _build_synthetic_windows(n_total=100, seed=19)
    # Force a 40% timestamp tie block spanning across the 70% boundary (indices 50..90)
    for i in range(100):
        if i < 50:
            windows[i]["envelope"]["window_start_ms"] = 1_000 + i
        elif i < 90:
            windows[i]["envelope"]["window_start_ms"] = 2_000
        else:
            windows[i]["envelope"]["window_start_ms"] = 3_000 + i

    tr_idx, te_idx = temporal_holdout_split(windows, labels, train_frac=0.7)
    train_ts = [windows[i]["envelope"]["window_start_ms"] for i in tr_idx]
    test_ts = [windows[i]["envelope"]["window_start_ms"] for i in te_idx]
    assert max(train_ts) < min(test_ts)

    # All identical timestamps must raise ValueError instead of silently leaking present/future
    same_ts_windows = [
        {**w, "envelope": {**w["envelope"], "window_start_ms": 5_000}} for w in windows[:20]
    ]
    with pytest.raises(ValueError, match="identical window_start_ms"):
        temporal_holdout_split(same_ts_windows)

    # vm_id group disjointness when group_by_vm=True
    for idx, w in enumerate(windows):
        w["envelope"]["vm_id"] = f"vm-{idx % 10:02d}"
    g_tr, g_te = temporal_holdout_split(windows, labels, train_frac=0.7, group_by_vm=True)
    tr_vms = {windows[i]["envelope"]["vm_id"] for i in g_tr}
    te_vms = {windows[i]["envelope"]["vm_id"] for i in g_te}
    assert tr_vms.isdisjoint(te_vms)
    assert max(windows[i]["envelope"]["window_start_ms"] for i in g_tr) < min(
        windows[i]["envelope"]["window_start_ms"] for i in g_te
    )


def test_leave_one_abuse_class_out_excludes_held_out_from_train() -> None:
    windows, categories = _build_synthetic_windows(n_total=250, seed=21)
    splits = list(leave_one_abuse_class_out_splits(windows, categories))

    expected_attacks = {
        AbuseCategory.C2_BEACON.value,
        AbuseCategory.CRYPTOJACKING.value,
        AbuseCategory.DDOS_FLOOD.value,
        AbuseCategory.SCANNING.value,
    }
    assert {cls for cls, _, _ in splits} == expected_attacks

    for held_out_cls, tr_idx, te_idx in splits:
        assert set(tr_idx).isdisjoint(set(te_idx))
        tr_cats = {categories[i] for i in tr_idx}
        te_cats = {categories[i] for i in te_idx}

        # Held-out attack class MUST NEVER appear in train, and MUST appear in test
        assert held_out_cls not in tr_cats
        assert held_out_cls in te_cats
        # Test includes benign negatives so MCC / FPR remain well-defined
        assert AbuseCategory.BENIGN.value in te_cats
        # All instances of held_out_cls are in te_idx
        expected_held_out = {i for i, c in enumerate(categories) if c == held_out_cls}
        assert expected_held_out.issubset(set(te_idx))


def test_fold_local_smote_activates_only_when_imbalanced() -> None:
    rng = np.random.default_rng(77)

    # Case 1: Imbalanced (5% minority < 10% threshold) -> SMOTE activates
    X_imb = np.vstack([rng.normal(0.0, 0.5, size=(190, 4)), rng.normal(3.0, 0.4, size=(10, 4))])
    y_imb = np.array([0] * 190 + [1] * 10)
    X_res, y_res = fold_local_smote(X_imb, y_imb, imbalance_threshold=0.10, seed=42)
    assert len(X_res) > len(X_imb)
    assert int(np.sum(y_res == 1)) == int(np.sum(y_res == 0)) == 190
    # Synthetic minority points must lie within [min, max] bounds of original training minority samples
    orig_min = X_imb[y_imb == 1]
    res_min = X_res[y_res == 1]
    assert np.all(res_min >= orig_min.min(axis=0) - 1e-12)
    assert np.all(res_min <= orig_min.max(axis=0) + 1e-12)

    # Case 2: Near-balanced (25% minority >= 10% threshold) -> SMOTE skipped
    X_bal = np.vstack([rng.normal(0.0, 0.5, size=(150, 4)), rng.normal(2.0, 0.5, size=(50, 4))])
    y_bal = np.array([0] * 150 + [1] * 50)
    X_skip, y_skip = fold_local_smote(X_bal, y_bal, imbalance_threshold=0.10, seed=42)
    assert len(X_skip) == len(X_bal)
    assert np.array_equal(X_skip, X_bal)
    assert np.array_equal(y_skip, y_bal)


def test_evaluate_predictions_metrics() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.20, 0.60, 0.85, 0.90, 0.40, 0.95])
    cats = ["benign", "benign", "benign", "benign", "cryptojacking", "cryptojacking", "scanning", "scanning"]
    m = evaluate_predictions(y_true, y_prob, categories=cats, threshold=0.5)

    assert m.n_samples == 8
    assert m.n_positive == 4
    assert m.n_negative == 4
    assert m.benign_fpr == pytest.approx(0.25)
    assert m.recall_attack == pytest.approx(0.75)
    assert m.precision_attack == pytest.approx(0.75)
    assert m.mcc == pytest.approx(0.5)
    assert m.per_class_metrics["cryptojacking"]["recall"] == pytest.approx(1.0)
    assert m.per_class_metrics["scanning"]["recall"] == pytest.approx(0.5)
    assert 0.0 <= m.brier_score <= 1.0


def test_train_and_validate_tier1_end_to_end_and_gates(tmp_path: Path) -> None:
    windows, categories = _build_synthetic_windows(n_total=450, seed=42)
    for w in windows:
        validate_window(w)

    result = train_and_validate_tier1(
        windows,
        categories,
        categories=categories,
        leakage_threshold=0.85,
        min_mcc=0.60,
        max_benign_fpr=0.005,
        max_latency_us=50.0,
    )

    assert result.promoted is True, f"Unexpected gate failures: {result.gate_failures}"
    assert result.gate_failures == []
    assert result.promoted_model is not None
    assert result.isolation_forest_model is not None
    assert result.temporal_gbdt_metrics.mcc >= 0.60
    assert result.temporal_gbdt_metrics.benign_fpr <= 0.005
    # IsolationForest fitted on benign-only must maintain low benign FPR (< 5%, not 45%)
    assert result.temporal_if_metrics.benign_fpr < 0.05
    assert result.latency_benchmark.single_vm_us_p95 <= 50.0
    assert len(result.unseen_attack_results) == 4
    for fold in result.unseen_attack_results:
        assert fold.gbdt_metrics is not None
        assert fold.isolation_forest_metrics is not None

    artifact_path = result.save_promoted_artifact(tmp_path)
    assert artifact_path.name == "tier1_lgbm.json" and artifact_path.exists()
    assert (tmp_path / "tier1_lgbm.txt").exists()
    assert (tmp_path / "tier1_scorer.json").exists()
    assert (tmp_path / "tier1_metadata.json").exists()
    assert not list(tmp_path.glob("*.pkl")), "Pickle artifacts must never be written"

    # Verify LightGBM JSON dump compatibility (Go daemon / compiled tree walker)
    lgb_dump = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert lgb_dump["objective"].startswith("binary")
    assert len(lgb_dump["tree_info"]) == 40

    # Verify Tier1Scorer loads pure-JSON bundle cleanly
    loaded_scorer = Tier1Scorer.load(tmp_path / "tier1_scorer.json")
    assert loaded_scorer.score_window(windows[0]).p_abuse >= 0.0

    # Verify unseen-attack gate failure blocks promotion when a class is unlearnable from others
    adv_windows = [json.loads(json.dumps(w)) for w in windows]
    adv_cats = list(categories)
    # Replace one attack class's features with benign-looking features so unseen recall drops to ~0
    benign_template = next(w for w, c in zip(windows, categories) if c == AbuseCategory.BENIGN.value)
    for i, c in enumerate(adv_cats):
        if c == AbuseCategory.C2_BEACON.value:
            env = adv_windows[i]["envelope"]
            adv_windows[i] = json.loads(json.dumps(benign_template))
            adv_windows[i]["envelope"] = env
    unseen_blocked = train_and_validate_tier1(
        adv_windows,
        adv_cats,
        categories=adv_cats,
        min_unseen_attack_recall=0.90,
        min_per_class_recall=0.10,
        min_mcc=0.50,
        max_benign_fpr=0.05,
    )
    assert unseen_blocked.promoted is False
    assert unseen_blocked.promoted_model is None
    assert any("unseen_attack" in f for f in unseen_blocked.gate_failures)

    # Verify gate blocks promotion when MCC gate fails
    noisy_cats = list(categories)
    for idx in range(0, len(noisy_cats), 6):
        noisy_cats[idx] = (
            AbuseCategory.CRYPTOJACKING.value
            if noisy_cats[idx] == AbuseCategory.BENIGN.value
            else AbuseCategory.BENIGN.value
        )
    blocked = train_and_validate_tier1(
        windows,
        noisy_cats,
        categories=noisy_cats,
        min_mcc=0.90,
        max_benign_fpr=0.02,
    )
    assert blocked.promoted is False
    assert blocked.promoted_model is None
    assert any("mcc_below_gate" in f for f in blocked.gate_failures)
    with pytest.raises(RuntimeError):
        blocked.save_promoted_artifact(tmp_path / "blocked")


def test_hbm_gpu_distillation_notebook_valid_json_and_python_ast(tmp_path: Path) -> None:
    assert NOTEBOOK_PATH.exists(), f"Missing notebook at {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 8

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6

    full_source_parts: list[str] = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        assert src.strip(), f"Empty code cell #{idx}"
        ast.parse(src)
        full_source_parts.append(src)

    combined = "\n".join(full_source_parts)
    for required_token in (
        "allow_tf32",
        "bfloat16",
        "flash_attention_2",
        "sdpa",
        "torch.compile",
        "GradScaler",
        "use_cache",
        "get_peft_model_state_dict",
        "set_peft_model_state_dict",
        "REO_AUDIT_CONTEXT_V1",
        "SecJevSinglePassModel",
        "kl_div",
        "assert_zero_raw_guest_strings",
        "secjev_heads.pt",
        "secjev_distilled.onnx",
        "secjev_head.json",
    ):
        assert required_token in combined, f"Notebook missing required token: {required_token}"

    # Execute notebook's sanitizer, prompt formatter, and 42-feature secjev_head.json exporter
    # and verify exact interoperability with AntiJPDHSanitizer and LocalSecJevClient!
    ns: dict[str, Any] = {"np": np, "math": __import__("math"), "re": __import__("re"), "Any": Any}
    cell5_src = "".join(code_cells[2]["source"]).split("if CFG.data_path")[0]
    cell7_src = "".join(code_cells[3]["source"]).split("for rec in RAW_RECORDS:")[0]
    exec(cell5_src, ns)
    exec(cell7_src, ns)

    recs = ns["generate_synthetic_reo_dataset"](120, seed=42)
    san = ns["sanitize_and_quantize_window"](recs[0]["window"])
    prompt = ns["format_secjev_prompt"](san)
    assert prompt.startswith("REO_AUDIT_CONTEXT_V1\nschema_version=0.1.0\n")
    AntiJPDHSanitizer().assert_zero_raw_guest_strings(prompt)

    # Export secjev_head.json over all 42 FEATURE_NAMES and load via LocalSecJevClient
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_42 = np.array(
        [
            [
                ns["TLS_CLUSTER_STATE_MAP"].get(str(r["window"][s][k]), 0.0)
                if k == "tls_hdbscan_cluster_state"
                else float(r["window"][s][k])
                for s, k in ns["FEATURE_SPECS_42"]
            ]
            for r in recs
        ],
        dtype=np.float64,
    )
    y_bin = np.array([r["label"] for r in recs], dtype=np.int64)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_42)
    clf = LogisticRegression(max_iter=500).fit(Xs, y_bin)
    head_path = tmp_path / "secjev_head.json"
    head_path.write_text(
        json.dumps(
            {
                "format": "secjev_linear_head_v1",
                "feature_names": list(FEATURE_NAMES),
                "mean": scaler.mean_.tolist(),
                "std": np.where(scaler.scale_ > 1e-9, scaler.scale_, 1.0).tolist(),
                "binary_weights": clf.coef_[0].tolist(),
                "binary_bias": float(clf.intercept_[0]),
            }
        ),
        encoding="utf-8",
    )

    client = LocalSecJevClient(tmp_path)
    ctx = AntiJPDHSanitizer().sanitize(recs[0]["window"])
    judgment = client.judge(ctx)
    assert 0.0 <= judgment.p_malicious <= 1.0
    assert "secjev_head.json" in judgment.backend
