"""Tests for centralized Reo configuration loading, validation, and builder hydration."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from reo.auditor.sampler import AuditStratum, StratifiedAuditSampler
from reo.config import (
    DEFAULT_CONFIGS_DIR,
    ReoConfig,
    build_heuristic_bank_from_config,
    build_sampler_from_config,
    build_trust_tracker_from_config,
    get_curated_allowlist_asns,
    get_curated_allowlist_domains,
    load_reo_config,
)
from reo.engine.heuristics import HeuristicBank
from reo.engine.scorer import Tier1Scorer
from reo.engine.trust import TrustTracker
from reo.schema import EnforcementBand


def _write_config_dir(tmp_path: Path, cfg: ReoConfig) -> Path:
    (tmp_path / "heuristics_default.json").write_text(
        json.dumps(cfg.heuristics, indent=2), encoding="utf-8"
    )
    (tmp_path / "trust_bands.json").write_text(
        json.dumps(cfg.trust_bands, indent=2), encoding="utf-8"
    )
    (tmp_path / "curated_allowlist.json").write_text(
        json.dumps(cfg.curated_allowlist, indent=2), encoding="utf-8"
    )
    return tmp_path


def _make_flood_window(vm_id: str = "vm_cfg_flood_01") -> dict[str, Any]:
    return {
        "schema_version": "0.1.0",
        "envelope": {
            "vm_id": vm_id,
            "host_id": "host_01",
            "window_start_ms": 1_700_000_000_000,
            "window_duration_ms": 10_000,
            "capture_mode": "ebpf_sketch_poll",
        },
        "tenant_context": {
            "plan_tier": "enterprise",
            "account_age_bucket": "gt_30d",
            "prior_clean_windows_bucket": "gt_100",
        },
        "directional_flow": {
            "egress_pkts": 500,
            "ingress_pkts": 50,
            "egress_bytes": 200_000,
            "ingress_bytes": 10_000,
            "egress_pkt_len_median": 400.0,
            "egress_pkt_len_p90": 512.0,
            "egress_pkt_len_std": 20.0,
            "ingress_pkt_len_median": 128.0,
            "egress_iat_ms_median": 20.0,
            "egress_iat_ms_p10": 5.0,
            "egress_iat_ms_p90": 40.0,
            "egress_iat_cv": 0.4,
            "small_pkt_ratio_egress": 0.2,
            "bytes_out_in_ratio": 20.0,
            "pkts_out_in_ratio": 10.0,
            "periodicity_score": 0.2,
        },
        "fanout_scan": {
            "unique_dst_ips": 1,
            "unique_dst_subnets_24": 1,
            "unique_dst_asns": 1,
            "unique_dst_ports": 1,
            "unique_dst_ip_port_pairs": 1,
            "dst_port_entropy": 0.0,
            "syn_ack_ratio": 1.2,
            "rst_ratio": 0.01,
            "icmp_unreachable_ratio": 0.0,
            "failed_conn_ratio": 0.01,
            "new_flows_per_sec": 2.0,
            "active_tcp_udp_conns": 10,
            "max_dst_ip_bucket_level": 1.8,
            "leaky_bucket_overflows": 5,
        },
        "tls_profile": {
            "tls_flow_count": 0,
            "tls_nonstandard_port_ratio": 0.0,
            "tls_cipher_suite_mean": 0.0,
            "tls_ext_count_mean": 0.0,
            "tls_self_signed_ratio": 0.0,
            "tls_app_rec_len_median": 0.0,
            "tls_upstream_downstream_rec_ratio": 0.0,
            "tls_hdbscan_cluster_state": "none",
        },
        "dns_reputation": {
            "dns_query_rate": 0.0,
            "dns_nxdomain_ratio": 0.0,
            "dns_high_entropy_label_count": 0,
            "dns_preceded_conn_ratio": 0.0,
            "raw_ip_conn_ratio": 0.9,
            "trusted_asn_cdn_ratio": 0.0,
            "dst_reputation_bad_ratio": 0.8,
            "dst_known_mining_pool_hits": 0,
        },
        "host_context": {
            "cgroup_cpu_util_mean": 0.2,
            "cgroup_mem_ratio": 0.2,
            "cpu_to_egress_kbps_ratio": 0.01,
            "interactive_io_ratio": 0.1,
            "active_long_lived_conns": 1,
        },
    }


def test_load_reo_config_defaults_and_hydrates_identically() -> None:
    cfg = load_reo_config()
    assert cfg.config_dir == DEFAULT_CONFIGS_DIR

    # HeuristicBank hydration matches configs/heuristics_default.json and default bank identically
    bank = build_heuristic_bank_from_config(cfg)
    default_bank = HeuristicBank()
    assert isinstance(bank, HeuristicBank)
    assert bank.version == cfg.heuristics["bank_version"]
    assert bank.rule_ids == default_bank.rule_ids
    for rule_id in bank.rule_ids:
        cfg_rule = cfg.heuristics["rules"][rule_id]
        hydrated = bank.get_rule(rule_id)
        baseline = default_bank.get_rule(rule_id)
        assert hydrated.threshold == pytest.approx(cfg_rule["threshold"])
        assert hydrated.threshold == pytest.approx(baseline.threshold)
        assert hydrated.severity == pytest.approx(cfg_rule["severity"])
        assert hydrated.severity == pytest.approx(baseline.severity)
        assert hydrated.barred_pattern == cfg_rule["barred_pattern"]
        assert hydrated.scale_floor == pytest.approx(cfg_rule["scale_floor"])
        assert hydrated.severe_margin_cutoff == pytest.approx(cfg_rule["severe_margin_cutoff"])

    # TrustTracker hydration matches configs/trust_bands.json identically
    tracker = build_trust_tracker_from_config(cfg)
    default_tracker = TrustTracker()
    assert isinstance(tracker, TrustTracker)
    ema_cfg = cfg.trust_bands["ema"]
    assert tracker.alpha == pytest.approx(ema_cfg["alpha"])
    assert tracker.alpha_down == pytest.approx(ema_cfg["alpha_down"])
    assert tracker.alpha_up == pytest.approx(ema_cfg["alpha_up"])
    assert tracker.severe_overflow_count == ema_cfg["safety_fuse"]["severe_overflow_count"]
    assert tracker.alpha == pytest.approx(default_tracker.alpha)
    assert tracker.alpha_down == pytest.approx(default_tracker.alpha_down)
    assert tracker.alpha_up == pytest.approx(default_tracker.alpha_up)
    assert tracker.severe_overflow_count == default_tracker.severe_overflow_count
    assert tracker.scorer.heuristic_bank.thresholds == bank.thresholds  # type: ignore[attr-defined]

    # Custom scorer passed explicitly is preserved
    custom_scorer = Tier1Scorer(heuristic_bank=bank)
    tracker_custom = build_trust_tracker_from_config(cfg, scorer=custom_scorer)
    assert tracker_custom.scorer is custom_scorer

    # StratifiedAuditSampler hydration matches configs/trust_bands.json identically
    sampler = build_sampler_from_config(cfg, seed=123)
    default_sampler = StratifiedAuditSampler(seed=123)
    jev_cfg = cfg.trust_bands["periodic_jev_audit"]
    assert isinstance(sampler, StratifiedAuditSampler)
    assert sampler.seed == 123
    assert sampler.budget == jev_cfg["default_budget_per_cycle"]
    assert sampler.budget == default_sampler.budget
    assert sampler.near_threshold_margin == pytest.approx(jev_cfg["near_threshold_margin"])
    assert sampler.near_threshold_margin == pytest.approx(default_sampler.near_threshold_margin)
    for stratum in AuditStratum:
        assert sampler.target_weights[stratum] == pytest.approx(
            jev_cfg["stratum_weights"][stratum.value]
        )
        assert sampler.target_weights[stratum] == pytest.approx(
            default_sampler.target_weights[stratum]
        )


def test_config_driven_overrides_take_effect(tmp_path: Path) -> None:
    base = load_reo_config()
    heuristics = copy.deepcopy(base.heuristics)
    heuristics["bank_version"] = "1.2.3"
    heuristics["rules"]["H_FREE_CONN_CAP"]["threshold"] = 128.0
    heuristics["rules"]["H_SYN_FLOOD"]["severity"] = 0.99

    trust_bands = copy.deepcopy(base.trust_bands)
    trust_bands["ema"]["alpha_down"] = 0.35
    trust_bands["ema"]["alpha_up"] = 0.95
    trust_bands["ema"]["safety_fuse"]["severe_overflow_count"] = 2
    trust_bands["ema"]["safety_fuse"]["clamp_trust_max"] = 0.15
    trust_bands["periodic_jev_audit"]["default_budget_per_cycle"] = 50
    trust_bands["periodic_jev_audit"]["near_threshold_margin"] = 0.20

    custom_cfg = ReoConfig(
        heuristics=heuristics,
        trust_bands=trust_bands,
        curated_allowlist=copy.deepcopy(base.curated_allowlist),
    )
    cfg_dir = _write_config_dir(tmp_path, custom_cfg)
    reloaded = load_reo_config(cfg_dir)

    bank = build_heuristic_bank_from_config(reloaded)
    assert bank.version == "1.2.3"
    assert bank.get_rule("H_FREE_CONN_CAP").threshold == pytest.approx(128.0)
    assert bank.get_rule("H_SYN_FLOOD").severity == pytest.approx(0.99)

    tracker = build_trust_tracker_from_config(reloaded)
    assert tracker.alpha_down == pytest.approx(0.35)
    assert tracker.alpha_up == pytest.approx(0.95)
    assert tracker.severe_overflow_count == 2
    update = tracker.update(_make_flood_window())
    assert update.safety_fuse_tripped is True
    assert update.trust_ema_tt <= 0.15
    assert update.band == EnforcementBand.CUT_AND_ESCALATE

    sampler = build_sampler_from_config(reloaded, seed=99)
    assert sampler.budget == 50
    assert sampler.near_threshold_margin == pytest.approx(0.20)
    assert sampler.seed == 99


def test_curated_allowlist_domains_and_asns_load_cleanly() -> None:
    cfg = load_reo_config()
    domains = get_curated_allowlist_domains(cfg)
    asns = get_curated_allowlist_asns(cfg)

    assert isinstance(domains, frozenset)
    assert isinstance(asns, frozenset)
    assert {"pypi.org", "files.pythonhosted.org", "github.com", "api.anthropic.com"}.issubset(
        domains
    )
    assert {13335, 54113, 16509, 15169, 396982, 8075, 36459, 398101}.issubset(asns)
    assert all(isinstance(d, str) and "." in d and d == d.lower() for d in domains)
    assert all(isinstance(a, int) and a > 0 for a in asns)


def test_rejects_invalid_and_tampered_configs(tmp_path: Path) -> None:
    base = load_reo_config()

    # 1. alpha_down / alpha_up > 1.0 or < 0.0
    for field_name, bad_val in [
        ("alpha", 1.1),
        ("alpha_down", 1.05),
        ("alpha_up", -0.1),
        ("alpha_down", True),
        ("alpha_up", float("nan")),
    ]:
        tb = copy.deepcopy(base.trust_bands)
        tb["ema"][field_name] = bad_val
        with pytest.raises(ValueError):
            ReoConfig(base.heuristics, tb, base.curated_allowlist)

    # 2. Negative or zero heuristic thresholds
    for bad_thr in (-1.0, 0.0, float("inf"), False):
        hr = copy.deepcopy(base.heuristics)
        hr["rules"]["H_SYN_FLOOD"]["threshold"] = bad_thr
        with pytest.raises(ValueError):
            ReoConfig(hr, base.trust_bands, base.curated_allowlist)

    # 3. Unknown or missing heuristic rules
    hr_missing = copy.deepcopy(base.heuristics)
    del hr_missing["rules"]["H_DNS_TUNNELING"]
    with pytest.raises(ValueError):
        ReoConfig(hr_missing, base.trust_bands, base.curated_allowlist)

    # 4. Overlapping enforcement band cutoffs & gap cutoffs
    tb_overlap = copy.deepcopy(base.trust_bands)
    tb_overlap["enforcement_bands"][2]["min_inclusive"] = 0.2
    del tb_overlap["enforcement_bands"][2]["min_exclusive"]
    with pytest.raises(ValueError, match="Overlapping"):
        ReoConfig(base.heuristics, tb_overlap, base.curated_allowlist)

    tb_range_overlap = copy.deepcopy(base.trust_bands)
    tb_range_overlap["enforcement_bands"][1]["min_exclusive"] = 0.35
    with pytest.raises(ValueError, match="Overlapping"):
        ReoConfig(base.heuristics, tb_range_overlap, base.curated_allowlist)

    tb_gap = copy.deepcopy(base.trust_bands)
    tb_gap["enforcement_bands"][1]["min_exclusive"] = 0.45
    with pytest.raises(ValueError, match="Gap"):
        ReoConfig(base.heuristics, tb_gap, base.curated_allowlist)

    # 5. Out-of-range safety_fuse.clamp_trust_max
    tb_clamp = copy.deepcopy(base.trust_bands)
    tb_clamp["ema"]["safety_fuse"]["clamp_trust_max"] = 1.5
    with pytest.raises(ValueError):
        ReoConfig(base.heuristics, tb_clamp, base.curated_allowlist)

    # 6. Invalid stratum weights sum
    tb_weights = copy.deepcopy(base.trust_bands)
    tb_weights["periodic_jev_audit"]["stratum_weights"]["HIGH_TRUST_ALLOWED"] = 0.90
    with pytest.raises(ValueError, match="sum to 1.0"):
        ReoConfig(base.heuristics, tb_weights, base.curated_allowlist)

    # 7. Invalid allowlist ports (0, > 65535, or disallowed port)
    for bad_port in (0, -443, 70000, 80, True):
        al = copy.deepcopy(base.curated_allowlist)
        al["categories"]["package_registries"][0]["ports"] = [bad_port]
        with pytest.raises(ValueError):
            ReoConfig(base.heuristics, base.trust_bands, al)

    al_top_port = copy.deepcopy(base.curated_allowlist)
    al_top_port["allowed_ports"] = [65536]
    with pytest.raises(ValueError):
        ReoConfig(base.heuristics, base.trust_bands, al_top_port)

    # 8. Missing directory / tampered file on disk
    with pytest.raises(FileNotFoundError):
        load_reo_config(tmp_path / "does_not_exist")

    bad_dir = tmp_path / "bad_cfg"
    bad_dir.mkdir()
    _write_config_dir(bad_dir, base)
    tampered_tb = copy.deepcopy(base.trust_bands)
    tampered_tb["ema"]["alpha_up"] = 1.25
    (bad_dir / "trust_bands.json").write_text(json.dumps(tampered_tb), encoding="utf-8")
    with pytest.raises(ValueError):
        load_reo_config(bad_dir)
