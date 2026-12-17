"""Tests for Reo configuration files and Linux deployment artifacts."""

from __future__ import annotations

import configparser
import json
import re
from pathlib import Path

import pytest

from reo.auditor.sampler import STRATUM_TARGET_WEIGHTS, AuditStratum, StratifiedAuditSampler
from reo.engine.controller import _build_policy_entry
from reo.engine.heuristics import build_default_rules
from reo.engine.trust import TrustTracker, prior_from_tenant
from reo.schema import EnforcementBand, band_from_trust

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
DEPLOY_DIR = REPO_ROOT / "deploy"


def _load_json(path: Path) -> dict:
    assert path.is_file(), f"Missing config file: {path}"
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_curated_allowlist_structure_and_ports() -> None:
    cfg = _load_json(CONFIGS_DIR / "curated_allowlist.json")
    assert cfg["band"] == EnforcementBand.CURATED_ALLOWLIST.value
    assert cfg["trust_range"] == {"gt": 0.2, "lte": 0.4}
    assert cfg["allowed_ports"] == [443]
    assert cfg["dns_preceded_required"] is True

    categories = cfg["categories"]
    expected_categories = {
        "package_registries": {
            "pypi",
            "npm",
            "cargo",
            "rubygems",
            "debian_ubuntu_apt",
            "go_proxy",
        },
        "code_hosts": {"github", "gitlab"},
        "container_registries": {"docker_hub", "ghcr", "gcr"},
        "llm_cloud_apis": {
            "anthropic",
            "openai",
            "google_gemini_vertex",
            "aws_gcp_cloudflare",
        },
    }
    assert set(categories.keys()) == set(expected_categories.keys())

    all_asns: set[int] = set()
    for cat, expected_services in expected_categories.items():
        entries = categories[cat]
        assert isinstance(entries, list) and len(entries) > 0
        services = {e["service"] for e in entries}
        assert expected_services.issubset(services), f"{cat} missing services"

        for entry in entries:
            assert entry["ports"] == [443], f"{entry['service']} must restrict to port 443 only"
            assert entry["protocol"] == "tcp"
            assert isinstance(entry["domains"], list) and len(entry["domains"]) >= 1
            for domain in entry["domains"]:
                assert isinstance(domain, str) and "." in domain and " " not in domain
            assert isinstance(entry["asns"], list) and len(entry["asns"]) >= 1
            for asn in entry["asns"]:
                assert isinstance(asn, int) and asn > 0
                all_asns.add(asn)
            assert isinstance(entry["rationale"], str) and len(entry["rationale"]) >= 10

    # Core trusted cloud/CDN ASNs should be covered
    assert {13335, 54113, 16509, 15169, 396982, 8075, 36459, 398101}.issubset(all_asns)


def test_heuristics_default_matches_engine() -> None:
    cfg = _load_json(CONFIGS_DIR / "heuristics_default.json")
    default_rules = build_default_rules()
    code_by_id = {rule.rule_id: rule for rule in default_rules}
    cfg_rules = cfg["rules"]

    assert set(cfg_rules.keys()) == set(code_by_id.keys())
    assert list(cfg_rules.keys()) == [r.rule_id for r in default_rules]
    assert cfg_rules["H_DST_IP_LEAKY_BUCKET"]["threshold"] == pytest.approx(1.0)

    for rule_id, rule in code_by_id.items():
        item = cfg_rules[rule_id]
        assert item["threshold"] == pytest.approx(rule.threshold)
        assert item["severity"] == pytest.approx(rule.severity)
        assert item["barred_pattern"] == rule.barred_pattern
        assert item["scale_floor"] == pytest.approx(rule.scale_floor)
        assert item["severe_margin_cutoff"] == pytest.approx(rule.severe_margin_cutoff)
        assert item["description"] == rule.description
        assert isinstance(item["papers"], list) and len(item["papers"]) >= 1
        assert isinstance(item["case_studies"], list) and len(item["case_studies"]) >= 1
        assert isinstance(item["rationale"], str) and len(item["rationale"]) >= 20


def test_trust_bands_partition_priors_and_jev_budget() -> None:
    cfg = _load_json(CONFIGS_DIR / "trust_bands.json")

    # EMA defaults
    tracker = TrustTracker()
    assert cfg["ema"]["alpha"] == pytest.approx(tracker.alpha)
    assert cfg["ema"]["alpha_down"] == pytest.approx(tracker.alpha_down)
    assert cfg["ema"]["alpha_up"] == pytest.approx(tracker.alpha_up)
    assert cfg["ema"]["safety_fuse"]["severe_overflow_count"] == tracker.severe_overflow_count
    assert cfg["ema"]["safety_fuse"]["clamp_trust_max"] == pytest.approx(0.40)

    # Account priors match prior_from_tenant()
    priors = {t["name"]: t["t0"] for t in cfg["account_priors"]["tiers"]}
    assert priors["anonymous_or_new_free"] == pytest.approx(
        prior_from_tenant({"plan_tier": "free", "account_age_bucket": "lt_1h", "prior_clean_windows_bucket": "0"})
    )
    assert priors["anonymous_or_new_free"] == pytest.approx(0.50)
    assert priors["verified_free_or_new_paid"] == pytest.approx(
        prior_from_tenant({"plan_tier": "pro", "account_age_bucket": "1h_24h", "prior_clean_windows_bucket": "1_10"})
    )
    assert priors["verified_free_or_new_paid"] == pytest.approx(0.70)
    assert priors["established_paid"] == pytest.approx(
        prior_from_tenant({"plan_tier": "enterprise", "account_age_bucket": "gt_30d", "prior_clean_windows_bucket": "gt_100"})
    )
    assert priors["established_paid"] == pytest.approx(0.85)

    # 4-band partition check over [0.0, 1.0] without gaps or overlaps
    bands = cfg["enforcement_bands"]
    assert len(bands) == 4

    def _band_for_point(t: float) -> list[str]:
        matched = []
        for b in bands:
            lo_ok = (t >= b["min_inclusive"]) if "min_inclusive" in b else (t > b["min_exclusive"])
            hi_ok = t <= b["max_inclusive"]
            if lo_ok and hi_ok:
                matched.append(b["name"])
        return matched

    for probe in [0.0, 0.1, 0.2, 0.20001, 0.3, 0.4, 0.40001, 0.55, 0.7, 0.70001, 0.85, 1.0]:
        hits = _band_for_point(probe)
        assert len(hits) == 1, f"Trust value {probe} matched {hits}, expected exactly 1 band"
        assert hits[0] == band_from_trust(probe).value

    # Verify controller parameters align with trust_bands.json
    for b in bands:
        enum_band = EnforcementBand(b["name"])
        ctrl_entry = _build_policy_entry("vm_test_01", enum_band, (), 0)
        assert b["max_tcp_udp_conns"] == ctrl_entry.max_tcp_udp_conns
        assert b["throttle_bps_limit"] == ctrl_entry.throttle_bps_limit
        assert b["drop_raw_ip"] == ctrl_entry.drop_raw_ip
        assert b["drop_non_web_ports"] == ctrl_entry.drop_non_web_ports
        assert b["allowlist_only"] == ctrl_entry.allowlist_only
        assert b["block_all_egress"] == ctrl_entry.block_all_egress

    # Periodic Jev 40/30/20/10 sampling weights
    jev_cfg = cfg["periodic_jev_audit"]
    weights = jev_cfg["stratum_weights"]
    assert sum(weights.values()) == pytest.approx(1.0)
    for stratum in AuditStratum:
        assert weights[stratum.value] == pytest.approx(STRATUM_TARGET_WEIGHTS[stratum])
    default_sampler = StratifiedAuditSampler()
    assert jev_cfg["default_budget_per_cycle"] == default_sampler.budget
    assert jev_cfg["near_threshold_margin"] == pytest.approx(default_sampler.near_threshold_margin)


def _extract_block(text: str, header_regex: str) -> str:
    match = re.search(header_regex + r"\s*\{", text)
    assert match, f"Missing block matching {header_regex}"
    start = match.end()
    depth = 1
    idx = start
    while idx < len(text) and depth > 0:
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
        idx += 1
    assert depth == 0
    return text[start : idx - 1]


def test_nftables_template_balanced_braces_sets_and_hardening() -> None:
    nft_path = DEPLOY_DIR / "nftables_reo_template.nft"
    assert nft_path.is_file()
    raw = nft_path.read_text(encoding="utf-8")

    # Strip full-line/trailing comments before brace balance check
    stripped = "\n".join(line.split("#", 1)[0] for line in raw.splitlines())
    depth = 0
    for idx, ch in enumerate(stripped):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, f"Unmatched closing brace at char index {idx}"
    assert depth == 0, f"Unclosed braces remain: depth={depth}"

    assert "table inet reo" in stripped
    assert "vmap @reo_vm_band_vmap" in stripped

    for chain_name in ("full_egress", "throttle_web_only", "curated_allowlist", "cut_and_escalate"):
        assert re.search(rf"\bchain\s+{chain_name}\b", stripped), f"Missing chain {chain_name}"

    for set_name in (
        "reo_vm_band1",
        "reo_vm_band2",
        "reo_vm_band3",
        "reo_vm_band4",
        "reo_vm_band1_v6",
        "reo_vm_band2_v6",
        "reo_vm_band3_v6",
        "reo_vm_band4_v6",
        "reo_dns_proxy",
        "reo_curated_allowlist",
        "reo_dns_resolved",
        "reo_dst_blocklist",
    ):
        assert re.search(rf"\bset\s+{set_name}\b", stripped), f"Missing set declaration {set_name}"
        assert f"@{set_name}" in stripped, f"Set @{set_name} is never referenced in rules"

    # VULN-022: Composite per-VM DNS resolved set
    dns_resolved_block = _extract_block(stripped, r"\bset\s+reo_dns_resolved")
    assert "type ipv4_addr . ipv4_addr" in dns_resolved_block
    assert "ip saddr . ip daddr != @reo_dns_resolved" in stripped
    assert "ip saddr . ip daddr @reo_dns_resolved" in stripped

    # VULN-022: IPv6 dropped explicitly in all 3 restricted band chains
    for restricted in ("throttle_web_only", "curated_allowlist", "cut_and_escalate"):
        chain_body = _extract_block(stripped, rf"\bchain\s+{restricted}")
        assert "meta nfproto ipv6 counter drop" in chain_body

    # VULN-022: Port 53 restricted to @reo_dns_proxy + per-VM meters + non-TCP/UDP dropped
    band2_body = _extract_block(stripped, r"\bchain\s+throttle_web_only")
    assert "ip daddr @reo_dns_proxy" in band2_body
    assert "meta l4proto != { tcp, udp } counter drop" in band2_body
    assert "meter reo_band2_rate { ip saddr limit rate over 250 kbytes/second }" in band2_body

    band3_body = _extract_block(stripped, r"\bchain\s+curated_allowlist")
    assert "ip daddr @reo_dns_proxy" in band3_body
    assert "meta l4proto != { tcp, udp } counter drop" in band3_body
    assert "meter reo_band3_rate { ip saddr limit rate over 125 kbytes/second }" in band3_body


def test_systemd_unit_hardening_directives() -> None:
    svc_path = DEPLOY_DIR / "reo-daemon.service"
    assert svc_path.is_file()
    text = svc_path.read_text(encoding="utf-8")

    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # preserve case
    parser.read_string(text)

    assert "Unit" in parser
    assert "Service" in parser
    assert "Install" in parser

    svc = parser["Service"]
    caps = set(svc["CapabilityBoundingSet"].split())
    assert {"CAP_BPF", "CAP_NET_ADMIN"}.issubset(caps)
    assert svc["ProtectSystem"] == "strict"
    assert svc["NoNewPrivileges"] == "yes"
    assert svc["ProtectKernelTunables"] == "yes"
    assert svc["PrivateDevices"] == "yes"
    assert svc["ProtectClock"] == "yes"
    assert svc["ProtectHostname"] == "yes"
    assert svc["UMask"] == "0077"
    assert "MemoryMax" in svc
    assert "CPUQuota" in svc
    assert "ExecStart" in svc


def test_deploy_readme_contents() -> None:
    readme_path = DEPLOY_DIR / "README.md"
    assert readme_path.is_file()
    text = readme_path.read_text(encoding="utf-8")

    for required_token in (
        "5.8",
        "CO-RE",
        "BTF",
        "reo_xdp.bpf.o",
        "reo_tc_egress.bpf.o",
        "nftables_reo_template.nft",
        "reo-daemon.service",
        "Jev",
    ):
        assert required_token in text, f"deploy/README.md missing reference to {required_token!r}"
