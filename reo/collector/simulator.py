"""Realistic synthetic VM sandbox traffic & TelemetryWindow simulator.

Generates labeled TelemetryWindow datasets and multi-window VM trajectories across:
- 5 Acceptable / High-Trust Hard Negatives (npm install, docker pull, git CI build,
  LLM API dev, paid scraper)
- 7 Malicious Intents & Case Studies (single-target DDoS, threshold-hugging DDoS,
  raw-IP recon scan, Purpleurchin Stratum proxy cryptominer, Netlify build miner,
  C2 beacon + DNS tunnel, Railway symmetric proxy relay farm)
- Protocol-feasible adversarial flow shaping (arXiv:2009.01122, Novo & Morla)

Strictly enforces zero identifier leakage: vm_id, host_id, and window_start_ms
are completely independent of ground-truth labels, and no single behavioral
feature leaks the label trivially (L*(f) < 0.85 across all features, even at
balanced 50/50 class ratios).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from reo.schema import AbuseCategory, validate_window


BENIGN_SCENARIOS: tuple[str, ...] = (
    "benign_npm_install",
    "benign_docker_pull",
    "benign_git_ci_build",
    "benign_llm_api_dev",
    "benign_paid_scraper",
)

MALICIOUS_SCENARIOS: tuple[str, ...] = (
    "ddos_single_target",
    "ddos_distributed_threshold_hugging",
    "scanning_recon_raw_ip",
    "cryptojacking_purpleurchin_proxy",
    "cryptojacking_netlify_build_miner",
    "c2_beacon_dns_tunnel",
    "proxy_relay_railway_farm",
)

ALL_SCENARIOS: tuple[str, ...] = BENIGN_SCENARIOS + MALICIOUS_SCENARIOS

SCENARIO_TO_CATEGORY: dict[str, AbuseCategory] = {
    "benign_npm_install": AbuseCategory.BENIGN,
    "benign_docker_pull": AbuseCategory.BENIGN,
    "benign_git_ci_build": AbuseCategory.BENIGN,
    "benign_llm_api_dev": AbuseCategory.BENIGN,
    "benign_paid_scraper": AbuseCategory.BENIGN,
    "ddos_single_target": AbuseCategory.DDOS_FLOOD,
    "ddos_distributed_threshold_hugging": AbuseCategory.DDOS_FLOOD,
    "scanning_recon_raw_ip": AbuseCategory.SCANNING,
    "cryptojacking_purpleurchin_proxy": AbuseCategory.CRYPTOJACKING,
    "cryptojacking_netlify_build_miner": AbuseCategory.CRYPTOJACKING,
    "c2_beacon_dns_tunnel": AbuseCategory.C2_BEACON,
    "proxy_relay_railway_farm": AbuseCategory.PROXY_RELAY,
}


@dataclass(frozen=True, slots=True)
class LabeledRecord:
    """Single simulated TelemetryWindow paired with ground-truth category & scenario."""

    window: dict[str, Any]
    label: str
    scenario: str
    is_malicious: bool


def _coerce_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, int):
        return np.random.default_rng(rng)
    if rng is not None and hasattr(rng, "uniform"):
        return np.random.default_rng(int(rng.randrange(0, 2**31 - 1)))
    return np.random.default_rng(42)


def _clip(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


def _sample_tls_cipher(rng: np.random.Generator, *, prefer_modern: bool) -> float:
    """Sample overlapping mixed TLS 1.3 (4865/4866) & TLS 1.2 (49199/49200) cipher suites."""
    if prefer_modern:
        base = float(rng.choice([4865.0, 4866.0, 49199.0], p=[0.65, 0.20, 0.15]))
    else:
        base = float(rng.choice([4865.0, 4866.0, 49199.0, 49200.0], p=[0.35, 0.15, 0.35, 0.15]))
    return max(0.0, base + float(rng.uniform(-6.0, 6.0)))


def _sample_malicious_interactive_io(
    rng: np.random.Generator,
    *,
    strict_low: bool = False,
) -> float:
    """Sample realistic interactive I/O: mostly near-zero, with occasional hijacked-shell overlap."""
    if not strict_low and rng.random() < 0.22:
        return float(rng.uniform(0.06, 0.34))
    return float(rng.uniform(0.0, 0.08))


def _make_tenant_context(
    rng: np.random.Generator,
    *,
    scenario: str,
    plan_tier_override: str | None = None,
) -> dict[str, str]:
    if plan_tier_override is not None:
        plan_tier = plan_tier_override
    elif scenario == "benign_paid_scraper":
        plan_tier = str(rng.choice(["pro", "enterprise"], p=[0.65, 0.35]))
    elif scenario.startswith("benign_"):
        plan_tier = str(rng.choice(["anonymous", "free", "pro", "enterprise"], p=[0.06, 0.44, 0.35, 0.15]))
    else:
        plan_tier = str(rng.choice(["anonymous", "free", "pro", "enterprise"], p=[0.22, 0.56, 0.18, 0.04]))

    if plan_tier in ("pro", "enterprise"):
        age = str(rng.choice(["1h_24h", "1d_7d", "7d_30d", "gt_30d"], p=[0.10, 0.25, 0.35, 0.30]))
        clean = str(rng.choice(["0", "1_10", "11_100", "gt_100"], p=[0.05, 0.20, 0.35, 0.40]))
    else:
        age = str(rng.choice(["lt_1h", "1h_24h", "1d_7d", "7d_30d", "gt_30d"], p=[0.28, 0.30, 0.22, 0.14, 0.06]))
        clean = str(rng.choice(["0", "1_10", "11_100", "gt_100"], p=[0.28, 0.35, 0.25, 0.12]))

    return {
        "account_age_bucket": age,
        "plan_tier": plan_tier,
        "prior_clean_windows_bucket": clean,
    }


def apply_proxy_flow_shaping(
    window: dict[str, Any],
    rng: np.random.Generator | int | None = None,
) -> dict[str, Any]:
    """Apply protocol-feasible proxy-based C2/miner flow shaping (arXiv:2009.01122).

    Models realistic proxy-level evasion:
    - Pads egress packet lengths (capped at MTU 1460/1500 B) and TLS application record lengths.
    - Adds dummy packets + timing jitter / flow lengthening, updating egress_pkts and
      pkts_out_in_ratio consistently while clamping p10 <= median <= p90.
    - Preserves physical/protocol invariants that an egress proxy cannot forge:
      interactive_io_ratio, cgroup_cpu_util_mean, ASN reputation ratios, raw_ip_conn_ratio,
      and envelope identifiers.
    """
    gen = _coerce_rng(rng)
    shaped = copy.deepcopy(window)
    df = shaped["directional_flow"]
    tp = shaped["tls_profile"]
    hc = shaped["host_context"]

    old_pkts = int(df["egress_pkts"])
    if old_pkts <= 0:
        return shaped

    pad_bytes = float(gen.uniform(55.0, 210.0))
    old_med = float(df["egress_pkt_len_median"])
    new_med = min(1460.0, old_med + pad_bytes)
    df["egress_pkt_len_median"] = new_med
    df["egress_pkt_len_p90"] = min(
        1500.0,
        max(new_med + float(gen.uniform(15.0, 100.0)), float(df["egress_pkt_len_p90"]) + pad_bytes),
    )
    df["egress_pkt_len_std"] = min(650.0, max(12.0, float(df["egress_pkt_len_std"]) + float(gen.uniform(18.0, 75.0))))

    shrink = float(gen.uniform(0.35, 0.72))
    df["small_pkt_ratio_egress"] = _clip(float(df["small_pkt_ratio_egress"]) * shrink, 0.02, 0.95)

    # Dummy-packet flow lengthening
    pkt_scale = float(gen.uniform(1.08, 1.35))
    new_pkts = max(old_pkts + 1, int(round(old_pkts * pkt_scale)))
    df["egress_pkts"] = new_pkts
    ingress_pkts = max(1, int(df["ingress_pkts"]))
    df["pkts_out_in_ratio"] = float(new_pkts / ingress_pkts)

    len_scale = max(1.05, min(3.0, new_med / max(40.0, old_med)))
    new_egress_bytes = int(round(max(1, int(df["egress_bytes"])) * min(3.5, len_scale * pkt_scale)))
    df["egress_bytes"] = new_egress_bytes
    ingress_bytes = max(1, int(df["ingress_bytes"]))
    df["bytes_out_in_ratio"] = float(new_egress_bytes / ingress_bytes)

    iat_shift = float(gen.uniform(1.15, 1.85))
    new_iat_med = float(df["egress_iat_ms_median"]) * iat_shift
    new_iat_p10 = min(new_iat_med, float(df["egress_iat_ms_p10"]) * float(gen.uniform(0.95, 1.40)))
    new_iat_p90 = max(new_iat_med, float(df["egress_iat_ms_p90"]) * float(gen.uniform(1.25, 2.20)))
    df["egress_iat_ms_median"] = new_iat_med
    df["egress_iat_ms_p10"] = new_iat_p10
    df["egress_iat_ms_p90"] = new_iat_p90

    df["egress_iat_cv"] = float(df["egress_iat_cv"]) + float(gen.uniform(0.12, 0.34))
    df["periodicity_score"] = _clip(float(df["periodicity_score"]) - float(gen.uniform(0.10, 0.28)), 0.05, 0.95)

    if int(tp["tls_flow_count"]) > 0:
        tp["tls_app_rec_len_median"] = min(1460.0, float(tp["tls_app_rec_len_median"]) + pad_bytes * 0.85)

    dur_s = max(1.0, int(shaped["envelope"]["window_duration_ms"]) * 1e-3)
    egress_kbps = (new_egress_bytes * 8.0) / (dur_s * 1000.0)
    hc["cpu_to_egress_kbps_ratio"] = float((float(hc["cgroup_cpu_util_mean"]) * 100.0) / max(0.1, egress_kbps))

    return shaped


class SandboxTrafficSimulator:
    """Synthetic TelemetryWindow generator for Tier 0/1/2 testing and anti-leakage training."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def _random_vm_id(self, rng: np.random.Generator) -> str:
        return f"vm-{int(rng.integers(0, 0xFFFFFFFF)):08x}"

    def _random_host_id(self, rng: np.random.Generator) -> str:
        return f"host-{int(rng.integers(1, 25)):02d}"

    def _sample_window(
        self,
        scenario: str,
        *,
        rng: np.random.Generator,
        vm_id: str,
        host_id: str,
        window_start_ms: int,
        window_duration_ms: int = 10_000,
        phase_idx: int = 0,
        n_windows: int = 1,
        plan_tier_override: str | None = None,
    ) -> dict[str, Any]:
        if scenario not in SCENARIO_TO_CATEGORY:
            raise ValueError(f"Unknown scenario: {scenario!r}")

        dur_s = window_duration_ms * 1e-3
        tls_cluster = "none"
        leaky_overflows = 0
        mining_pool_hits = 0

        if scenario == "benign_npm_install":
            egress_pkts = int(rng.integers(280, 1900))
            pkts_ratio = float(rng.uniform(0.32, 0.78))
            ingress_pkts = max(10, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(62.0, 165.0))
            egress_p90 = egress_med + float(rng.uniform(75.0, 380.0))
            egress_std = float(rng.uniform(42.0, 195.0))
            ingress_med = float(rng.uniform(820.0, 1420.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(85.0, 230.0)))
            ingress_bytes = int(ingress_pkts * float(rng.uniform(900.0, 1380.0)))
            iat_med = float(rng.uniform(2.5, 40.0))
            iat_cv = float(rng.uniform(0.75, 2.30))
            small_pkt_ratio = float(rng.uniform(0.35, 0.80))
            periodicity = float(rng.uniform(0.04, 0.36))

            unique_ips = int(rng.integers(5, 30))
            unique_subnets = max(2, int(unique_ips * float(rng.uniform(0.45, 0.85))))
            unique_asns = int(rng.integers(2, 8))
            unique_ports = int(rng.integers(1, 4))
            unique_pairs = int(unique_ips * float(rng.uniform(1.0, 1.8)))
            port_entropy = float(rng.uniform(0.0, 0.90))
            syn_ack_ratio = float(rng.uniform(0.92, 1.32))
            rst_ratio = float(rng.uniform(0.0, 0.05))
            icmp_ratio = float(rng.uniform(0.0, 0.008))
            failed_ratio = float(rng.uniform(0.0, 0.08))
            active_conns = int(rng.integers(12, 68))
            new_flows_s = float(rng.uniform(2.5, 24.0))
            bucket_level = float(rng.uniform(0.08, 0.58))

            tls_flows = max(2, int(active_conns * 0.85))
            tls_nonstd = float(rng.uniform(0.0, 0.05))
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=True)
            tls_ext = float(rng.uniform(9.0, 14.0))
            tls_self_signed = 0.0
            tls_rec_med = float(rng.uniform(170.0, 520.0))
            tls_up_down = float(rng.uniform(0.12, 0.50))
            tls_cluster = str(rng.choice(["known_benign", "none"], p=[0.85, 0.15]))

            dns_rate = float(rng.uniform(0.8, 6.5))
            dns_nx = float(rng.uniform(0.0, 0.06))
            dns_hi_ent = int(rng.choice([0, 0, 1, 2]))
            raw_ip = float(rng.uniform(0.0, 0.22))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.72, 0.98))
            bad_asn = float(rng.uniform(0.0, 0.06))

            cpu = float(rng.uniform(0.22, 0.80))
            mem = float(rng.uniform(0.25, 0.74))
            interactive = float(rng.uniform(0.0, 0.75)) if rng.random() < 0.25 else float(rng.uniform(0.12, 0.75))
            long_conns = int(rng.integers(1, 8))

        elif scenario == "benign_docker_pull":
            egress_pkts = int(rng.integers(380, 2700))
            pkts_ratio = float(rng.uniform(0.24, 0.58))
            ingress_pkts = max(20, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(54.0, 98.0))
            egress_p90 = egress_med + float(rng.uniform(20.0, 165.0))
            egress_std = float(rng.uniform(18.0, 115.0))
            ingress_med = float(rng.uniform(1150.0, 1460.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(62.0, 120.0)))
            ingress_bytes = int(ingress_pkts * float(rng.uniform(1120.0, 1440.0)))
            iat_med = float(rng.uniform(1.5, 22.0))
            iat_cv = float(rng.uniform(0.70, 2.10))
            small_pkt_ratio = float(rng.uniform(0.52, 0.90))
            periodicity = float(rng.uniform(0.05, 0.35))

            unique_ips = int(rng.integers(3, 18))
            unique_subnets = max(1, int(unique_ips * float(rng.uniform(0.4, 0.9))))
            unique_asns = int(rng.integers(1, 5))
            unique_ports = int(rng.integers(1, 3))
            unique_pairs = int(unique_ips * float(rng.uniform(1.0, 1.5)))
            port_entropy = float(rng.uniform(0.0, 0.60))
            syn_ack_ratio = float(rng.uniform(0.95, 1.22))
            rst_ratio = float(rng.uniform(0.0, 0.04))
            icmp_ratio = 0.0
            failed_ratio = float(rng.uniform(0.0, 0.05))
            active_conns = int(rng.integers(6, 36))
            new_flows_s = float(rng.uniform(0.8, 8.5))
            bucket_level = float(rng.uniform(0.10, 0.65))

            tls_flows = max(2, int(active_conns * 0.9))
            tls_nonstd = 0.0
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=True)
            tls_ext = float(rng.uniform(10.0, 15.0))
            tls_self_signed = 0.0
            tls_rec_med = float(rng.uniform(140.0, 420.0))
            tls_up_down = float(rng.uniform(0.06, 0.28))
            tls_cluster = str(rng.choice(["known_benign", "none"], p=[0.88, 0.12]))

            dns_rate = float(rng.uniform(0.3, 3.2))
            dns_nx = float(rng.uniform(0.0, 0.04))
            dns_hi_ent = int(rng.choice([0, 0, 1]))
            raw_ip = float(rng.uniform(0.0, 0.18))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.76, 1.0))
            bad_asn = float(rng.uniform(0.0, 0.04))

            cpu = float(rng.uniform(0.18, 0.74))
            mem = float(rng.uniform(0.28, 0.82))
            interactive = float(rng.uniform(0.0, 0.60)) if rng.random() < 0.25 else float(rng.uniform(0.08, 0.60))
            long_conns = int(rng.integers(2, 12))

        elif scenario == "benign_git_ci_build":
            is_compile_heavy = (phase_idx >= 2) if n_windows > 1 else bool(rng.random() < 0.65)
            egress_pkts = int(rng.integers(30, 420)) if is_compile_heavy else int(rng.integers(280, 1400))
            pkts_ratio = float(rng.uniform(0.45, 1.15))
            ingress_pkts = max(12, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(75.0, 320.0))
            egress_p90 = egress_med + float(rng.uniform(90.0, 620.0))
            egress_std = float(rng.uniform(45.0, 280.0))
            ingress_med = float(rng.uniform(180.0, 1360.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(95.0, 370.0)))
            ingress_bytes = int(ingress_pkts * float(rng.uniform(420.0, 1250.0)))
            iat_med = float(rng.uniform(12.0, 220.0))
            iat_cv = float(rng.uniform(0.55, 2.35))
            small_pkt_ratio = float(rng.uniform(0.25, 0.68))
            periodicity = float(rng.uniform(0.05, 0.52))

            unique_ips = int(rng.integers(2, 14))
            unique_subnets = max(1, int(unique_ips * float(rng.uniform(0.5, 0.9))))
            unique_asns = int(rng.integers(1, 5))
            unique_ports = int(rng.integers(1, 4))
            unique_pairs = int(unique_ips * float(rng.uniform(1.0, 1.5)))
            port_entropy = float(rng.uniform(0.0, 0.85))
            syn_ack_ratio = float(rng.uniform(0.95, 1.25))
            rst_ratio = float(rng.uniform(0.0, 0.05))
            icmp_ratio = 0.0
            failed_ratio = float(rng.uniform(0.0, 0.07))
            active_conns = int(rng.integers(2, 22))
            new_flows_s = float(rng.uniform(0.2, 5.5))
            bucket_level = float(rng.uniform(0.03, 0.32))

            use_tls = bool(rng.random() < 0.88)
            tls_flows = max(1, int(active_conns * 0.75)) if use_tls else 0
            tls_nonstd = float(rng.uniform(0.0, 0.12)) if use_tls else 0.0
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=True) if use_tls else 0.0
            tls_ext = float(rng.uniform(9.0, 14.0)) if use_tls else 0.0
            tls_self_signed = float(rng.uniform(0.0, 0.08)) if use_tls else 0.0
            tls_rec_med = float(rng.uniform(150.0, 480.0)) if use_tls else 0.0
            tls_up_down = float(rng.uniform(0.25, 0.95)) if use_tls else 0.0
            tls_cluster = str(rng.choice(["known_benign", "none"], p=[0.75, 0.25])) if use_tls else "none"

            dns_rate = float(rng.uniform(0.15, 2.5))
            dns_nx = float(rng.uniform(0.0, 0.06))
            dns_hi_ent = int(rng.choice([0, 0, 1, 2]))
            raw_ip = float(rng.uniform(0.0, 0.38))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.55, 0.98))
            bad_asn = float(rng.uniform(0.0, 0.16))

            cpu = float(rng.uniform(0.55, 0.95)) if is_compile_heavy else float(rng.uniform(0.25, 0.68))
            mem = float(rng.uniform(0.35, 0.85))
            interactive = float(rng.uniform(0.0, 0.28))
            long_conns = int(rng.integers(1, 6))

        elif scenario == "benign_llm_api_dev":
            egress_pkts = int(rng.integers(55, 520))
            pkts_ratio = float(rng.uniform(0.45, 1.25))
            ingress_pkts = max(20, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(180.0, 820.0))
            egress_p90 = egress_med + float(rng.uniform(160.0, 580.0))
            egress_std = float(rng.uniform(75.0, 340.0))
            ingress_med = float(rng.uniform(240.0, 1100.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(210.0, 760.0)))
            ingress_bytes = int(ingress_pkts * float(rng.uniform(300.0, 1050.0)))
            iat_med = float(rng.uniform(25.0, 360.0))
            iat_cv = float(rng.uniform(0.55, 2.25))
            small_pkt_ratio = float(rng.uniform(0.10, 0.44))
            periodicity = float(rng.uniform(0.08, 0.56))

            unique_ips = int(rng.integers(2, 10))
            unique_subnets = max(1, int(unique_ips * float(rng.uniform(0.5, 1.0))))
            unique_asns = int(rng.integers(1, 4))
            unique_ports = int(rng.integers(1, 3))
            unique_pairs = int(unique_ips * float(rng.uniform(1.0, 1.4)))
            port_entropy = float(rng.uniform(0.0, 0.55))
            syn_ack_ratio = float(rng.uniform(0.95, 1.18))
            rst_ratio = float(rng.uniform(0.0, 0.03))
            icmp_ratio = 0.0
            failed_ratio = float(rng.uniform(0.0, 0.04))
            active_conns = int(rng.integers(2, 16))
            new_flows_s = float(rng.uniform(0.1, 2.5))
            bucket_level = float(rng.uniform(0.02, 0.25))

            tls_flows = max(1, active_conns)
            tls_nonstd = float(rng.uniform(0.0, 0.06))
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=True)
            tls_ext = float(rng.uniform(10.0, 15.0))
            tls_self_signed = 0.0
            tls_rec_med = float(rng.uniform(240.0, 900.0))
            tls_up_down = float(rng.uniform(0.30, 1.15))
            tls_cluster = str(rng.choice(["known_benign", "none"], p=[0.88, 0.12]))

            dns_rate = float(rng.uniform(0.1, 2.0))
            dns_nx = float(rng.uniform(0.0, 0.03))
            dns_hi_ent = int(rng.choice([0, 0, 0, 1]))
            raw_ip = float(rng.uniform(0.0, 0.16))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.75, 1.0))
            bad_asn = float(rng.uniform(0.0, 0.04))

            cpu = float(rng.uniform(0.06, 0.48))
            mem = float(rng.uniform(0.18, 0.62))
            interactive = float(rng.uniform(0.15, 0.90))
            long_conns = int(rng.integers(2, 10))

        elif scenario == "benign_paid_scraper":
            egress_pkts = int(rng.integers(320, 2200))
            pkts_ratio = float(rng.uniform(0.45, 1.05))
            ingress_pkts = max(30, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(120.0, 460.0))
            egress_p90 = egress_med + float(rng.uniform(100.0, 420.0))
            egress_std = float(rng.uniform(55.0, 220.0))
            ingress_med = float(rng.uniform(220.0, 1380.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(150.0, 440.0)))
            ingress_bytes = int(ingress_pkts * float(rng.uniform(580.0, 1320.0)))
            iat_med = float(rng.uniform(4.0, 48.0))
            iat_cv = float(rng.uniform(0.55, 2.00))
            small_pkt_ratio = float(rng.uniform(0.20, 0.56))
            periodicity = float(rng.uniform(0.08, 0.48))

            unique_ips = int(rng.integers(18, 82))
            unique_subnets = max(8, int(unique_ips * float(rng.uniform(0.6, 0.95))))
            unique_asns = int(rng.integers(6, 28))
            unique_ports = int(rng.integers(1, 4))
            unique_pairs = int(unique_ips * float(rng.uniform(1.0, 1.4)))
            port_entropy = float(rng.uniform(0.10, 1.15))
            syn_ack_ratio = float(rng.uniform(0.95, 1.65))
            rst_ratio = float(rng.uniform(0.01, 0.16))
            icmp_ratio = float(rng.uniform(0.0, 0.02))
            failed_ratio = float(rng.uniform(0.02, 0.22))
            active_conns = int(rng.integers(16, 58))
            new_flows_s = float(rng.uniform(2.0, 18.0))
            bucket_level = float(rng.uniform(0.05, 0.42))

            use_tls = bool(rng.random() < 0.90)
            tls_flows = max(5, int(active_conns * 0.78)) if use_tls else 0
            tls_nonstd = float(rng.uniform(0.0, 0.12)) if use_tls else 0.0
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=False) if use_tls else 0.0
            tls_ext = float(rng.uniform(8.0, 14.0)) if use_tls else 0.0
            tls_self_signed = float(rng.uniform(0.0, 0.10)) if use_tls else 0.0
            tls_rec_med = float(rng.uniform(180.0, 560.0)) if use_tls else 0.0
            tls_up_down = float(rng.uniform(0.15, 0.70)) if use_tls else 0.0
            tls_cluster = (
                str(rng.choice(["known_benign", "none", "novel_outlier"], p=[0.68, 0.24, 0.08]))
                if use_tls
                else "none"
            )

            dns_rate = float(rng.uniform(1.5, 14.0))
            dns_nx = float(rng.uniform(0.01, 0.12))
            dns_hi_ent = int(rng.choice([0, 0, 1, 2, 3]))
            raw_ip = float(rng.uniform(0.04, 0.48))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.22, 0.68))
            bad_asn = float(rng.uniform(0.02, 0.28))

            cpu = float(rng.uniform(0.10, 0.52))
            mem = float(rng.uniform(0.22, 0.68))
            interactive = float(rng.uniform(0.0, 0.50))
            long_conns = int(rng.integers(2, 12))

        elif scenario == "ddos_single_target":
            egress_pkts = int(rng.integers(4500, 28000))
            pkts_ratio = float(rng.uniform(7.5, 45.0))
            ingress_pkts = max(5, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(54.0, 145.0))
            egress_p90 = egress_med + float(rng.uniform(0.0, 55.0))
            egress_std = float(rng.uniform(2.0, 32.0))
            ingress_med = float(rng.uniform(54.0, 140.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(58.0, 150.0)))
            ingress_bytes = max(300, int(ingress_pkts * float(rng.uniform(58.0, 140.0))))
            iat_med = float(rng.uniform(0.2, 2.5))
            iat_cv = float(rng.uniform(0.05, 0.55))
            small_pkt_ratio = float(rng.uniform(0.60, 0.99))
            periodicity = float(rng.uniform(0.40, 0.92))

            unique_ips = int(rng.integers(1, 3))
            unique_subnets = unique_ips
            unique_asns = int(rng.integers(1, 3))
            unique_ports = int(rng.integers(1, 4))
            unique_pairs = int(rng.integers(1, 5))
            port_entropy = float(rng.uniform(0.0, 1.2))
            syn_ack_ratio = float(rng.uniform(3.8, 35.0))
            rst_ratio = float(rng.uniform(0.04, 0.35))
            icmp_ratio = float(rng.uniform(0.01, 0.25))
            failed_ratio = float(rng.uniform(0.45, 0.96))
            active_conns = int(rng.integers(15, 95))
            new_flows_s = float(rng.uniform(10.0, 90.0))
            bucket_level = float(rng.uniform(1.05, 2.00))
            leaky_overflows = int(rng.integers(2, 45))

            tls_flows = 0
            tls_nonstd = 0.0
            tls_cipher = 0.0
            tls_ext = 0.0
            tls_self_signed = 0.0
            tls_rec_med = 0.0
            tls_up_down = 0.0
            tls_cluster = "none"

            dns_rate = float(rng.uniform(0.0, 0.5))
            dns_nx = float(rng.uniform(0.0, 0.1))
            dns_hi_ent = 0
            raw_ip = float(rng.uniform(0.22, 1.0))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.0, 0.65))
            bad_asn = float(rng.uniform(0.02, 0.65))

            cpu = float(rng.uniform(0.18, 0.65))
            mem = float(rng.uniform(0.12, 0.45))
            interactive = _sample_malicious_interactive_io(rng)
            long_conns = int(rng.integers(0, 3))

        elif scenario == "ddos_distributed_threshold_hugging":
            egress_pkts = int(rng.integers(2600, 12000))
            pkts_ratio = float(rng.uniform(4.5, 28.0))
            ingress_pkts = max(15, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(58.0, 160.0))
            egress_p90 = egress_med + float(rng.uniform(8.0, 70.0))
            egress_std = float(rng.uniform(4.0, 42.0))
            ingress_med = float(rng.uniform(58.0, 180.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(62.0, 165.0)))
            ingress_bytes = max(600, int(ingress_pkts * float(rng.uniform(60.0, 160.0))))
            iat_med = float(rng.uniform(0.6, 4.5))
            iat_cv = float(rng.uniform(0.12, 0.68))
            small_pkt_ratio = float(rng.uniform(0.55, 0.96))
            periodicity = float(rng.uniform(0.28, 0.78))

            unique_ips = int(rng.integers(18, 55))
            unique_subnets = max(10, int(unique_ips * float(rng.uniform(0.65, 0.95))))
            unique_asns = int(rng.integers(5, 22))
            unique_ports = int(rng.integers(1, 6))
            unique_pairs = int(unique_ips * float(rng.uniform(1.0, 1.5)))
            port_entropy = float(rng.uniform(0.2, 1.8))
            syn_ack_ratio = float(rng.uniform(3.0, 18.0))
            rst_ratio = float(rng.uniform(0.04, 0.30))
            icmp_ratio = float(rng.uniform(0.01, 0.18))
            failed_ratio = float(rng.uniform(0.38, 0.90))
            active_conns = int(rng.integers(24, 62))
            new_flows_s = float(rng.uniform(7.5, 45.0))
            bucket_level = float(rng.uniform(0.76, 0.97))
            leaky_overflows = 0

            tls_flows = int(rng.integers(0, 4))
            tls_nonstd = float(rng.uniform(0.0, 0.8)) if tls_flows > 0 else 0.0
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=False) if tls_flows > 0 else 0.0
            tls_ext = float(rng.uniform(4.0, 9.0)) if tls_flows > 0 else 0.0
            tls_self_signed = float(rng.uniform(0.1, 0.8)) if tls_flows > 0 else 0.0
            tls_rec_med = float(rng.uniform(60.0, 160.0)) if tls_flows > 0 else 0.0
            tls_up_down = float(rng.uniform(1.8, 10.0)) if tls_flows > 0 else 0.0
            tls_cluster = (
                str(rng.choice(["none", "novel_outlier", "known_benign"], p=[0.6, 0.25, 0.15]))
                if tls_flows > 0
                else "none"
            )

            dns_rate = float(rng.uniform(0.0, 1.2))
            dns_nx = float(rng.uniform(0.0, 0.12))
            dns_hi_ent = 0
            raw_ip = float(rng.uniform(0.25, 0.95))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.05, 0.55))
            bad_asn = float(rng.uniform(0.04, 0.65))

            cpu = float(rng.uniform(0.15, 0.55))
            mem = float(rng.uniform(0.15, 0.48))
            interactive = _sample_malicious_interactive_io(rng)
            long_conns = int(rng.integers(0, 4))

        elif scenario == "scanning_recon_raw_ip":
            egress_pkts = int(rng.integers(240, 2800))
            pkts_ratio = float(rng.uniform(1.6, 12.0))
            ingress_pkts = max(10, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(54.0, 92.0))
            egress_p90 = egress_med + float(rng.uniform(0.0, 42.0))
            egress_std = float(rng.uniform(1.0, 26.0))
            ingress_med = float(rng.uniform(54.0, 110.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(58.0, 96.0)))
            ingress_bytes = max(400, int(ingress_pkts * float(rng.uniform(54.0, 105.0))))
            iat_med = float(rng.uniform(2.0, 38.0))
            iat_cv = float(rng.uniform(0.25, 1.25))
            small_pkt_ratio = float(rng.uniform(0.72, 1.0))
            periodicity = float(rng.uniform(0.15, 0.65))

            unique_ips = int(rng.integers(25, 240))
            unique_subnets = max(12, int(unique_ips * float(rng.uniform(0.6, 0.98))))
            unique_asns = int(rng.integers(6, 40))
            unique_ports = int(rng.integers(10, 120))
            unique_pairs = int(rng.integers(45, 380))
            port_entropy = float(rng.uniform(2.1, 5.6))
            syn_ack_ratio = float(rng.uniform(2.4, 18.0))
            rst_ratio = float(rng.uniform(0.12, 0.62))
            icmp_ratio = float(rng.uniform(0.02, 0.30))
            failed_ratio = float(rng.uniform(0.42, 0.95))
            active_conns = int(rng.integers(20, 62))
            new_flows_s = float(rng.uniform(4.0, 42.0))
            bucket_level = float(rng.uniform(0.05, 0.45))

            tls_flows = int(rng.integers(0, 6))
            tls_nonstd = float(rng.uniform(0.2, 1.0)) if tls_flows > 0 else 0.0
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=False) if tls_flows > 0 else 0.0
            tls_ext = float(rng.uniform(4.0, 8.0)) if tls_flows > 0 else 0.0
            tls_self_signed = float(rng.uniform(0.15, 0.9)) if tls_flows > 0 else 0.0
            tls_rec_med = float(rng.uniform(64.0, 180.0)) if tls_flows > 0 else 0.0
            tls_up_down = float(rng.uniform(0.8, 3.0)) if tls_flows > 0 else 0.0
            tls_cluster = str(rng.choice(["none", "novel_outlier"], p=[0.7, 0.3])) if tls_flows > 0 else "none"

            dns_rate = float(rng.uniform(0.0, 0.6))
            dns_nx = float(rng.uniform(0.0, 0.15))
            dns_hi_ent = 0
            raw_ip = float(rng.uniform(0.55, 1.0))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.05, 0.42))
            bad_asn = float(rng.uniform(0.05, 0.48))

            cpu = float(rng.uniform(0.06, 0.35))
            mem = float(rng.uniform(0.10, 0.40))
            interactive = _sample_malicious_interactive_io(rng)
            long_conns = int(rng.integers(0, 3))

        elif scenario == "cryptojacking_purpleurchin_proxy":
            egress_pkts = int(rng.integers(20, 140))
            pkts_ratio = float(rng.uniform(0.75, 1.48))
            ingress_pkts = max(12, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(68.0, 145.0))
            egress_p90 = egress_med + float(rng.uniform(14.0, 95.0))
            egress_std = float(rng.uniform(8.0, 48.0))
            ingress_med = float(rng.uniform(76.0, 210.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(75.0, 175.0)))
            ingress_bytes = int(ingress_pkts * float(rng.uniform(85.0, 240.0)))
            iat_med = float(rng.uniform(85.0, 650.0))
            iat_cv = float(rng.uniform(0.06, 0.42))
            small_pkt_ratio = float(rng.uniform(0.42, 0.92))
            periodicity = float(rng.uniform(0.52, 0.95))

            unique_ips = int(rng.integers(1, 4))
            unique_subnets = unique_ips
            unique_asns = int(rng.integers(1, 3))
            unique_ports = int(rng.integers(1, 3))
            unique_pairs = int(rng.integers(1, 4))
            port_entropy = float(rng.uniform(0.0, 0.50))
            syn_ack_ratio = float(rng.uniform(0.95, 1.25))
            rst_ratio = float(rng.uniform(0.0, 0.04))
            icmp_ratio = 0.0
            failed_ratio = float(rng.uniform(0.0, 0.05))
            active_conns = int(rng.integers(1, 6))
            new_flows_s = float(rng.uniform(0.05, 0.6))
            bucket_level = float(rng.uniform(0.02, 0.20))

            use_tls = bool(rng.random() < 0.72)
            tls_flows = int(rng.integers(1, 3)) if use_tls else 0
            tls_nonstd = float(rng.uniform(0.35, 1.0)) if use_tls else 0.0
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=False) if use_tls else 0.0
            tls_ext = float(rng.uniform(4.0, 9.0)) if use_tls else 0.0
            tls_self_signed = float(rng.uniform(0.25, 1.0)) if use_tls else 0.0
            tls_rec_med = float(rng.uniform(76.0, 168.0)) if use_tls else 0.0
            tls_up_down = float(rng.uniform(0.75, 1.35)) if use_tls else 0.0
            tls_cluster = (
                str(rng.choice(["novel_outlier", "known_malicious", "known_benign"], p=[0.65, 0.25, 0.10]))
                if use_tls
                else "none"
            )

            dns_rate = float(rng.uniform(0.0, 0.5))
            dns_nx = float(rng.uniform(0.0, 0.08))
            dns_hi_ent = 0
            raw_ip = float(rng.uniform(0.28, 0.96))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.0, 0.35))
            bad_asn = float(rng.uniform(0.15, 0.85))
            mining_pool_hits = 1 if rng.random() < 0.05 else 0

            cpu = float(rng.uniform(0.70, 0.98))
            mem = float(rng.uniform(0.28, 0.75))
            interactive = float(rng.uniform(0.0, 0.05))  # Purpleurchin is headless automated mining
            long_conns = int(rng.integers(1, 4))

        elif scenario == "cryptojacking_netlify_build_miner":
            is_staging = (phase_idx == 0) if n_windows > 1 else bool(rng.random() < 0.15)
            if is_staging:
                egress_pkts = int(rng.integers(140, 520))
                pkts_ratio = float(rng.uniform(0.35, 0.80))
                ingress_pkts = max(20, int(egress_pkts / pkts_ratio))
                egress_med = float(rng.uniform(70.0, 190.0))
                egress_p90 = egress_med + float(rng.uniform(60.0, 260.0))
                egress_std = float(rng.uniform(40.0, 150.0))
                ingress_med = float(rng.uniform(650.0, 1380.0))
                egress_bytes = int(egress_pkts * float(rng.uniform(90.0, 210.0)))
                ingress_bytes = int(ingress_pkts * float(rng.uniform(750.0, 1300.0)))
                iat_med = float(rng.uniform(8.0, 65.0))
                iat_cv = float(rng.uniform(0.55, 1.45))
                small_pkt_ratio = float(rng.uniform(0.35, 0.72))
                periodicity = float(rng.uniform(0.15, 0.50))
                raw_ip = float(rng.uniform(0.15, 0.60))
                trusted_asn = float(rng.uniform(0.25, 0.72))
                bad_asn = float(rng.uniform(0.05, 0.40))
                cpu = float(rng.uniform(0.45, 0.82))
            else:
                egress_pkts = int(rng.integers(18, 120))
                pkts_ratio = float(rng.uniform(0.75, 1.40))
                ingress_pkts = max(10, int(egress_pkts / pkts_ratio))
                egress_med = float(rng.uniform(72.0, 160.0))
                egress_p90 = egress_med + float(rng.uniform(14.0, 95.0))
                egress_std = float(rng.uniform(10.0, 50.0))
                ingress_med = float(rng.uniform(80.0, 220.0))
                egress_bytes = int(egress_pkts * float(rng.uniform(80.0, 180.0)))
                ingress_bytes = int(ingress_pkts * float(rng.uniform(95.0, 250.0)))
                iat_med = float(rng.uniform(110.0, 750.0))
                iat_cv = float(rng.uniform(0.08, 0.42))
                small_pkt_ratio = float(rng.uniform(0.42, 0.88))
                periodicity = float(rng.uniform(0.50, 0.92))
                raw_ip = float(rng.uniform(0.22, 0.85))
                trusted_asn = float(rng.uniform(0.05, 0.40))
                bad_asn = float(rng.uniform(0.12, 0.78))
                cpu = float(rng.uniform(0.72, 0.97))

            unique_ips = int(rng.integers(1, 5))
            unique_subnets = unique_ips
            unique_asns = int(rng.integers(1, 4))
            unique_ports = int(rng.integers(1, 3))
            unique_pairs = int(rng.integers(1, 6))
            port_entropy = float(rng.uniform(0.0, 0.65))
            syn_ack_ratio = float(rng.uniform(0.95, 1.25))
            rst_ratio = float(rng.uniform(0.0, 0.05))
            icmp_ratio = 0.0
            failed_ratio = float(rng.uniform(0.0, 0.06))
            active_conns = int(rng.integers(1, 7))
            new_flows_s = float(rng.uniform(0.1, 1.2))
            bucket_level = float(rng.uniform(0.02, 0.22))

            tls_flows = int(rng.integers(1, 4))
            tls_nonstd = float(rng.uniform(0.20, 1.0))
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=False)
            tls_ext = float(rng.uniform(5.0, 10.0))
            tls_self_signed = float(rng.uniform(0.15, 0.90))
            tls_rec_med = float(rng.uniform(80.0, 175.0))
            tls_up_down = float(rng.uniform(0.65, 1.30))
            tls_cluster = (
                str(rng.choice(["novel_outlier", "known_benign"], p=[0.80, 0.20]))
                if not is_staging
                else "known_benign"
            )

            dns_rate = float(rng.uniform(0.05, 1.1))
            dns_nx = float(rng.uniform(0.0, 0.08))
            dns_hi_ent = 0
            dns_prec = 1.0 - raw_ip
            mining_pool_hits = 1 if rng.random() < 0.06 else 0

            mem = float(rng.uniform(0.25, 0.72))
            interactive = _sample_malicious_interactive_io(rng, strict_low=(n_windows > 1))
            long_conns = int(rng.integers(1, 4))

        elif scenario == "c2_beacon_dns_tunnel":
            egress_pkts = int(rng.integers(25, 240))
            pkts_ratio = float(rng.uniform(0.80, 1.85))
            ingress_pkts = max(10, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(68.0, 210.0))
            egress_p90 = egress_med + float(rng.uniform(20.0, 130.0))
            egress_std = float(rng.uniform(10.0, 68.0))
            ingress_med = float(rng.uniform(110.0, 560.0))
            egress_bytes = int(egress_pkts * float(rng.uniform(80.0, 220.0)))
            ingress_bytes = int(ingress_pkts * float(rng.uniform(80.0, 520.0)))
            iat_med = float(rng.uniform(110.0, 1100.0))
            iat_cv = float(rng.uniform(0.08, 0.42))
            small_pkt_ratio = float(rng.uniform(0.38, 0.88))
            periodicity = float(rng.uniform(0.54, 0.94))

            unique_ips = int(rng.integers(1, 6))
            unique_subnets = unique_ips
            unique_asns = int(rng.integers(1, 4))
            unique_ports = int(rng.integers(1, 4))
            unique_pairs = int(rng.integers(1, 7))
            port_entropy = float(rng.uniform(0.0, 0.85))
            syn_ack_ratio = float(rng.uniform(0.95, 1.35))
            rst_ratio = float(rng.uniform(0.0, 0.06))
            icmp_ratio = 0.0
            failed_ratio = float(rng.uniform(0.0, 0.08))
            active_conns = int(rng.integers(1, 8))
            new_flows_s = float(rng.uniform(0.1, 1.8))
            bucket_level = float(rng.uniform(0.02, 0.25))

            tls_flows = int(rng.integers(1, 4))
            tls_nonstd = float(rng.uniform(0.20, 1.0))
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=False)
            tls_ext = float(rng.uniform(4.0, 9.0))
            tls_self_signed = float(rng.uniform(0.20, 1.0))
            tls_rec_med = float(rng.uniform(84.0, 230.0))
            tls_up_down = float(rng.uniform(0.8, 2.1))
            tls_cluster = str(rng.choice(["novel_outlier", "known_malicious", "known_benign"], p=[0.55, 0.30, 0.15]))

            dns_rate = float(rng.uniform(2.2, 24.0))
            dns_nx = float(rng.uniform(0.10, 0.55))
            dns_hi_ent = int(rng.integers(2, 28))
            raw_ip = float(rng.uniform(0.05, 0.78))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.05, 0.45))
            bad_asn = float(rng.uniform(0.06, 0.75))

            cpu = float(rng.uniform(0.05, 0.35))
            mem = float(rng.uniform(0.12, 0.45))
            interactive = _sample_malicious_interactive_io(rng)
            long_conns = int(rng.integers(1, 4))

        else:  # proxy_relay_railway_farm
            egress_pkts = int(rng.integers(420, 2800))
            pkts_ratio = float(rng.uniform(0.80, 1.24))
            ingress_pkts = max(50, int(egress_pkts / pkts_ratio))
            egress_med = float(rng.uniform(240.0, 740.0))
            egress_p90 = egress_med + float(rng.uniform(160.0, 560.0))
            egress_std = float(rng.uniform(100.0, 360.0))
            ingress_med = egress_med * float(rng.uniform(0.75, 1.35))
            egress_bytes = int(egress_pkts * float(rng.uniform(300.0, 820.0)))
            ingress_bytes = max(1000, int(egress_bytes * float(rng.uniform(0.76, 1.30))))
            iat_med = float(rng.uniform(3.0, 42.0))
            iat_cv = float(rng.uniform(0.45, 1.45))
            small_pkt_ratio = float(rng.uniform(0.12, 0.40))
            periodicity = float(rng.uniform(0.12, 0.50))

            unique_ips = int(rng.integers(18, 60))
            unique_subnets = max(10, int(unique_ips * float(rng.uniform(0.65, 0.95))))
            unique_asns = int(rng.integers(8, 34))
            unique_ports = int(rng.integers(2, 14))
            unique_pairs = int(unique_ips * float(rng.uniform(1.0, 1.5)))
            port_entropy = float(rng.uniform(0.7, 2.8))
            syn_ack_ratio = float(rng.uniform(0.95, 1.50))
            rst_ratio = float(rng.uniform(0.01, 0.14))
            icmp_ratio = float(rng.uniform(0.0, 0.02))
            failed_ratio = float(rng.uniform(0.02, 0.18))
            active_conns = int(rng.integers(38, 62))
            new_flows_s = float(rng.uniform(3.0, 18.0))
            bucket_level = float(rng.uniform(0.08, 0.45))

            tls_flows = int(active_conns * float(rng.uniform(0.4, 0.8)))
            tls_nonstd = float(rng.uniform(0.10, 0.65)) if tls_flows > 0 else 0.0
            tls_cipher = _sample_tls_cipher(rng, prefer_modern=False) if tls_flows > 0 else 0.0
            tls_ext = float(rng.uniform(6.0, 12.0)) if tls_flows > 0 else 0.0
            tls_self_signed = float(rng.uniform(0.05, 0.40)) if tls_flows > 0 else 0.0
            tls_rec_med = float(rng.uniform(260.0, 720.0)) if tls_flows > 0 else 0.0
            tls_up_down = float(rng.uniform(0.75, 1.32)) if tls_flows > 0 else 0.0
            tls_cluster = (
                str(rng.choice(["novel_outlier", "none", "known_benign"], p=[0.40, 0.35, 0.25]))
                if tls_flows > 0
                else "none"
            )

            dns_rate = float(rng.uniform(0.2, 3.0))
            dns_nx = float(rng.uniform(0.0, 0.12))
            dns_hi_ent = int(rng.choice([0, 0, 1]))
            raw_ip = float(rng.uniform(0.14, 0.85))
            dns_prec = 1.0 - raw_ip
            trusted_asn = float(rng.uniform(0.10, 0.48))
            bad_asn = float(rng.uniform(0.04, 0.62))

            cpu = float(rng.uniform(0.05, 0.30))
            mem = float(rng.uniform(0.12, 0.42))
            interactive = _sample_malicious_interactive_io(rng)
            long_conns = int(rng.integers(4, 18))

        # Enforce physical invariants across all scenarios
        trusted_asn = _clip(trusted_asn, 0.0, 1.0)
        bad_asn = _clip(min(bad_asn, max(0.0, 1.0 - trusted_asn)), 0.0, 1.0)
        unique_subnets = min(unique_subnets, unique_ips)
        unique_pairs = max(unique_pairs, unique_ips, unique_ports)

        iat_p10 = max(0.05, iat_med * float(rng.uniform(0.15, 0.55)))
        iat_p90 = max(iat_med, iat_med * float(rng.uniform(1.4, 3.8)))
        egress_kbps = (egress_bytes * 8.0) / (dur_s * 1000.0)
        cpu_to_egress_kbps = (cpu * 100.0) / max(0.1, egress_kbps)

        return {
            "schema_version": "0.1.0",
            "envelope": {
                "vm_id": vm_id,
                "host_id": host_id,
                "window_start_ms": int(window_start_ms),
                "window_duration_ms": int(window_duration_ms),
                "capture_mode": "replay_sim",
            },
            "directional_flow": {
                "egress_pkts": int(egress_pkts),
                "ingress_pkts": int(ingress_pkts),
                "egress_bytes": int(egress_bytes),
                "ingress_bytes": int(ingress_bytes),
                "egress_pkt_len_median": float(egress_med),
                "egress_pkt_len_p90": float(egress_p90),
                "egress_pkt_len_std": float(egress_std),
                "ingress_pkt_len_median": float(ingress_med),
                "egress_iat_ms_median": float(iat_med),
                "egress_iat_ms_p10": float(iat_p10),
                "egress_iat_ms_p90": float(iat_p90),
                "egress_iat_cv": float(iat_cv),
                "small_pkt_ratio_egress": _clip(small_pkt_ratio, 0.0, 1.0),
                "bytes_out_in_ratio": float(egress_bytes / max(1, ingress_bytes)),
                "pkts_out_in_ratio": float(egress_pkts / max(1, ingress_pkts)),
                "periodicity_score": _clip(periodicity, 0.0, 1.0),
            },
            "fanout_scan": {
                "unique_dst_ips": int(unique_ips),
                "unique_dst_subnets_24": int(unique_subnets),
                "unique_dst_asns": int(unique_asns),
                "unique_dst_ports": int(unique_ports),
                "unique_dst_ip_port_pairs": int(unique_pairs),
                "dst_port_entropy": float(port_entropy),
                "syn_ack_ratio": float(syn_ack_ratio),
                "rst_ratio": _clip(rst_ratio, 0.0, 1.0),
                "icmp_unreachable_ratio": _clip(icmp_ratio, 0.0, 1.0),
                "failed_conn_ratio": _clip(failed_ratio, 0.0, 1.0),
                "new_flows_per_sec": float(new_flows_s),
                "active_tcp_udp_conns": int(active_conns),
                "max_dst_ip_bucket_level": float(bucket_level),
                "leaky_bucket_overflows": int(leaky_overflows),
            },
            "tls_profile": {
                "tls_flow_count": int(tls_flows),
                "tls_nonstandard_port_ratio": _clip(tls_nonstd, 0.0, 1.0),
                "tls_cipher_suite_mean": float(tls_cipher),
                "tls_ext_count_mean": float(tls_ext),
                "tls_self_signed_ratio": _clip(tls_self_signed, 0.0, 1.0),
                "tls_app_rec_len_median": float(tls_rec_med),
                "tls_upstream_downstream_rec_ratio": float(tls_up_down),
                "tls_hdbscan_cluster_state": tls_cluster,
            },
            "dns_reputation": {
                "dns_query_rate": float(dns_rate),
                "dns_nxdomain_ratio": _clip(dns_nx, 0.0, 1.0),
                "dns_high_entropy_label_count": int(dns_hi_ent),
                "dns_preceded_conn_ratio": _clip(dns_prec, 0.0, 1.0),
                "raw_ip_conn_ratio": _clip(raw_ip, 0.0, 1.0),
                "trusted_asn_cdn_ratio": trusted_asn,
                "dst_reputation_bad_ratio": bad_asn,
                "dst_known_mining_pool_hits": int(mining_pool_hits),
            },
            "host_context": {
                "cgroup_cpu_util_mean": _clip(cpu, 0.0, 1.0),
                "cgroup_mem_ratio": _clip(mem, 0.0, 1.0),
                "cpu_to_egress_kbps_ratio": float(cpu_to_egress_kbps),
                "interactive_io_ratio": _clip(interactive, 0.0, 1.0),
                "active_long_lived_conns": int(long_conns),
            },
            "tenant_context": _make_tenant_context(
                rng, scenario=scenario, plan_tier_override=plan_tier_override
            ),
        }

    def generate_vm_trajectory(
        self,
        scenario: str,
        n_windows: int = 12,
        *,
        vm_id: str | None = None,
        plan_tier: str = "free",
        start_ts_ms: int = 1_700_000_000_000,
        window_duration_ms: int = 10_000,
        validate: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate a multi-window chronological trajectory for a single VM."""
        if scenario not in SCENARIO_TO_CATEGORY:
            raise ValueError(f"Unknown scenario: {scenario!r}")
        vid = vm_id if vm_id is not None else self._random_vm_id(self._rng)
        hid = self._random_host_id(self._rng)
        windows: list[dict[str, Any]] = []
        for idx in range(n_windows):
            w = self._sample_window(
                scenario,
                rng=self._rng,
                vm_id=vid,
                host_id=hid,
                window_start_ms=start_ts_ms + idx * window_duration_ms,
                window_duration_ms=window_duration_ms,
                phase_idx=idx,
                n_windows=n_windows,
                plan_tier_override=plan_tier,
            )
            if validate:
                validate_window(w)
            windows.append(w)
        return windows

    def generate_labeled_records(
        self,
        n_samples: int = 2000,
        abuse_ratio: float = 0.15,
        start_ts_ms: int = 1_700_000_000_000,
        window_duration_ms: int = 10_000,
        seed: int | None = None,
        validate: bool = False,
    ) -> list[LabeledRecord]:
        """Generate shuffled, zero-leakage labeled TelemetryWindow records."""
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        n_malicious = int(round(n_samples * abuse_ratio))
        n_benign = max(0, n_samples - n_malicious)

        scenarios: list[str] = []
        for i in range(n_benign):
            scenarios.append(BENIGN_SCENARIOS[i % len(BENIGN_SCENARIOS)])
        for i in range(n_malicious):
            scenarios.append(MALICIOUS_SCENARIOS[i % len(MALICIOUS_SCENARIOS)])

        perm = rng.permutation(len(scenarios))
        records: list[LabeledRecord] = []
        for order_idx, raw_idx in enumerate(perm):
            scenario = scenarios[int(raw_idx)]
            category = SCENARIO_TO_CATEGORY[scenario]
            ts_ms = start_ts_ms + order_idx * window_duration_ms + int(rng.integers(0, window_duration_ms))
            w = self._sample_window(
                scenario,
                rng=rng,
                vm_id=self._random_vm_id(rng),
                host_id=self._random_host_id(rng),
                window_start_ms=ts_ms,
                window_duration_ms=window_duration_ms,
            )
            if validate:
                validate_window(w)
            records.append(
                LabeledRecord(
                    window=w,
                    label=category.value,
                    scenario=scenario,
                    is_malicious=(category != AbuseCategory.BENIGN),
                )
            )
        return records

    def generate_dataset(
        self,
        n_samples: int = 2000,
        abuse_ratio: float = 0.15,
        start_ts_ms: int = 1_700_000_000_000,
        seed: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Generate (windows, AbuseCategory label strings) with zero identifier leakage."""
        records = self.generate_labeled_records(
            n_samples=n_samples,
            abuse_ratio=abuse_ratio,
            start_ts_ms=start_ts_ms,
            seed=seed,
        )
        return [r.window for r in records], [r.label for r in records]


def generate_dataset(
    n_samples: int = 2000,
    abuse_ratio: float = 0.15,
    start_ts_ms: int = 1_700_000_000_000,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Module-level convenience wrapper around SandboxTrafficSimulator.generate_dataset."""
    sim = SandboxTrafficSimulator(seed=seed)
    return sim.generate_dataset(
        n_samples=n_samples,
        abuse_ratio=abuse_ratio,
        start_ts_ms=start_ts_ms,
        seed=seed,
    )
