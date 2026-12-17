"""Canonical TelemetryWindow schema contract, feature vector extraction, and validation.

Shared by collector/, engine/, auditor/, training/, and tests/.
Enforces two non-negotiable invariants:
1. Anti-leakage (arXiv:2610.20658): envelope identifiers are NEVER included in ML feature vectors.
2. Anti-JPDH (arXiv:2610.18612): zero raw guest-controlled strings exist in the schema.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "telemetry_window.schema.json"

with SCHEMA_PATH.open("r", encoding="utf-8") as _f:
    TELEMETRY_WINDOW_SCHEMA: dict[str, Any] = json.load(_f)

_VALIDATOR = jsonschema.Draft202012Validator(TELEMETRY_WINDOW_SCHEMA)


class EnforcementBand(str, Enum):
    FULL_EGRESS = "full_egress"                # T > 0.7
    THROTTLE_WEB_ONLY = "throttle_web_only"    # 0.4 < T <= 0.7
    CURATED_ALLOWLIST = "curated_allowlist"    # 0.2 < T <= 0.4
    CUT_AND_ESCALATE = "cut_and_escalate"      # T <= 0.2


class AbuseCategory(str, Enum):
    BENIGN = "benign"
    CRYPTOJACKING = "cryptojacking"
    SCANNING = "scanning"
    DDOS_FLOOD = "ddos_flood"
    C2_BEACON = "c2_beacon"
    PROXY_RELAY = "proxy_relay"
    EXFILTRATION = "exfiltration"
    UNKNOWN_SUSPICIOUS = "unknown_suspicious"


TLS_CLUSTER_STATE_MAP: dict[str, float] = {
    "none": 0.0,
    "known_benign": 1.0,
    "novel_outlier": 2.0,
    "known_malicious": 3.0,
}

# Ordered behavioral feature paths extracted for Tier 1 ML scoring (zero envelope/identifier fields).
# Mirrors the ~20-30 high-leverage numeric signals across directional flow, fanout/scan, TLS, DNS/ASN, and host context.
FEATURE_SPECS: tuple[tuple[str, str], ...] = (
    # Directional flow (Crypto-Aegis, arXiv:1910.09272)
    ("directional_flow", "egress_pkt_len_median"),
    ("directional_flow", "egress_pkt_len_p90"),
    ("directional_flow", "egress_pkt_len_std"),
    ("directional_flow", "ingress_pkt_len_median"),
    ("directional_flow", "egress_iat_ms_median"),
    ("directional_flow", "egress_iat_cv"),
    ("directional_flow", "small_pkt_ratio_egress"),
    ("directional_flow", "bytes_out_in_ratio"),
    ("directional_flow", "pkts_out_in_ratio"),
    ("directional_flow", "periodicity_score"),
    # Fanout, scanning, leaky bucket & connection caps
    ("fanout_scan", "unique_dst_ips"),
    ("fanout_scan", "unique_dst_subnets_24"),
    ("fanout_scan", "unique_dst_asns"),
    ("fanout_scan", "unique_dst_ports"),
    ("fanout_scan", "unique_dst_ip_port_pairs"),
    ("fanout_scan", "dst_port_entropy"),
    ("fanout_scan", "syn_ack_ratio"),
    ("fanout_scan", "rst_ratio"),
    ("fanout_scan", "icmp_unreachable_ratio"),
    ("fanout_scan", "failed_conn_ratio"),
    ("fanout_scan", "new_flows_per_sec"),
    ("fanout_scan", "active_tcp_udp_conns"),
    ("fanout_scan", "max_dst_ip_bucket_level"),
    ("fanout_scan", "leaky_bucket_overflows"),
    # TLS profile (arXiv:2109.03878)
    ("tls_profile", "tls_nonstandard_port_ratio"),
    ("tls_profile", "tls_self_signed_ratio"),
    ("tls_profile", "tls_app_rec_len_median"),
    ("tls_profile", "tls_upstream_downstream_rec_ratio"),
    ("tls_profile", "tls_hdbscan_cluster_state"),
    # Highest-leverage signal: DNS-to-IP correlation + Destination ASN reputation
    ("dns_reputation", "dns_query_rate"),
    ("dns_reputation", "dns_nxdomain_ratio"),
    ("dns_reputation", "dns_high_entropy_label_count"),
    ("dns_reputation", "dns_preceded_conn_ratio"),
    ("dns_reputation", "raw_ip_conn_ratio"),
    ("dns_reputation", "trusted_asn_cdn_ratio"),
    ("dns_reputation", "dst_reputation_bad_ratio"),
    ("dns_reputation", "dst_known_mining_pool_hits"),
    # Host context (out-of-band cgroup CPU + interactive I/O)
    ("host_context", "cgroup_cpu_util_mean"),
    ("host_context", "cgroup_mem_ratio"),
    ("host_context", "cpu_to_egress_kbps_ratio"),
    ("host_context", "interactive_io_ratio"),
    ("host_context", "active_long_lived_conns"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f"{sec}.{key}" for sec, key in FEATURE_SPECS)

# Compact Tier 1 (~20 feature) fast subset for ~10us shallow GBDT scoring
TIER1_FAST_FEATURES: tuple[tuple[str, str], ...] = (
    ("directional_flow", "egress_pkt_len_median"),
    ("directional_flow", "egress_iat_cv"),
    ("directional_flow", "small_pkt_ratio_egress"),
    ("directional_flow", "bytes_out_in_ratio"),
    ("directional_flow", "periodicity_score"),
    ("fanout_scan", "unique_dst_ip_port_pairs"),
    ("fanout_scan", "dst_port_entropy"),
    ("fanout_scan", "syn_ack_ratio"),
    ("fanout_scan", "failed_conn_ratio"),
    ("fanout_scan", "active_tcp_udp_conns"),
    ("fanout_scan", "max_dst_ip_bucket_level"),
    ("fanout_scan", "leaky_bucket_overflows"),
    ("tls_profile", "tls_nonstandard_port_ratio"),
    ("tls_profile", "tls_hdbscan_cluster_state"),
    ("dns_reputation", "dns_nxdomain_ratio"),
    ("dns_reputation", "dns_high_entropy_label_count"),
    ("dns_reputation", "raw_ip_conn_ratio"),
    ("dns_reputation", "trusted_asn_cdn_ratio"),
    ("dns_reputation", "dst_reputation_bad_ratio"),
    ("host_context", "cgroup_cpu_util_mean"),
    ("host_context", "cpu_to_egress_kbps_ratio"),
    ("host_context", "interactive_io_ratio"),
)

TIER1_FAST_FEATURE_NAMES: tuple[str, ...] = tuple(f"{sec}.{key}" for sec, key in TIER1_FAST_FEATURES)


def validate_window(window: dict[str, Any]) -> None:
    """Validate a TelemetryWindow dict against schemas/telemetry_window.schema.json."""
    _VALIDATOR.validate(window)


def extract_feature_vector(
    window: dict[str, Any],
    *,
    fast_subset: bool = True,
) -> np.ndarray:
    """Extract a 1D float64 behavioral feature vector, strictly excluding envelope metadata."""
    specs = TIER1_FAST_FEATURES if fast_subset else FEATURE_SPECS
    values = np.empty(len(specs), dtype=np.float64)
    for idx, (sec, key) in enumerate(specs):
        raw = window[sec][key]
        if key == "tls_hdbscan_cluster_state":
            values[idx] = TLS_CLUSTER_STATE_MAP.get(str(raw), 0.0)
        else:
            values[idx] = float(raw)
    return values


def extract_feature_matrix(
    windows: list[dict[str, Any]],
    *,
    fast_subset: bool = True,
) -> np.ndarray:
    """Extract a 2D (N, D) float64 feature matrix from a list of TelemetryWindow dicts."""
    if not windows:
        n_cols = len(TIER1_FAST_FEATURES if fast_subset else FEATURE_SPECS)
        return np.empty((0, n_cols), dtype=np.float64)
    return np.vstack([extract_feature_vector(w, fast_subset=fast_subset) for w in windows])


def band_from_trust(trust: float) -> EnforcementBand:
    """Map continuous EMA trust T_t in [0, 1] to the 4-band graduated enforcement policy."""
    if trust > 0.7:
        return EnforcementBand.FULL_EGRESS
    if trust > 0.4:
        return EnforcementBand.THROTTLE_WEB_ONLY
    if trust > 0.2:
        return EnforcementBand.CURATED_ALLOWLIST
    return EnforcementBand.CUT_AND_ESCALATE


def vm_id_to_u32(vm_id: str | int) -> int:
    """Canonical deterministic uint32 VM ID mapping shared by controller, DNS proxy, and BPF maps.

    Numeric strings / ints in [1, 2**32 - 1] pass through directly; arbitrary string IDs
    use the big-endian first 4 bytes of SHA-256 (clamped away from 0).
    """
    if isinstance(vm_id, int):
        val = vm_id & 0xFFFFFFFF
        return val if val != 0 else 1
    s = str(vm_id).strip()
    if s.isdigit():
        val = int(s) & 0xFFFFFFFF
        return val if val != 0 else 1
    digest = hashlib.sha256(s.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return val if val != 0 else 1

