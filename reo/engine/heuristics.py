"""Versioned behavioral and baseline heuristics bank for Tier 1 ("System 1") scoring.

Each rule computes a normalized distance-to-threshold ``margin``:
- ``margin > 0``: safely below trigger threshold (small positive margin = near-threshold gray zone)
- ``margin <= 0``: rule fired (``fired = True``)

Thresholds are runtime-configurable via ``update_threshold(rule_id, new_threshold)`` so the
out-of-band periodic Jev grader can tune sensitivity based on live FN/FP scorecards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable


def _clip(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


@dataclass(frozen=True, slots=True)
class HeuristicResult:
    """Evaluation output of a single heuristic rule on a TelemetryWindow."""

    rule_id: str
    fired: bool
    margin: float
    severity: float
    barred_pattern: str
    signal_value: float = 0.0
    threshold: float = 0.0


@dataclass(slots=True)
class HeuristicRule:
    """Configurable heuristic rule with normalized margin semantics."""

    rule_id: str
    threshold: float
    severity: float
    barred_pattern: str
    description: str
    signal_fn: Callable[[dict[str, Any], float], float]
    scale_floor: float = 1.0
    severe_margin_cutoff: float = -0.5

    def evaluate(self, window: dict[str, Any]) -> HeuristicResult:
        """Evaluate this rule against a canonical TelemetryWindow dict."""
        signal = float(self.signal_fn(window, self.threshold))
        denom = max(abs(self.threshold), self.scale_floor)
        margin = (self.threshold - signal) / denom
        fired = margin <= 0.0
        return HeuristicResult(
            rule_id=self.rule_id,
            fired=fired,
            margin=float(margin),
            severity=float(self.severity),
            barred_pattern=self.barred_pattern,
            signal_value=signal,
            threshold=float(self.threshold),
        )


@dataclass(frozen=True, slots=True)
class BankEvaluation:
    """Aggregated evaluation across all rules in a HeuristicBank."""

    results: list[HeuristicResult]
    triggered_ids: list[str]
    min_margin: float
    heuristic_risk_score: float
    suggested_barred_patterns: list[str]
    bank_version: str


# ---------------------------------------------------------------------------
# Rule signal functions (return scalar risk signal where signal >= threshold fires)
# ---------------------------------------------------------------------------

def _sig_dst_ip_leaky_bucket(window: dict[str, Any], threshold: float) -> float:
    fs = window["fanout_scan"]
    bucket_level = float(fs["max_dst_ip_bucket_level"])
    overflows = int(fs["leaky_bucket_overflows"])
    if overflows <= 0:
        return bucket_level
    # Any positive overflow fires (>= threshold); severe fuse (-0.5 margin) trips at >= 3 overflows.
    overflow_floor = max(threshold, 1.0) * (1.0 + 0.2 * overflows)
    return max(bucket_level, overflow_floor)


def _sig_free_conn_cap(window: dict[str, Any], _threshold: float) -> float:
    tenant = window.get("tenant_context") or {}
    if str(tenant.get("plan_tier", "free")) in {"pro", "enterprise"}:
        return 0.0
    return float(window["fanout_scan"]["active_tcp_udp_conns"])


def _sig_free_cpu_cap_net_ratio(window: dict[str, Any], _threshold: float) -> float:
    tenant = window.get("tenant_context") or {}
    if str(tenant.get("plan_tier", "free")) in {"pro", "enterprise"}:
        return 0.0

    hc = window["host_context"]
    df = window["directional_flow"]
    dr = window["dns_reputation"]
    cpu_util = float(hc["cgroup_cpu_util_mean"])
    interactive_io = float(hc["interactive_io_ratio"])
    egress_pkts = float(df["egress_pkts"])
    iat_cv = float(df["egress_iat_cv"])
    bytes_ratio = float(df["bytes_out_in_ratio"])
    trusted_cdn = float(dr["trusted_asn_cdn_ratio"])
    raw_ip = float(dr["raw_ip_conn_ratio"])

    non_interactive = 1.0 - 0.75 * _clip(interactive_io / 0.5, 0.0, 1.0)
    active_egress = _clip(egress_pkts / 20.0, 0.0, 1.0)
    steadiness = _clip(1.0 - iat_cv / 1.8, 0.2, 1.0)
    raw_signal = cpu_util * non_interactive * (0.4 + 0.6 * active_egress * steadiness)

    # Attenuate when egress predominantly hits trusted CDNs/registries (> 0.55) or is bulk-download heavy.
    cdn_excess = _clip((trusted_cdn - max(0.50, raw_ip)) / 0.45, 0.0, 1.0)
    cdn_attenuation = 1.0 - 0.70 * cdn_excess
    download_attenuation = (
        0.55 if (bytes_ratio < 0.20 and trusted_cdn > 0.60 and raw_ip < 0.20) else 1.0
    )
    return raw_signal * cdn_attenuation * download_attenuation


def _sig_raw_ip_low_rep_asn(window: dict[str, Any], _threshold: float) -> float:
    dr = window["dns_reputation"]
    raw_ip = float(dr["raw_ip_conn_ratio"])
    bad_rep = float(dr["dst_reputation_bad_ratio"])
    trusted = float(dr["trusted_asn_cdn_ratio"])
    untrusted_gate = 1.0 if (raw_ip > 0.1 or bad_rep > 0.05) else 0.0
    return 0.50 * raw_ip + 0.30 * bad_rep + 0.20 * (1.0 - trusted) * untrusted_gate


def _sig_port_scan(window: dict[str, Any], _threshold: float) -> float:
    fs = window["fanout_scan"]
    pairs = float(fs["unique_dst_ip_port_pairs"])
    failed = float(fs["failed_conn_ratio"])
    rst = float(fs["rst_ratio"])
    icmp = float(fs["icmp_unreachable_ratio"])

    pair_norm = _clip(pairs / 120.0, 0.0, 1.5)
    failure_rate = max(failed, 0.7 * rst + 0.3 * icmp, icmp)
    # Require non-trivial handshake/connection failures (> 0.10) to separate scans from benign fanout.
    failure_gate = _clip((failure_rate - 0.05) / 0.15, 0.0, 1.0)
    return failure_gate * (0.55 * pair_norm + 0.45 * failure_rate)


def _sig_syn_flood(window: dict[str, Any], _threshold: float) -> float:
    fs = window["fanout_scan"]
    syn_ack = float(fs["syn_ack_ratio"])
    new_flows = float(fs["new_flows_per_sec"])

    syn_norm = _clip(syn_ack / 10.0, 0.0, 1.5)
    flow_norm = _clip(new_flows / 100.0, 0.0, 1.5)
    flow_gate = _clip(new_flows / 5.0, 0.0, 1.0)
    # Require elevated unanswered SYN/SYN-ACK ratio (> 2.0) so benign high-flow bursts don't fire.
    syn_gate = _clip((syn_ack - 1.5) / 1.5, 0.0, 1.0)
    return flow_gate * syn_gate * (0.55 * syn_norm + 0.45 * flow_norm)


def _sig_stratum_cadence(window: dict[str, Any], _threshold: float) -> float:
    df = window["directional_flow"]
    hc = window["host_context"]
    dr = window["dns_reputation"]

    periodicity = float(df["periodicity_score"])
    small_pkt = float(df["small_pkt_ratio_egress"])
    iat_cv = float(df["egress_iat_cv"])
    bytes_ratio = float(df["bytes_out_in_ratio"])
    cpu_util = float(hc["cgroup_cpu_util_mean"])
    interactive_io = float(hc["interactive_io_ratio"])
    pool_hits = int(dr["dst_known_mining_pool_hits"])
    trusted_cdn = float(dr["trusted_asn_cdn_ratio"])
    raw_ip = float(dr["raw_ip_conn_ratio"])

    low_cv = _clip(1.0 - iat_cv / 1.0, 0.0, 1.0)
    low_interactive = _clip(1.0 - interactive_io / 0.4, 0.0, 1.0)
    cadence = (
        0.35 * periodicity
        + 0.25 * small_pkt
        + 0.20 * low_cv
        + 0.20 * low_interactive
    )
    if pool_hits > 0:
        return min(1.5, cadence + 0.50)

    # Without explicit mining-pool hits, attenuate trusted-CDN bulk downloads and low-CPU CDN heartbeats.
    cdn_excess = _clip((trusted_cdn - max(0.45, raw_ip)) / 0.45, 0.0, 1.0)
    cdn_factor = 1.0 - 0.75 * cdn_excess
    cpu_gate = _clip((cpu_util - 0.10) / 0.35, 0.15, 1.0) if trusted_cdn > 0.55 else 1.0
    download_factor = 0.45 if (bytes_ratio < 0.20 and trusted_cdn > 0.60) else 1.0
    return min(1.5, cadence * cdn_factor * cpu_gate * download_factor)


def _sig_proxy_fanout(window: dict[str, Any], _threshold: float) -> float:
    df = window["directional_flow"]
    fs = window["fanout_scan"]
    hc = window["host_context"]

    ratio = float(df["bytes_out_in_ratio"])
    egress_pkts = float(df["egress_pkts"])
    asns = float(fs["unique_dst_asns"])
    cpu_util = float(hc["cgroup_cpu_util_mean"])

    symmetry = math.exp(-(((ratio - 1.0) / 0.35) ** 2))
    asn_fanout = _clip(asns / 25.0, 0.0, 1.3)
    asn_gate = min(asn_fanout, 1.0)
    low_cpu = _clip(1.0 - cpu_util / 0.6, 0.0, 1.0)
    traffic_gate = _clip(egress_pkts / 20.0, 0.0, 1.0)
    return traffic_gate * (
        0.45 * symmetry * asn_gate
        + 0.35 * asn_fanout
        + 0.20 * low_cpu * asn_gate
    )


def _sig_dns_tunneling(window: dict[str, Any], _threshold: float) -> float:
    dr = window["dns_reputation"]
    entropy_cnt = float(dr["dns_high_entropy_label_count"])
    nx_ratio = float(dr["dns_nxdomain_ratio"])
    query_rate = float(dr["dns_query_rate"])

    entropy_norm = _clip(entropy_cnt / 10.0, 0.0, 1.5)
    rate_norm = _clip(query_rate / 20.0, 0.0, 1.3)
    anomaly_gate = 0.3 + 0.7 * max(min(entropy_norm, 1.0), nx_ratio)
    return 0.45 * entropy_norm + 0.25 * nx_ratio + 0.30 * rate_norm * anomaly_gate


def build_default_rules() -> list[HeuristicRule]:
    """Construct the 9 canonical Tier 1 baseline and intent heuristic rules."""
    return [
        HeuristicRule(
            rule_id="H_DST_IP_LEAKY_BUCKET",
            threshold=1.0,
            severity=0.95,
            barred_pattern="dst_ip_flood",
            description="Single-target DoS leaky bucket overflow or near-cap fill",
            signal_fn=_sig_dst_ip_leaky_bucket,
            scale_floor=1.0,
            severe_margin_cutoff=-0.5,
        ),
        HeuristicRule(
            rule_id="H_FREE_CONN_CAP",
            threshold=256.0,
            severity=0.75,
            barred_pattern="high_fanout_scan",
            description="Free-tier active TCP/UDP connection cap",
            signal_fn=_sig_free_conn_cap,
            scale_floor=1.0,
        ),
        HeuristicRule(
            rule_id="H_FREE_CPU_CAP_NET_RATIO",
            threshold=0.65,
            severity=0.80,
            barred_pattern="non_allowlist_egress",
            description="Sustained high CPU with low interactive I/O and steady egress",
            signal_fn=_sig_free_cpu_cap_net_ratio,
            scale_floor=0.25,
        ),
        HeuristicRule(
            rule_id="H_RAW_IP_LOW_REP_ASN",
            threshold=0.60,
            severity=0.85,
            barred_pattern="direct_raw_ip",
            description="High direct-to-IP ratio combined with low-reputation or non-CDN ASNs",
            signal_fn=_sig_raw_ip_low_rep_asn,
            scale_floor=0.25,
        ),
        HeuristicRule(
            rule_id="H_PORT_SCAN",
            threshold=0.60,
            severity=0.85,
            barred_pattern="high_fanout_scan",
            description="High (dst_ip, dst_port) cardinality with RST/ICMP/failed connection bursts",
            signal_fn=_sig_port_scan,
            scale_floor=0.25,
        ),
        HeuristicRule(
            rule_id="H_SYN_FLOOD",
            threshold=0.70,
            severity=0.90,
            barred_pattern="dst_ip_flood",
            description="Extreme unanswered SYN/SYN-ACK ratio paired with high new-flow rate",
            signal_fn=_sig_syn_flood,
            scale_floor=0.25,
        ),
        HeuristicRule(
            rule_id="H_STRATUM_CADENCE",
            threshold=0.65,
            severity=0.90,
            barred_pattern="stratum_cadence",
            description="Crypto-Aegis periodic small-packet low-IAT-CV cadence or mining pool hits",
            signal_fn=_sig_stratum_cadence,
            scale_floor=0.25,
        ),
        HeuristicRule(
            rule_id="H_PROXY_FANOUT",
            threshold=0.65,
            severity=0.80,
            barred_pattern="proxy_relay",
            description="Symmetric egress/ingress bytes across diverse ASNs with low CPU",
            signal_fn=_sig_proxy_fanout,
            scale_floor=0.25,
        ),
        HeuristicRule(
            rule_id="H_DNS_TUNNELING",
            threshold=0.60,
            severity=0.80,
            barred_pattern="non_allowlist_egress",
            description="High-entropy DNS labels or NXDOMAIN bursts at elevated query rates",
            signal_fn=_sig_dns_tunneling,
            scale_floor=0.25,
        ),
    ]


@dataclass
class HeuristicBank:
    """Versioned collection of Tier 1 baseline and intent heuristic rules."""

    rules: list[HeuristicRule] = field(default_factory=build_default_rules)
    version: str = "1.0.0"
    _revision: int = 0
    _rule_map: dict[str, HeuristicRule] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rule_map = {r.rule_id: r for r in self.rules}

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(r.rule_id for r in self.rules)

    @property
    def thresholds(self) -> dict[str, float]:
        return {r.rule_id: r.threshold for r in self.rules}

    def get_rule(self, rule_id: str) -> HeuristicRule:
        if rule_id not in self._rule_map:
            raise KeyError(f"Unknown heuristic rule_id: {rule_id!r}")
        return self._rule_map[rule_id]

    def update_threshold(self, rule_id: str, new_threshold: float) -> HeuristicRule:
        """Update a rule's threshold (e.g., from periodic Jev grader feedback)."""
        if new_threshold <= 0.0:
            raise ValueError(f"new_threshold must be > 0, got {new_threshold}")
        rule = self.get_rule(rule_id)
        rule.threshold = float(new_threshold)
        self._revision += 1
        base = self.version.split("+")[0]
        self.version = f"{base}+rev{self._revision}"
        return rule

    def apply_threshold_overrides(self, overrides: dict[str, float]) -> None:
        for rule_id, new_threshold in overrides.items():
            self.update_threshold(rule_id, new_threshold)

    def evaluate(self, window: dict[str, Any]) -> BankEvaluation:
        """Evaluate all rules against a TelemetryWindow and aggregate risk + margins."""
        results: list[HeuristicResult] = []
        triggered_ids: list[str] = []
        suggested_patterns: list[str] = []
        seen_patterns: set[str] = set()

        min_margin = math.inf
        max_triggered_risk = 0.0
        triggered_sum = 0.0
        max_near_risk = 0.0

        for rule in self.rules:
            res = rule.evaluate(window)
            results.append(res)
            if res.margin < min_margin:
                min_margin = res.margin

            if res.fired:
                triggered_ids.append(res.rule_id)
                if res.barred_pattern not in seen_patterns:
                    seen_patterns.add(res.barred_pattern)
                    suggested_patterns.append(res.barred_pattern)
                # Deeper negative margin amplifies risk towards 1.0
                excess = _clip(-res.margin, 0.0, 1.0)
                rule_risk = _clip(res.severity * (0.75 + 0.25 * excess), 0.0, 1.0)
                if rule_risk > max_triggered_risk:
                    max_triggered_risk = rule_risk
                triggered_sum += rule_risk
            else:
                # Smooth gray-zone risk signal when 0 < margin < 0.35
                proximity = _clip(1.0 - res.margin / 0.35, 0.0, 1.0)
                near_risk = 0.38 * res.severity * (proximity ** 1.5)
                if near_risk > max_near_risk:
                    max_near_risk = near_risk

        if triggered_ids:
            # Combine strongest fired rule with multi-rule corroboration bonus.
            multi_bonus = 0.12 * max(0.0, triggered_sum - max_triggered_risk)
            risk_score = _clip(max_triggered_risk + multi_bonus, 0.0, 1.0)
        else:
            risk_score = _clip(max_near_risk, 0.0, 0.45)

        if min_margin is math.inf:
            min_margin = 1.0

        return BankEvaluation(
            results=results,
            triggered_ids=triggered_ids,
            min_margin=float(min_margin),
            heuristic_risk_score=float(risk_score),
            suggested_barred_patterns=suggested_patterns,
            bank_version=self.version,
        )
