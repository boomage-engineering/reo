"""Tier 0 sketch poller and TelemetryWindow feature projection.

Polls VMSketch + HostCgroupStats + optional TenantMetadata every 5-15 s and projects
them into a canonical TelemetryWindow dictionary conforming to
schemas/telemetry_window.schema.json in < 100 us per window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from reo.collector.sketch import VMSketch
from reo.schema import validate_window


@dataclass(slots=True)
class HostCgroupStats:
    """Out-of-band hypervisor/cgroup metrics for a VM polling interval."""

    cpu_util_mean: float
    mem_ratio: float
    interactive_io_ratio: float
    active_long_lived_conns: int = 0


@dataclass(slots=True)
class TenantMetadata:
    """Closed-enum tenant metadata (optional, used for priors & async Jev context)."""

    account_age_bucket: str = "1d_7d"
    plan_tier: str = "free"
    prior_clean_windows_bucket: str = "1_10"


def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


class SketchPoller:
    """Projects Tier 0 VMSketch + host cgroup telemetry into canonical TelemetryWindow dicts."""

    def __init__(self, *, default_host_id: str = "host-01", default_capture_mode: str = "ebpf_sketch_poll") -> None:
        self.default_host_id = default_host_id
        self.default_capture_mode = default_capture_mode

    def poll(
        self,
        sketch: VMSketch,
        host_stats: HostCgroupStats,
        *,
        window_start_ms: int,
        window_duration_ms: int = 10_000,
        tenant: TenantMetadata | None = None,
        host_id: str | None = None,
        capture_mode: str | None = None,
        validate: bool = False,
        reset_window: bool = False,
    ) -> dict[str, Any]:
        """Poll a VMSketch and return a TelemetryWindow dictionary (< 100 us when validate=False)."""
        dur_ms = int(min(600_000, max(1000, window_duration_ms)))
        dur_s = dur_ms * 1e-3

        egress_pkts = sketch.egress_pkts
        ingress_pkts = sketch.ingress_pkts
        egress_bytes = sketch.egress_bytes
        ingress_bytes = sketch.ingress_bytes

        # Directional flow (Crypto-Aegis, arXiv:1910.09272)
        small_pkt_ratio = _clamp01(sketch.small_egress_pkts / egress_pkts) if egress_pkts > 0 else 0.0
        bytes_out_in = (egress_bytes / ingress_bytes) if ingress_bytes > 0 else (float(egress_bytes) if egress_bytes > 0 else 0.0)
        pkts_out_in = (egress_pkts / ingress_pkts) if ingress_pkts > 0 else (float(egress_pkts) if egress_pkts > 0 else 0.0)

        # Fanout & scan
        unique_dst_ips = sketch.hll_dst_ips.count()
        unique_dst_subnets = sketch.hll_dst_subnets.count()
        unique_dst_ports = sketch.hll_dst_ports.count()
        unique_dst_ip_port = sketch.hll_dst_ip_port.count()

        syn_cnt = sketch.syn_cnt
        syn_ack_cnt = sketch.syn_ack_cnt
        syn_ack_ratio = (syn_cnt / syn_ack_cnt) if syn_ack_cnt > 0 else (float(syn_cnt) if syn_cnt > 0 else 0.0)

        rst_denom = syn_cnt + ingress_pkts
        rst_ratio = _clamp01(sketch.rst_cnt / rst_denom) if rst_denom > 0 else 0.0
        icmp_ratio = _clamp01(sketch.icmp_unreach_cnt / egress_pkts) if egress_pkts > 0 else 0.0
        if syn_cnt > 0:
            failures = max(0, syn_cnt - syn_ack_cnt) + sketch.rst_cnt + sketch.icmp_unreach_cnt
            failed_conn_ratio = _clamp01(failures / (syn_cnt + sketch.rst_cnt + sketch.icmp_unreach_cnt))
        else:
            failed_conn_ratio = _clamp01((sketch.rst_cnt + sketch.icmp_unreach_cnt) / max(1, egress_pkts)) if egress_pkts > 0 else 0.0

        new_flows_per_sec = sketch.new_flow_cnt / dur_s
        active_conns = sketch.active_tcp_udp_conns
        if active_conns == 0 and egress_pkts > 0:
            active_conns = unique_dst_ip_port

        # TLS profile
        tls_flows = sketch.tls_flow_count
        if tls_flows > 0:
            tls_nonstd_ratio = _clamp01(sketch.tls_nonstandard_port_cnt / tls_flows)
            tls_cipher_mean = (sketch.tls_cipher_suite_sum / sketch._tls_cipher_cnt) if sketch._tls_cipher_cnt > 0 else 0.0
            tls_ext_mean = (sketch.tls_ext_count_sum / sketch._tls_ext_cnt) if sketch._tls_ext_cnt > 0 else 0.0
            tls_self_signed = _clamp01(sketch.tls_self_signed_cnt / tls_flows)
        else:
            tls_nonstd_ratio = 0.0
            tls_cipher_mean = 0.0
            tls_ext_mean = 0.0
            tls_self_signed = 0.0

        tls_up = sketch.tls_upstream_records
        tls_down = sketch.tls_downstream_records
        tls_up_down = (tls_up / tls_down) if tls_down > 0 else (float(tls_up) if tls_up > 0 else 0.0)

        # DNS-to-IP correlation & Destination ASN reputation
        queries, nxdomain, high_ent = sketch.dns_cache.get_vm_stats(sketch.vm_id, reset=reset_window)
        dns_query_rate = queries / dur_s
        dns_nxdomain_ratio = _clamp01(nxdomain / queries) if queries > 0 else 0.0

        conn_total = sketch.dns_preceded_conns + sketch.raw_ip_conns
        if conn_total > 0:
            dns_prec_ratio = _clamp01(sketch.dns_preceded_conns / conn_total)
            raw_ip_ratio = _clamp01(sketch.raw_ip_conns / conn_total)
        else:
            pkt_dns_total = sketch._dns_preceded_pkts + sketch._raw_ip_pkts
            if pkt_dns_total > 0:
                dns_prec_ratio = _clamp01(sketch._dns_preceded_pkts / pkt_dns_total)
                raw_ip_ratio = _clamp01(sketch._raw_ip_pkts / pkt_dns_total)
            else:
                dns_prec_ratio = 0.0
                raw_ip_ratio = 0.0

        asn_total = sketch._asn_classified_total
        if asn_total > 0:
            trusted_asn_ratio = _clamp01(sketch.trusted_asn_hits / asn_total)
            bad_asn_ratio = _clamp01(sketch.bad_asn_hits / asn_total)
            mining_hits = sketch.mining_pool_hits
        else:
            asn_pkt_total = sketch._asn_pkt_total
            if asn_pkt_total > 0:
                trusted_asn_ratio = _clamp01(sketch._trusted_asn_pkts / asn_pkt_total)
                bad_asn_ratio = _clamp01(sketch._bad_asn_pkts / asn_pkt_total)
                mining_hits = sketch._mining_pool_pkt_hits
            else:
                trusted_asn_ratio = 0.0
                bad_asn_ratio = 0.0
                mining_hits = 0

        # Host context
        cpu_util = _clamp01(float(host_stats.cpu_util_mean))
        mem_ratio = _clamp01(float(host_stats.mem_ratio))
        interactive_io = _clamp01(float(host_stats.interactive_io_ratio))
        egress_kbps = (egress_bytes * 8.0) / (dur_s * 1000.0)
        cpu_to_egress_kbps = (cpu_util * 100.0) / max(0.1, egress_kbps)

        envelope: dict[str, Any] = {
            "vm_id": sketch.vm_id,
            "host_id": host_id if host_id is not None else self.default_host_id,
            "window_start_ms": max(0, int(window_start_ms)),
            "window_duration_ms": dur_ms,
            "capture_mode": capture_mode if capture_mode is not None else self.default_capture_mode,
        }

        window: dict[str, Any] = {
            "schema_version": "0.1.0",
            "envelope": envelope,
            "directional_flow": {
                "egress_pkts": int(egress_pkts),
                "ingress_pkts": int(ingress_pkts),
                "egress_bytes": int(egress_bytes),
                "ingress_bytes": int(ingress_bytes),
                "egress_pkt_len_median": float(sketch._egress_len_hist.quantile(0.50)),
                "egress_pkt_len_p90": float(sketch._egress_len_hist.quantile(0.90)),
                "egress_pkt_len_std": float(sketch.egress_pkt_len_std()),
                "ingress_pkt_len_median": float(sketch._ingress_len_hist.quantile(0.50)),
                "egress_iat_ms_median": float(sketch._iat_hist.quantile(0.50)),
                "egress_iat_ms_p10": float(sketch._iat_hist.quantile(0.10)),
                "egress_iat_ms_p90": float(sketch._iat_hist.quantile(0.90)),
                "egress_iat_cv": float(sketch.egress_iat_cv()),
                "small_pkt_ratio_egress": float(small_pkt_ratio),
                "bytes_out_in_ratio": float(bytes_out_in),
                "pkts_out_in_ratio": float(pkts_out_in),
                "periodicity_score": float(sketch.periodicity_score()),
            },
            "fanout_scan": {
                "unique_dst_ips": int(unique_dst_ips),
                "unique_dst_subnets_24": int(unique_dst_subnets),
                "unique_dst_asns": int(len(sketch._seen_asns)),
                "unique_dst_ports": int(unique_dst_ports),
                "unique_dst_ip_port_pairs": int(unique_dst_ip_port),
                "dst_port_entropy": float(sketch.dst_port_entropy()),
                "syn_ack_ratio": float(syn_ack_ratio),
                "rst_ratio": float(rst_ratio),
                "icmp_unreachable_ratio": float(icmp_ratio),
                "failed_conn_ratio": float(failed_conn_ratio),
                "new_flows_per_sec": float(new_flows_per_sec),
                "active_tcp_udp_conns": int(active_conns),
                "max_dst_ip_bucket_level": float(sketch.max_dst_ip_bucket_level),
                "leaky_bucket_overflows": int(sketch.leaky_bucket_overflows),
            },
            "tls_profile": {
                "tls_flow_count": int(tls_flows),
                "tls_nonstandard_port_ratio": float(tls_nonstd_ratio),
                "tls_cipher_suite_mean": float(tls_cipher_mean),
                "tls_ext_count_mean": float(tls_ext_mean),
                "tls_self_signed_ratio": float(tls_self_signed),
                "tls_app_rec_len_median": float(sketch._tls_app_len_hist.quantile(0.50)),
                "tls_upstream_downstream_rec_ratio": float(tls_up_down),
                "tls_hdbscan_cluster_state": sketch.tls_cluster_state,
            },
            "dns_reputation": {
                "dns_query_rate": float(dns_query_rate),
                "dns_nxdomain_ratio": float(dns_nxdomain_ratio),
                "dns_high_entropy_label_count": int(high_ent),
                "dns_preceded_conn_ratio": float(dns_prec_ratio),
                "raw_ip_conn_ratio": float(raw_ip_ratio),
                "trusted_asn_cdn_ratio": float(trusted_asn_ratio),
                "dst_reputation_bad_ratio": float(bad_asn_ratio),
                "dst_known_mining_pool_hits": int(mining_hits),
            },
            "host_context": {
                "cgroup_cpu_util_mean": float(cpu_util),
                "cgroup_mem_ratio": float(mem_ratio),
                "cpu_to_egress_kbps_ratio": float(cpu_to_egress_kbps),
                "interactive_io_ratio": float(interactive_io),
                "active_long_lived_conns": max(0, int(host_stats.active_long_lived_conns)),
            },
        }

        if tenant is not None:
            window["tenant_context"] = {
                "account_age_bucket": tenant.account_age_bucket,
                "plan_tier": tenant.plan_tier,
                "prior_clean_windows_bucket": tenant.prior_clean_windows_bucket,
            }

        if validate:
            validate_window(window)

        if reset_window:
            sketch.reset_window()

        return window
