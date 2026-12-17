# Reo Canonical Telemetry Schema

Every component in Reo (`bpf/`, `collector/`, `engine/`, `auditor/`, `training/`) communicates using the canonical `TelemetryWindow` contract defined in [`schemas/telemetry_window.schema.json`](../schemas/telemetry_window.schema.json).

## Design Rules

1. **Anti-Leakage Rule (`arXiv:2610.20658`):**
   - Identifiers (`vm_id`, `tenant_id_hash`, `window_start_ts`, `host_id`) are **envelope metadata only**—they are strictly stripped before feature matrices enter `engine/` ML models or `training/`.
   - Every numeric/categorical feature is periodically tested with the adjusted leakage score $L^*(f)$.

2. **Anti-Hijacking Rule (`arXiv:2610.18612`):**
   - **No guest-controlled raw strings** (HTTP headers, URLs, raw SNI/DNS names, banner bytes, process command lines) are permitted anywhere in the schema.
   - Where string-derived intelligence is needed (e.g., DNS DGA detection, JA4 reputation, ASN reputation), the `collector/` computes a **deterministic numeric count or closed-enum reputation bucket** before serialization.

## Feature Groups

| Group | Origin Paper | Key Fields |
| :--- | :--- | :--- |
| **Directional L3/L4 Flow Stats** | `1910.09272` (Crypto-Aegis) | `egress_pkt_len_{median,p90,std}`, `ingress_pkt_len_{median,p90,std}`, `egress_iat_ms_{median,p10,p90,cv}`, `small_pkt_ratio_egress`, `bytes_out_in_ratio`, `pkts_out_in_ratio`, `periodicity_score` |
| **Network Fan-Out & Scanning** | `2608.27511`, `2410.20244` | `unique_dst_ips`, `unique_dst_subnets_24`, `unique_dst_asns`, `unique_dst_ports`, `unique_dst_ip_port_pairs`, `dst_port_entropy`, `syn_ack_ratio`, `rst_ratio`, `icmp_unreachable_ratio`, `failed_conn_ratio`, `active_tcp_udp_conns`, `max_dst_ip_bucket_level`, `leaky_bucket_overflows` |
| **Encrypted TLS & Payload** | `2109.03878` | `tls_flow_count`, `tls_nonstandard_port_ratio`, `tls_cipher_suite_mean`, `tls_ext_count_mean`, `tls_self_signed_ratio`, `tls_app_rec_len_median`, `tls_upstream_downstream_rec_ratio`, `tls_hdbscan_cluster_state` |
| **DNS-to-IP Correlation & ASN Reputation** *(Highest-Leverage Signal)* | Operational / Anti-JPDH | `dns_query_rate`, `dns_nxdomain_ratio`, `dns_high_entropy_label_count`, `dns_preceded_conn_ratio`, `raw_ip_conn_ratio`, `trusted_asn_cdn_ratio`, `dst_reputation_bad_ratio`, `dst_known_mining_pool_hits` |
| **Out-of-Band Host Context** | `2608.27511`, `1910.09272` | `cgroup_cpu_util_mean`, `cgroup_mem_ratio`, `cpu_to_egress_kbps_ratio`, `interactive_io_ratio`, `active_long_lived_conns` |
| **Coarse Tenant Context (Auditor Only)** | Policy Grounding | `account_age_bucket`, `plan_tier`, `prior_clean_windows_bucket` (all closed enums) |
