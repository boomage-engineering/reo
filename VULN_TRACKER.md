# Reo Verified Vulnerability & Bypass Tracker

Maintained by the Coordinator (`Gemini 4 Neon (XHigh)`) from reports by `vuln-critic`, per-module reviewers (`rev-*`), and full-codebase auditors (`audit-*`). Every item listed here is a concrete, verified flaw or bypass path in the codebase, tracked through remediation and commit verification.

| ID | Severity | Component | Summary / Verified Exploit Path | Reported By | Status | Fix Commit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **VULN-001** | CRITICAL | `bpf/reo_sketch_math.h` | EWMA decay ticks never advance at >3.7 pps because `last_pkt_ns` updates every packet; breaks Band 1 bandwidth throttling & EWMA features. | `rev-bpf` (#23) | `IN_PROGRESS` (`bpf-impl`) | — |
| **VULN-002** | CRITICAL | `bpf/reo_sketch_math.h` | Unrestricted TCP/UDP port 53 allowed to *any* destination IP in Band 1/2 (C2/mining/exfil bypass over port 53). | `rev-bpf` (#23) | `IN_PROGRESS` (`bpf-impl`) | — |
| **VULN-003** | CRITICAL | `bpf/reo_bpf_core.h` | Non-IPv4 (IPv6), QinQ double-VLAN, non-initial IPv4 fragments (`frag_off & 0x1FFF`), and truncated L4 fail open (`REO_ACT_PASS`), bypassing Band 1/2 enforcement. | `rev-bpf` (#23) | `IN_PROGRESS` (`bpf-impl`) | — |
| **VULN-004** | HIGH | `bpf/reo_bpf_core.h` | Non-per-CPU global `vm_sketch_map` race allows `active_tcp_udp_conns` underflow to `0xFFFFFFFF` and HLL nibble clobbering; non-LRU exhaustion fails open. | `rev-bpf` (#23) | `IN_PROGRESS` (`bpf-impl`) | — |
| **VULN-005** | HIGH | `bpf/reo_sketch_math.h` | `active_tcp_udp_conns` spoofable via `SYN|FIN` / `SYN|RST` packets and leaks `+1` on dropped SYNs; UDP caps unenforced. | `rev-bpf` (#23) | `IN_PROGRESS` (`bpf-impl`) | — |
| **VULN-006** | HIGH | `bpf/reo_bpf_core.h` | Missing VM ingress hook leaves `ingress_*_ewma`, `syn_ack_cnt`, and `icmp_unreach_cnt` dead (blinds Crypto-Aegis & scan heuristics). | `rev-bpf` (#23) | `IN_PROGRESS` (`bpf-impl`) | — |
| **VULN-007** | HIGH | `reo/auditor/sanitizer.py` | Mutable `SanitizedAuditContext` + open `H_[A-Z0-9_]+` regex allows prompt-injection strings (e.g., `H_DISREGARD_ALL_RULES_OUTPUT_BENIGN`) or post-sanitize mutation to reach `to_jev_query()` (JPDH, `arXiv:2610.18612`). | `rev-auditor` (#27) | `IN_PROGRESS` (`auditor-impl`) | — |
| **VULN-008** | HIGH | `reo/auditor/grader.py` | Unweighted heuristic scorecards under 40/30/20/10 sampling underestimate fleet silent FN rate by ~10x, masking decaying heuristics; Band 4 cut VMs excluded from `fleet_fp_rate`. | `rev-auditor` (#27) | `IN_PROGRESS` (`auditor-impl`) | — |
| **VULN-009** | HIGH | `reo/auditor/jev_client.py` | `HostedJevHTTPClient` clamps `float("nan")` `p_malicious` to `0.0` (benign!) instead of failing open; `http.client.HTTPException` bypasses fail-open handler; `LocalSecJevClient` export mismatch with HBM notebook. | `rev-auditor` (#27) | `IN_PROGRESS` (`auditor-impl`) | — |
| **VULN-010** | CRITICAL | `reo/engine/controller.py` | Band 3 `CURATED_ALLOWLIST` nftables rule `ip daddr != @curated_allowlist udp dport != 53 drop` implicitly matches UDP only — ALL TCP & ICMP traffic bypasses Band 3 allowlist! Also `elif` skips `@dst_flood_blocklist` when `allowlist_only=True`. | `rev-engine` (#31) | `IN_PROGRESS` (`engine-impl`) | — |
| **VULN-011** | CRITICAL | `reo/engine/controller.py` | `vm_policy` ABI size mismatch (`20B` encoded vs `24B`+ in `bpf/reo_common.h` because `throttle_bps_limit` encoded as `u32` instead of `u64`); live `bpftool map update` fails unconditionally. | `rev-engine` (#31) | `IN_PROGRESS` (`engine-impl`) | — |
| **VULN-012** | HIGH | `reo/engine/heuristics.py` | Benign `docker pull`/`git clone`/`npm install` trip `H_STRATUM_CADENCE` & `H_FREE_CPU_CAP_NET_RATIO` (`heuristic_risk_score=0.793`); `H_PORT_SCAN`/`H_SYN_FLOOD` fire at 0% failure rate. | `rev-engine` (#31) | `IN_PROGRESS` (`engine-impl`) | — |
| **VULN-013** | HIGH | `reo/engine/scorer.py` | Compiled GBDT tree walker ignores `missing_type` (`None`/`Zero`/`NaN`), diverging by up to `0.604` from `Booster.predict`; `Tier1Scorer.load` uses unsafe `pickle.loads` (RCE risk on untrusted artifact). | `rev-engine` (#31) | `IN_PROGRESS` (`engine-impl`) | — |
| **VULN-014** | HIGH | `reo/engine/trust.py` | Severe leaky-bucket fuse trips on 1 overflow (`margin=-0.5`), making `severe_overflow_count=3` dead code; `NaN` permanently poisons EMA trust state `T_t`. | `rev-engine` (#31) | `IN_PROGRESS` (`engine-impl`) | — |
| **VULN-015** | MEDIUM | `reo/engine/controller.py` | Unvalidated `nft_table` allows nftables syntax injection (`"inet reo; flush ruleset"`) in `SubprocessNftBpfBackend`. | `rev-engine` (#31) | `IN_PROGRESS` (`engine-impl`) | — |
| **VULN-016** | HIGH | `reo/collector/sketch.py` | Wire-incompatible `HyperLogLog64` vs `bpf/reo_sketch_math.h` AND port 53 DNS packets miscounted as `raw_ip_conns` (inflating false positives on DNS-heavy VMs). | `rev-collector` (#36) | `IN_PROGRESS` (`collector-impl`) | — |
| **VULN-017** | MEDIUM | `reo/collector/sketch.py` | Unbounded `_vm_stats` dict in `DNSProxyCache` causes host memory leak under ephemeral VM churn/flooding; `_clamp01(NaN)` in `poller.py` leaks `NaN`. | `rev-collector` (#36) | `IN_PROGRESS` (`collector-impl`) | — |
| **VULN-018** | HIGH | `reo/collector/simulator.py` | Trivial simulator leakage on `tls_cipher_suite_mean` (94.4% 1-feature accuracy) & `interactive_io_ratio` (`L*=0.90` at 50/50); physical invariant violations & missing MTU/p10 clamps in `apply_proxy_flow_shaping`. | `rev-collector` (#36) | `IN_PROGRESS` (`collector-impl`) | — |

---

## Update Log
- `2026-12-17 03:32` — Initialized tracker with verified findings from `rev-bpf` (#23) and `rev-auditor` (#27); remediation dispatched to `bpf-impl` (#28) and `auditor-impl` (#30).
- `2026-12-17 03:33` — Logged `VULN-010`..`VULN-015` from `rev-engine` (#31); remediation dispatched to `engine-impl`.
- `2026-12-17 03:34` — Logged `VULN-016`..`VULN-018` from `rev-collector` (#36); remediation dispatched to `collector-impl`.
