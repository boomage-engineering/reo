# 04 — Security Hardening Checklist, Runbooks & Validation

This guide summarizes the security invariants verified across Reo's codebase ([`VULN_TRACKER.md`](../VULN_TRACKER.md): **37/37 vulnerabilities verified closed**), provides step-by-step incident runbooks modeled on real-world freejacking post-mortems ([`docs/case-studies.md`](../docs/case-studies.md)), and lists end-to-end validation commands.

---

## 1. Production Security Hardening Checklist (`37/37` Verified)

Before promoting Reo to production enforcement, verify every control below is active in your deployment:

- [x] **Anti-JPDH Zero-Raw-String Guarantee (`VULN-007`, `arXiv:2610.18612`):** `AntiJPDHSanitizer` rejects unapproved keys, prompt-injection strings, URLs/HTTP headers, and unregistered heuristic IDs, producing a frozen immutable `SanitizedAuditContext` before any Jev/SecJev inference.
- [x] **DNS CNAME Forgery, TTL Overflow & 7-Char Tunnel Hardening (`VULN-026`, `VULN-027`, `VULN-028`, `VULN-029`):** `DNSIPCorrelator` ignores unsolicited A/AAAA records, applies worst-tier classification across CNAME chains, clamps attacker TTLs (`0xFFFFFFFF` -> `max_ttl_s=3600s`) using `time.monotonic_ns()` matching `bpf_ktime_get_ns()`, enforces wire amplification caps (`<= 512 B`, `qd <= 4`, `an <= 32`), and scores aggregate `subdomain_entropy` across all non-TLD labels to catch 7-char label splitting.
- [x] **Tier 0 Fail-Closed Enforcement (`VULN-001`–`VULN-006`, `VULN-022`):**
  - Non-IPv4 (IPv6), QinQ double-VLAN, truncated L4, and IPv4 fragments (`frag_off & 0x3FFF`) fail closed (`REO_ACT_DROP`) in restricted bands (`Band >= 1`) and `table inet reo` drops IPv6 and non-TCP/UDP in Bands 2–4.
  - TCP/UDP port `53` is dropped in Bands 2–3 unless `dst_ip == vm_policy.dns_proxy_ip` (`@reo_dns_proxy`) with per-VM rate meters.
  - Paired `reo_tc_ingress` is attached on host `tap` egress so `ingress_*_ewma`, `syn_ack_cnt`, `rst_cnt`, and `icmp_unreach_cnt` remain live.
  - `last_decay_ns` tick-aligned EWMA decay prevents high-PPS clock freeze (`> 3.7 pps`).
- [x] **Zero-Pickle Model Artifacts & Safe Checkpoint Loading (`VULN-013`, `VULN-020`, `VULN-024`):** Tier 1 models export strictly as LightGBM JSON + `tier1_scorer.json` (never `.pkl`), `LocalSecJevClient` enforces `local_files_only=True, trust_remote_code=False, use_safetensors=True`, and `HostedJevHTTPClient` blocks SSRF (`localhost`, metadata IPs, HTTP redirects), bounds responses to `64 KiB`, and fails open on `NaN` or `HTTPException`.
- [x] **Bounded Memory, Cross-CPU Enforcement & Anti-Injection (`VULN-004`, `VULN-015`, `VULN-017`, `VULN-025`, `VULN-034`, `VULN-035`, `VULN-036`, `VULN-037`):** All eBPF maps use `LRU_PERCPU_HASH` / `LRU_HASH` (`4,096` VMs, `65,536` buckets/DNS IPs) plus global `vm_enforce_state_map` (`24 B`) for cross-CPU atomic conn/throttle limits without pre-drop self-lockout; Go `TrustTracker`, Python `TrustTracker`, `DNSIPCorrelator`, and `ContinuousHeuristicGrader` bound per-VM state via LRU/deque under `MemoryMax=512M`; `reo/cli.py` bounds JSONL reads and rejects `NaN`/`Infinity`; `SubprocessNftBpfBackend` strictly regex-validates `vm_id`, `nft_table`, and pin paths.
- [x] **Cross-Layer ABI Parity (`VULN-011`, `VULN-023`, `VULN-033`):** `vm_sketch` (`152 B`), `vm_policy` (`32 B`), `vm_id_to_u32` (SHA-256 lower 32 bits), `throttle_bps_limit` (bits/sec), `max_dst_ip_bucket_level` (`[0.0, 2.0]`), and the `22` `TIER1_FAST_FEATURES` are bit-exact across C (`bpf/`), Go (`daemon/`), and Python (`reo/`).

---

## 2. Operational Incident Runbooks

### Runbook A: Purpleurchin Stratum Proxy Wave
*Context: Automated free-tier cohort rotation mining via an obfuscated custom Stratum proxy IP (not on public pool blocklists).*

1. **Detection Signatures:**
   - New/unverified accounts initialize at **$T_0 = 0.50$** (Band 2 `throttle_web_only`), immediately blocking raw-IP and non-80/443 Stratum connections before the first `10 s` poll completes.
   - If the proxy runs over TLS/443 or DNS-resolved domains, **Tier 0/1 Crypto-Aegis** detects `H_STRATUM_CADENCE` (small-packet egress `< 100 B`, low `egress_iat_cv`, high `periodicity_score`) + `H_FREE_CPU_CAP_NET_RATIO` (`cgroup_cpu_util_mean >= 0.65`, near-zero `interactive_io_ratio`) + `H_RAW_IP_LOW_REP_ASN`.
   - Measured containment ([`benchmarks/REPORT.md`](../benchmarks/REPORT.md)): Band 2 in **1 window**, Band 3 in **1 window**, Band 4 (`cut_and_escalate`) in **3 windows (median, 100%)**.
2. **Operator Actions:**
   - Inspect Tier 2 `Tier2Verdict` evidence (`tls_cluster_ids`, `tls_cluster_state`, `suspicious_processes`).
   - Add confirmed shared C2/Stratum proxy IPv4s to `dst_blocklist_map` and `@reo_dst_blocklist` (blocks across all VMs immediately, even Band 1).
   - Export Tier 2 gold labels and re-run `python -m reo train --export-lgb-json` if a new TLS fingerprint emerged.

### Runbook B: Netlify Polymorphic Build Miner Wave
*Context: Thousands of disposable accounts running CPU-optimized miners (VerusCoin, TideCoin, Sugarchain) disguised inside short-burst CI/build pipelines.*

1. **Detection Signatures:**
   - Initial `git clone` / `npm install` looks normal, then transitions to sustained near-cap `cgroup_cpu_util_mean`, zero `interactive_io_ratio`, and steady low-IAT-variance periodic egress to non-CDN ASNs.
   - Measured containment: Band 2 in **1 window**, Band 3 in **2 windows**, Band 4 in **3 windows (median, 100%)**.
2. **Operator Actions:**
   - Review `HIGH_TRUST_ALLOWED` (`40%` stratum) Jev audit reports (`python -m reo audit`) for any silent false negatives blending into build windows.
   - If `H_FREE_CPU_CAP_NET_RATIO` or `H_STRATUM_CADENCE` emits `DECAYING_HEURISTIC`, export silver labels via `--export-silver`, combine with Tier 2 gold labels, and retrain Tier 1 GBDT (measured closed-loop uplift: unseen/flow-shaped attack recall **`0.2913 -> 0.9709`**).

### Runbook C: Railway Proxy Farm Wave
*Context: Low-CPU free/trial VMs acting as SOCKS/residential proxies, relaying symmetric ingress ≈ egress traffic across dozens of unrelated ASNs just below static TCP connection caps.*

1. **Detection Signatures:**
   - Low `cgroup_cpu_util_mean`, symmetric `bytes_out_in_ratio` (`0.65–1.50`) and `pkts_out_in_ratio` (`0.65–1.50`), elevated `unique_dst_asns`, and `H_PROXY_FANOUT` triggers while `active_tcp_udp_conns` stays under `256`.
   - Measured containment: Band 2 in **1 window**, Band 3 in **2 windows**, Band 4 in **4 windows (median, 100%)**.
2. **Operator Actions:**
   - Verify `reo_tc_ingress` is attached on all host `tap`/`veth` interfaces so `ingress_bytes_ewma` and `ingress_pkts_ewma` are accurate (`bytes_out_in_ratio` depends on paired ingress).
   - Check `configs/heuristics_default.json` -> `H_PROXY_FANOUT` threshold (`0.65`) and confirm `H_RAW_IP_LOW_REP_ASN` is catching direct-IP proxy hops.

### Runbook D: Legitimate Customer False-Positive Appeal
*Context: A legitimate developer or enterprise CI workload was throttled into Band 2/3 (`curated_allowlist`) or cut (`cut_and_escalate`).*

1. **Immediate Triage & Mitigation:**
   - Check the VM's `TrustState` (`T_0` prior, `T_t`, `triggered_heuristics`, `barred_patterns`) and `AuditCycleReport.heuristic_scorecards` for `NOISY_HEURISTIC` alerts.
   - Verify the customer's `tenant_context` (`plan_tier`, `account_age_bucket`, `prior_clean_windows_bucket`) is populated accurately so established paid tenants initialize at **$T_0 = 0.85$** instead of `0.50`.
   - If the workload accesses a legitimate un-listed registry, LLM API, or internal mirror on TCP/443, add its domain/ASN to [`configs/curated_allowlist.json`](../configs/curated_allowlist.json) and seed its CIDRs into `@reo_curated_allowlist` + `curated_allowlist_map` (Band 3 immediately unblocks it).
2. **Prevent Recurrence via Hard Negatives + Re-Grading:**
   - Capture the customer's sanitized `TelemetryWindow` sequence (`y=0`, `abuse_category="benign"`) as a **hard-negative** record.
   - Pass those windows as `hard_negative_windows` to `train_and_validate_tier1(..., max_hard_negative_fpr=0.02)` (or include them in `--input` for `python -m reo train`), confirming the promotion gate holds `0.000%` cut FPR before exporting the updated `tier1_gbdt.json`.
   - Run `python -m reo audit` on the updated scorer to verify `NOISY_HEURISTIC` clears and `fleet_fp_rate` returns to baseline.

---

## 3. Quick-Start Validation Commands

Run the full verification suite from the repository root after any configuration, kernel, or model change:

```bash
# From the repository root (or simply run: make test)

# 1. End-to-end showcase (Trust trajectories, Periodic Jev retrain, 6 live exploit defenses)
.venv/bin/python examples/showcase.py

# 2. Full Python unit, adversarial, ABI, and end-to-end pytest suite
.venv/bin/pytest -v

# 3. Go Tier 1 daemon race-detector & zero-alloc benchmark suite
(cd daemon && go test -race -v ./... && go test -bench=. -benchmem ./...)

# 4. Tier 0 eBPF compilation, C sketch-math tests, and <512B stack verification
(cd bpf && make all test check-stack)

# 5. Full benchmark suite (regenerates benchmarks/results.json & benchmarks/REPORT.md)
.venv/bin/python benchmarks/run_benchmarks.py

# 6. Offline CLI smoke checks
.venv/bin/python -m reo simulate --n-vms 100 --abuse-rate 0.02
.venv/bin/python -m reo audit --budget 100
.venv/bin/python -m reo train --n-samples 600
```
