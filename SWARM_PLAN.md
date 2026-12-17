# Reo Swarm Implementation & Testing Plan

This plan decomposes Reo into **six parallel, contract-bounded workstreams** anchored on [`schemas/telemetry_window.schema.json`](schemas/telemetry_window.schema.json) and [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Workstreams

### 1. `tier0-bpf-sketches` (`bpf/`)
- **Owns:** CO-RE eBPF C programs (`reo_xdp.bpf.c`, `reo_tc_egress.bpf.c`), shared header (`reo_common.h`), `Makefile`, and bounded eBPF maps:
  - `vm_sketch_map` (`BPF_MAP_TYPE_HASH`): O(1) per-packet exponentially decayed counters, tiny HyperLogLog / capped set for `(dst_ip, dst_port)` cardinality, direct-to-IP counter, SYN/SYN-ACK/RST/ICMP failure counters, and fixed-point EWMA IAT mean & variance (**zero raw packet shipping to userspace**).
  - `vm_dst_leaky_bucket_map` (`BPF_MAP_TYPE_LRU_HASH`): Per-`(VM, Dst IP)` packet counter with lazy time decay.
  - `vm_dns_resolved_ip_map` (`BPF_MAP_TYPE_LRU_HASH`): DNS-proxy resolved IPs with TTL for O(1) DNS-to-IP correlation.
  - `vm_policy_map` (`BPF_MAP_TYPE_HASH`): 4-band graduated enforcement state (`full_egress`, `throttle_web_only`, `curated_allowlist`, `cut_and_escalate`) + hard free-tier TCP/UDP connection caps.
- **Done looks like:** Compiles cleanly with `clang -target bpf` (CO-RE BTF), passes static/verifier bounds (`< 512 B` stack, bounded loops, LRU maps), and includes userspace layout & leaky-bucket/HLL unit tests.

### 2. `tier0-poller-features` (`collector/`)
- **Owns:** 5–15 s eBPF sketch poller (with replay/simulation backend for CI), DNS-proxy & ASN reputation join (`trusted_asn_cdn_ratio` vs. `dst_reputation_bad_ratio`), cgroup `CPU%` + `interactive_io_ratio` collector, Crypto-Aegis directional stat projection (`1910.09272`), and `TelemetryWindow` JSON Schema serializer.
- **Done looks like:** Produces schema-validated ~15–20 feature `TelemetryWindow` records at `< 100 µs`/VM from mock/live eBPF sketches and replay fixtures.

### 3. `tier1-trust-and-tier2` (`engine/`)
- **Owns:**
  - **Tier 1 ("System 1") Trust Scorer (~10 µs/VM on CPU, 0 GPUs):**
    - Baseline & intent heuristics (`H_DST_IP_LEAKY_BUCKET`, `H_FREE_CONN_CAP`, `H_FREE_CPU_CAP_NET_RATIO`, `H_RAW_IP_LOW_REP_ASN`, `H_PORT_SCAN`, `H_SYN_FLOOD`, `H_STRATUM_CADENCE`, `H_PROXY_FANOUT`, `H_DNS_TUNNELING`) with `margin` tracking.
    - Shallow GBDT (30–50 trees LightGBM/XGBoost) + cold-start Isolation Forest scorer.
    - Continuous EMA Trust State $T_t = \alpha T_{t-1} + (1-\alpha) s_t$ with account priors ($T_0 = 0.50$ new free, $0.70$ verified, $0.85$ established).
    - 4-band graduated enforcement controller (`>0.7`, `0.4–0.7`, `0.2–0.4`, `<=0.2`) with mock/live eBPF & nftables policy writer.
  - **Tier 2 ("System 2") Deep Escalation (<1% of VMs):**
    - Triggered only on $T_t \le 0.2$ or rare anomaly: TLS SNI/JA4 + HDBSCAN clustering (`2109.03878`), DNS query entropy check, and mockable VM process-list snapshotter exporting confirmed gold labels.
- **Done looks like:** Benchmarks confirm Tier 1 scores $\ge 50,000$ VMs/sec per CPU core (or `< 50 µs`/VM in Python prototype), EMA degrades gracefully through all 4 bands, and Tier 2 triggers strictly on `< 1%` / $T_t \le 0.2$.

### 4. `async-jev-grader` (`auditor/`)
- **Owns:**
  - Periodic 4-stratum sampler (`40% HIGH_TRUST_ALLOWED` $T > 0.7$, `30% MID_BAND_NEAR_THRESHOLD` $0.4 < T \le 0.7$, `20% RESTRICTED_OR_CUT` $T \le 0.4$, `10% TIER2_NOVEL_CLUSTER`).
  - Anti-hijacking sanitizer (zero raw guest strings per `2610.18612`).
  - Pluggable Jev / distilled `SecJev` single-pass auditor (live API, local distilled checkpoint, and deterministic mock judge for CI).
  - Heuristic & Tier-1 Grader maintaining rolling per-rule FN miss rate, FP over-trigger rate, and MCC drift scorecards + silver-label exporter.
- **Done looks like:** Periodic audit cycle runs completely out-of-band, detects intentionally weakened/noisy heuristics via scorecard FN/FP alerts, and rejects any raw-string injection payload.

### 5. `training-leakage-distill` (`training/`)
- **Owns:**
  - Automated adjusted Leakage Score $L^*(f)$ checker (`2610.20658`).
  - Temporal + Leave-One-Abuse-Class-Out splitter + fold-local SMOTE pipeline.
  - Shallow GBDT (30–50 trees) & Isolation Forest trainer with MCC, benign-FPR, and CPU-latency promotion gates.
  - Colab GPU distillation notebook (`distill_secjev.ipynb`) for training a 0.8B–1.5B single-pass `SecJev`-style periodic auditor.
- **Done looks like:** Blocks deliberately leaked synthetic features (`L*(f) > 0.85`), evaluates on unseen-attack splits, and produces a runnable Colab distillation notebook.

### 6. `adversarial-e2e-tests` (`tests/`)
- **Owns:**
  - Synthetic VM sandbox traffic generator covering **acceptable high-trust workloads** (`npm install`, `docker pull`, `git clone`, LLM API bursts) and **malicious intents** (distributed/threshold-hugging DDoS, direct-to-IP scanning, stealth VPN/TLS cryptomining, C2 beaconing/DNS tunneling, symmetric proxy relay).
  - End-to-end closed-loop test: Tier 0 sketches → Tier 1 EMA trust & 4-band graduated enforcement → Tier 2 escalation on $T \le 0.2$ → Async Jev periodic grading flags heuristic blind spots → `training/` retrains Tier 1 & tunes thresholds → silent FN & FP measurably drop.
  - Adversarial suite: JPDH string-injection fuzzing (`2610.18612`), leaky-bucket threshold-hugging evasion, and account-prior cold-start tests.
- **Done looks like:** Full `pytest` suite passes cleanly, validating Tier 1 throughput, graduated band transitions, Tier 2 escalation rate, closed-loop grading improvement, and 0% raw-string leakage to Jev.

## Recommended Swarm Execution Order
1. **Wave 1 (Parallel):** `tier0-bpf-sketches`, `tier0-poller-features`, `tier1-trust-and-tier2`, `async-jev-grader`, `training-leakage-distill` (all coding against `schemas/telemetry_window.schema.json`).
2. **Wave 2 (Integration & Adversarial Verification):** `adversarial-e2e-tests` wires the full closed loop together and validates all invariants.
