# Reo End-to-End Benchmark Report

*Generated: `2026-12-17T11:41:09.677620+00:00` (Total runtime: `31.91s`)*

---

## 1. Tier 1 CPU Throughput & Latency

Measured on CPU (single-VM `N=2000`, batch size `500`).

### 1.1 Python `Tier1Scorer` (`reo/engine/scorer.py`)

| Scorer Mode / Path | Mode | p50 (µs/VM) | p95 (µs/VM) | p99 (µs/VM) | Throughput (VMs/sec/core, p50) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `heuristic_only` (end-to-end) | Single-VM | 13.77 | 14.12 | 15.75 | 72,642.7 |
| `heuristic_only` (batch) | Batch | 14.03 | 20.84 | 21.71 | 71,263.1 |
| `cold_start` IsolationForest (end-to-end) | Single-VM | 2739.48 | 3302.16 | 3469.58 | 365.0 |
| `cold_start` IsolationForest (batch) | Batch | 24.10 | 29.25 | 29.30 | 41,496.3 |
| `gbdt` 40-tree compiled walker (end-to-end + heuristics) | Single-VM | 28.98 | 35.43 | 46.72 | 34,512.5 |
| `gbdt` 40-tree compiled walker (model-only) | Single-VM | 12.43 | 15.77 | 20.18 | 80,431.1 |
| `gbdt` raw LightGBM `booster.predict` (model-only) | Single-VM | 27.18 | 9351.97 | 18669.31 | 36,790.4 |
| `gbdt` `Tier1Scorer.score_batch` (end-to-end) | Batch | 28.70 | 34.84 | 37.10 | 34,844.8 |
| `gbdt` raw LightGBM `booster.predict` (batch) | Batch | 16.00 | 19.82 | 26.48 | 62,507.7 |

- **Compiled walker vs. raw LightGBM parity:** `|p_compiled - p_raw| = 0.00e+00`
- **Compiled single-VM speedup vs. raw LightGBM C-FFI (p50):** `2.19x`

### 1.2 Go Tier 1 Daemon (`daemon/`)

Command: `PATH="/home/amit/.local/bin:$PATH" go test -bench=. -benchmem ./...`

| Benchmark | Iterations | ns/op | µs/VM | Throughput (VMs/sec/core) | B/op | allocs/op |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BenchmarkGBDT50TreesOnly-24` | 3,905,209 | 306.7 | 0.307 | 3,260,515 | 0 | 0 |
| `BenchmarkScoreVM_GBDT50Trees-24` | 2,458,047 | 489.4 | 0.489 | 2,043,318 | 0 | 0 |

---

## 2. Case-Study Time-to-Contain & Benign FPR

Simulated `25` VM trajectories per scenario (`24` windows × 10 s = 240 s) using `Tier1Scorer(mode="gbdt")`, asymmetric EMA (`alpha_down=0.50`, `alpha_up=0.90`), and account priors (`T_0 = 0.50` free, `0.85` pro).

### 2.1 Malicious Case-Study Containment Trajectories

| Case Study / Scenario | `throttle_web_only` (`T <= 0.7`) Median Win (Rate) | `curated_allowlist` (`T <= 0.4`) Median Win (Rate) | `cut_and_escalate` (`T <= 0.2`) Median Win (Rate) | Tier 2 Confirmed | Mean Final `T_t` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Purpleurchin Stratum Proxy | 1 w (100%) | 1 w (100%) | 3 w (100%) | 92% | 0.064 |
| Netlify Build Miner | 1 w (100%) | 2 w (100%) | 3 w (100%) | 92% | 0.070 |
| Railway Proxy Farm | 1 w (100%) | 2 w (100%) | 4 w (100%) | 100% | 0.131 |
| Raw-IP Scanner | 1 w (100%) | 1 w (100%) | 3 w (100%) | 100% | 0.039 |
| Distributed Threshold-Hugging DDoS | 1 w (100%) | 2 w (100%) | 3 w (100%) | 96% | 0.087 |
| Single-Target DDoS (Safety Fuse) | 1 w (100%) | 1 w (100%) | 2 w (100%) | 100% | 0.021 |
| C2 Beacon + DNS Tunnel | 1 w (100%) | 1 w (100%) | 3 w (100%) | 96% | 0.077 |

### 2.2 Hard-Negative Benign Developer Workloads (False Positive Rate)

| Workload (Account Tier) | Windows | `full_egress` | `throttle_web_only` FPR | `curated_allowlist` FPR | `cut_and_escalate` FPR | Mean Final `T_t` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| npm install (free) | 600 | 94.00% | 6.000% | 0.000% | 0.000% | 0.965 |
| npm install (pro) | 600 | 100.00% | 0.000% | 0.000% | 0.000% | 0.980 |
| docker pull (free) | 600 | 95.33% | 4.667% | 0.000% | 0.000% | 0.966 |
| docker pull (pro) | 600 | 100.00% | 0.000% | 0.000% | 0.000% | 0.981 |
| git clone / CI build (free) | 600 | 94.00% | 6.000% | 0.000% | 0.000% | 0.965 |
| git clone / CI build (pro) | 600 | 100.00% | 0.000% | 0.000% | 0.000% | 0.979 |
| LLM API dev (free) | 600 | 92.67% | 7.333% | 0.000% | 0.000% | 0.964 |
| LLM API dev (pro) | 600 | 100.00% | 0.000% | 0.000% | 0.000% | 0.978 |
| Paid scraper (pro) | 600 | 99.83% | 0.167% | 0.000% | 0.000% | 0.955 |

### 2.3 Aggregate Benign FPR & Fleet Tier 2 Escalation Rate

- **Hard-Negative Aggregate (5,400 windows, incl. `T_0=0.50` free-tier warm-up ramp):** `full_egress=97.315%`, `throttle_web_only` FPR=`2.6852%`, `curated_allowlist` FPR=`0.0000%`, `cut_and_escalate` FPR=`0.0000%`
- **Steady-State Benign FPR (after initial 5-window `T_0=0.50` asymmetric-EMA ramp, `4,275` windows):** `throttle_web_only`=`0.0000%`, `curated_allowlist`=`0.0000%`, `cut_and_escalate`=`0.0000%`
- **Realistic Fleet Mix (400 VMs, 1.0% abuse rate, 8,000 windows):** Benign `cut_and_escalate` FPR=`0.000%`; Unique Tier 2 Escalation Events=`0.0500%` of windows (`0.900%` cut-state windows; `< 1.0%` target met)
- **High-Abuse Stress Fleet (200 VMs, 15.0% abuse rate, 4,000 windows):** Benign `cut_and_escalate` FPR=`0.000%`; Unique Tier 2 Escalation Events=`0.7500%` of windows (`13.550%` cut-state windows)

---

## 3. Closed-Loop Periodic Jev Grading & Retraining

Scenario: Initial Tier 1 is deployed in cold-start (`IsolationForest` on benign baselines + drifted heuristic thresholds) facing a live fleet with established account priors (`T_0=0.70/0.85`), `proxy_relay`, `cryptojacking`, and protocol-feasible flow shaping (`arXiv:2009.01122`). `ContinuousHeuristicGrader` audits stratified samples (`40/30/20/10`), catches silent FNs in `HIGH_TRUST_ALLOWED`, and exports high-confidence silver labels directly into `train_and_validate_tier1`.

- **Silver labels exported by Jev:** `739` (`199` malicious, `540` benign)
- **Anti-leakage gate (`L*(f) <= 0.85`):** `passed=True` (max `L*(f) = 0.8140`)
- **Promotion gate (`train_and_validate_tier1`):** `promoted=True` (gate failures: `[]`)

| Metric (Held-Out Future Wave) | Before Jev Retraining | After Jev Retraining | Delta |
| :--- | ---: | ---: | ---: |
| MCC (Primary Imbalanced Metric) | 0.7490 | 0.9875 | +0.2385 |
| Overall Attack Recall | 0.6150 | 0.9850 | +0.3700 |
| Unseen + Flow-Shaped Attack Recall | 0.2913 | 0.9709 | +0.6796 |
| Benign FPR | 0.00% | 0.13% | +0.13 pp |
| Jev Audited Fleet Silent FN Rate (`HIGH_TRUST_ALLOWED`) | 0.00% | 0.00% | +0.00 pp |
| Jev Audited Near-Threshold Leakage Rate | 65.67% | 59.09% | -6.58 pp |

### 3.1 Leave-One-Abuse-Class-Out (Unseen Attack Validation)

| Held-Out Abuse Class | Train / Test | Fold-Local SMOTE | GBDT MCC | GBDT Recall | Benign FPR | IF MCC |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| `c2_beacon` | 543 / 196 | No | 0.9642 | 0.9412 | 0.0000 | 0.9658 |
| `cryptojacking` | 550 / 189 | No | 1.0000 | 1.0000 | 0.0000 | 0.9589 |
| `ddos_flood` | 518 / 221 | No | 0.8496 | 0.7797 | 0.0000 | 0.9774 |
| `proxy_relay` | 561 / 178 | No | 1.0000 | 1.0000 | 0.0000 | 0.9370 |
| `scanning` | 514 / 225 | No | 1.0000 | 1.0000 | 0.0000 | 0.9784 |

---

## 4. Tier 0 eBPF Stack & Memory Footprint Summary

- **`reo_xdp.bpf.o` max stack offset:** `272 bytes` (eBPF verifier limit: `512 bytes`)
- **`reo_tc_egress.bpf.o` max stack offset:** `280 bytes` (eBPF verifier limit: `512 bytes`)
- **`sizeof(struct vm_sketch)`:** `152 bytes` (`sizeof(struct vm_policy)`: `32 bytes`; zero implicit padding; `32 bytes` for 64×4-bit HLL registers)
- **Bounded LRU Map Capacities:** `REO_MAX_VMS=4096`, `REO_MAX_LEAKY_BUCKETS=65536`, `REO_MAX_DNS_IPS=65536`, `REO_MAX_ALLOWLIST_IPS=4096`, `REO_MAX_BLOCKLIST_IPS=16384`

```text
=== Stack & section check: reo_xdp.bpf.o ===
reo_xdp.bpf.o max stack offset: 272 bytes (limit: 512)
=== Stack & section check: reo_tc_egress.bpf.o ===
reo_tc_egress.bpf.o max stack offset: 280 bytes (limit: 512)
```

```text
./test_sketch_math
[PASS] test_struct_layout_and_abi (vm_sketch=152B, vm_policy=32B)
[PASS] test_hll_cardinality_accuracy (est1=1, est25=24, est200=182, est1500=1364)
[PASS] test_leaky_bucket_overflow_and_decay
[PASS] test_ewma_steady_state_high_pps (100pps/100KBps -> est=96333 B/s, 96 pps)
[PASS] test_ewma_iat_variance_and_decay (stratum_var=4551678 vs dev_var=12426231649349)
[PASS] test_ingress_icmp_and_conn_lifecycle
[PASS] test_four_band_policy_and_security_fixes
[PASS] test_packet_parser_fragments_and_non_ipv4
ALL BPF SKETCH MATH TESTS PASSED.
```
