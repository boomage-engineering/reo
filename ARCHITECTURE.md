# Reo System Architecture

*(See [docs/CONTEXT.md](docs/CONTEXT.md) for the operational origin story, baseline defenses, and Malicious vs. Acceptable VM Intent taxonomy.)*

## 1. Core Architectural Thesis: Cheap Trust Scoring Without Per-Packet ML

The mistake that makes ML expensive in cloud network security is running inference **per packet** or putting **deep learning / LLMs** inline on raw traffic. Reo avoids both by combining a **3-tier System 0 / System 1 / System 2 enforcement pipeline** with an **orthogonal, periodic Async Jev Grader**:

1. **Tier 0 — In-Kernel Feature Sketches (`bpf/`, Nanoseconds, Zero Packet Shipping):**
   - Never ship raw packets to userspace. Maintain a compact per-VM feature sketch struct in an eBPF map updated in $O(1)$ per packet/flow using **exponentially decayed counters**, a tiny HyperLogLog / capped set for `(dst_ip, dst_port)` cardinality, a per-`(VM, Dst IP)` leaky bucket, and a DNS-proxy resolved-IP map (`arXiv:2608.27511` meta-security: CO-RE BTF, `< 512 B` stack, bounded `LRU` maps, ~2.4% median CPU overhead).
2. **Tier 1 — "System 1" Trust Scorer (`engine/`, ~10 µs on CPU, Zero GPUs):**
   - A lightweight daemon polls each active VM's eBPF sketch every **5–15 seconds** and scores a ~15–20 feature vector via heuristics + a **shallow GBDT (30–50 trees)** or **Isolation Forest** (cold start). One CPU core scores **50,000–100,000 VMs/sec**.
   - Maintains a continuous **Trust Value** $T_t \in [0, 1]$ via an Exponential Moving Average (EMA) initialized from account priors $T_0$, driving **4-band graduated enforcement** (dynamic eBPF/nftables) rather than brittle binary bans.
3. **Tier 2 — "System 2" Deep Inspection Escalation (`collector/` + `engine/`, <1% of VMs):**
   - Triggered **only** when $T_t \le 0.2$ or on extreme anomalies: performs deep TLS SNI/JA4 + **HDBSCAN clustering** (`arXiv:2109.03878`), DNS query entropy analysis, and VM process-list snapshotting. Confirmed cases become ground-truth labels to retrain Tier 1.
4. **Periodic Async Jev Grader (`auditor/`, Out-of-Band — Never in the Hot Path):**
   - Periodically samples sanitized Tier 0 sketches + Tier 1 trust scores across all trust bands (especially $T > 0.7$ "allowed" VMs) and runs a **Jev / distilled SecJev single-pass decision model** (`arXiv:2610.01079`, `2610.03073`) to confirm usage is genuinely non-malicious and **continuously grade Tier 1 heuristics & GBDT** (measuring silent FN miss rate, FP over-trigger rate, and drift).
   - Strictly strips all guest-controlled raw strings before Jev to prevent **Program Decision Hijacking** (`arXiv:2610.18612`).
5. **Anti-Leakage & Honest Evaluation (`training/`):**
   - Enforces the normalized leakage score $L^*(f)$, temporal + unseen-attack holdouts, fold-local SMOTE, and MCC/FPR promotion gates (`arXiv:2610.20658`) before any Tier 1 model or heuristic update ships.

---

## 2. System Diagram

```mermaid
flowchart TB
    subgraph Guest["Multi-Tenant VM Sandboxes (Untrusted)"]
        VM1["VM / MicroVM 1"]
        VM2["VM / MicroVM N"]
    end

    subgraph Tier0["TIER 0: In-Kernel Feature Sketches — eBPF / Conntrack (bpf/, ns)"]
        HOOK["Host tap/veth XDP Ingress & tc/cgroup_skb Egress"]
        SKETCH["Per-VM Feature Sketch Map (O(1) per pkt)\n• Exp-decayed egress/ingress bytes & pkts\n• Tiny HLL / capped set: unique (dst_ip, dst_port)\n• Direct-to-IP ratio (vs. DNS-proxy LRU map)\n• SYN / SYN-ACK / RST failure counters\n• Running IAT mean & variance (EWMA/Welford)\n• Per-(VM, Dst IP) leaky bucket + conn caps"]
        ENF["Graduated Policy Map (eBPF / nftables)\n• Band 1 (T > 0.7): Full egress\n• Band 2 (0.4 < T <= 0.7): Throttle + 80/443 only + no raw IP\n• Band 3 (0.2 < T <= 0.4): Curated allowlist only\n• Band 4 (T <= 0.2): Cut egress + trigger Tier 2"]
        HOOK --> SKETCH
        HOOK --> ENF
    end

    subgraph Tier1["TIER 1: System 1 Trust Scorer (engine/, ~10 us CPU, 0 GPUs)"]
        POLL["5–15s Sketch Poller + Cgroup CPU% & Interactive I/O"]
        HEUR["Baseline & Intent Heuristics (H1..Hk)\n(leaky bucket, free conn cap, raw-IP/ASN, stratum)"]
        GBDT["Shallow GBDT (30–50 trees) / Isolation Forest\n(Leakage-checked ~15–20 feature vector)"]
        EMA["Continuous Trust State (EMA)\nT_t = alpha * T_{t-1} + (1 - alpha) * s_t\n(T_0 from account priors: 0.50 free / 0.85 est.)"]
        POLL --> HEUR --> EMA
        POLL --> GBDT --> EMA
        EMA -->|"Update Band Policy"| ENF
    end

    subgraph Tier2["TIER 2: System 2 Deep Escalation (<1% of VMs)"]
        DEEP["Triggered only when T_t <= 0.2 or rare anomaly\n• TLS SNI / JA4 + HDBSCAN clustering (2109.03878)\n• DNS query entropy inspection\n• VM process-list snapshot\n• Confirmed cases -> Gold labels for Tier 1"]
        EMA -->|"T_t <= 0.2"| DEEP
    end

    subgraph AsyncJev["ASYNC AUDIT & HEURISTIC GRADER (auditor/, Periodic & Out-of-Band)"]
        SAMP["Periodic Stratified Sampler\n• 40% High-Trust Allowed (T > 0.7 -> silent FN check)\n• 30% Mid-Band / Near-Threshold (0.4–0.7)\n• 20% Restricted / Cut (T <= 0.4 -> FP check)\n• 10% Tier 2 / Novel TLS Clusters"]
        SAN["Zero-Raw-String Sanitizer (Anti-JPDH, 2610.18612)"]
        JEV["Jev / Distilled SecJev Auditor\n(Single-pass: p_malicious, abuse_class, confidence)"]
        GRADE["Heuristic & Model Grader\n(Per-rule FN miss rate, FP rate, MCC drift)"]
        POLL -.->|"Sampled Sketches"| SAMP
        EMA -.->|"Trust T_t & Rule Hits"| SAMP
        DEEP -.->|"Cluster / Deep Context"| SAMP
        SAMP --> SAN --> JEV --> GRADE
    end

    subgraph Offline["OFFLINE CALIBRATION & TRAINING (training/)"]
        LEAK["Leakage Gate L*(f) + Temporal & Unseen-Attack Holdouts\n(2610.20658, Fold-Local SMOTE, MCC/FPR Gates)"]
        RETRAIN["Retrain Tier 1 GBDT/IF • Tune Heuristics • Distill SecJev"]
        DEEP -->|"Confirmed Gold Labels"| LEAK
        GRADE -->|"Audited Silver Labels"| LEAK
        LEAK --> RETRAIN
        RETRAIN -.->|"Promote Validated Models & Cutoffs"| GBDT
        RETRAIN -.->|"Tune Thresholds"| HEUR
        RETRAIN -.->|"Distilled 0.8B–1.5B Checkpoint"| JEV
    end

    VM1 --> HOOK
    VM2 --> HOOK
```

---

## 3. Component Specifications

### 3.1 Tier 0: In-Kernel Feature Sketches (`bpf/`)
Grounded in `arXiv:2608.27511` and `arXiv:2410.20244`.

- **Zero Packet Shipping:** Unlike packet-capture IDS designs, Tier 0 does **not** stream raw packets to userspace. Every packet updates a fixed-size per-VM sketch struct (`struct vm_sketch`) in $O(1)$ using **exponentially decayed fixed-point counters** (`val = (val >> k) + delta` scaled by elapsed time):
  - Egress/ingress bytes & packets (plus small-packet counter $< 100$ B for Crypto-Aegis `1910.09272`)
  - Unique `(dst_ip, dst_port)` cardinality via a tiny **HyperLogLog** register array (e.g., 64 × 4-bit = 32 bytes) or fixed capped set
  - **Direct-to-IP counter:** O(1) lookup in `vm_dns_resolved_ip_map` (`BPF_MAP_TYPE_LRU_HASH`, populated by the sandbox DNS proxy with TTL); misses increment `raw_ip_conns`
  - **TCP handshake & failure counters:** `syn_cnt`, `syn_ack_cnt`, `rst_cnt`, `icmp_unreach_cnt`
  - **Running IAT mean & variance:** Fixed-point EWMA mean and EWMA squared-deviation of inter-packet times (catches rigid mining/beaconing cadence vs. bursty human/agent timing)
  - **Per-`(VM, Dst IP)` leaky bucket (`vm_dst_leaky_bucket_map`, `LRU_HASH`):** Tracks packets from a VM to each target IP with lazy time decay; overshooting threshold increments `leaky_bucket_overflows` and triggers immediate target-specific blocking
  - **Hard TCP/UDP connection cap** enforced per tier in `vm_policy_map`
- **Meta-Security & Portability (`2608.27511`):**
  - CO-RE BTF, `< 512 B` stack, bounded loops only, `LRU` eviction on all dynamic maps (prevents malicious VMs from exhausting host map memory), and XDP native → generic `skb`/`tc` fallback.

### 3.2 Tier 1: "System 1" Trust Scorer & Graduated Enforcement (`engine/` + `collector/`)
Grounded in `arXiv:1910.09272`, `arXiv:2610.20658`, and `arXiv:2410.20244`.

- **5–15 s Polling Daemon (`collector/`):** Reads `vm_sketch` per active VM every 5–15 s, fuses host cgroup `CPU%` + **interactive session activity** (`interactive_io_ratio`) + offline ASN reputation table (`trusted_asn_cdn_ratio` vs. `dst_reputation_bad_ratio`), and emits a canonical ~15–20 feature [`TelemetryWindow`](schemas/telemetry_window.schema.json).
- **Ultra-Cheap Scoring (`engine/`, ~10 µs/VM on CPU, 0 GPUs):**
  - **Heuristics Bank (`H1..Hk`):** Preserves proven operational controls (`H_DST_IP_LEAKY_BUCKET`, `H_FREE_CONN_CAP`, `H_FREE_CPU_CAP_NET_RATIO`) alongside intent heuristics (`H_RAW_IP_LOW_REP_ASN`, `H_PORT_SCAN`, `H_SYN_FLOOD`, `H_STRATUM_CADENCE`, `H_PROXY_FANOUT`, `H_DNS_TUNNELING`), recording each rule's distance-to-threshold (`margin`).
  - **Model Progression:**
    - *Cold start (no abuse labels):* Weighted linear scorer + **Isolation Forest** trained on verified-normal sandbox baselines.
    - *Labeled regime:* Shallow **GBDT (LightGBM / XGBoost, 30–50 trees)** trained strictly on leakage-audited features (`L*(f) < 0.85`). One CPU core scores **50,000–100,000 VMs/sec**.
- **Continuous Trust State (EMA):**
  $$T_t = \alpha \cdot T_{t-1} + (1 - \alpha) \cdot s_t$$
  where $s_t \in [0, 1]$ is the instantaneous window trust score (`1 - p_abuse`) and $T_0$ is initialized from **account-level priors**:
  - New anonymous/free account: $T_0 = 0.50$ (cautious)
  - Verified email/card or short clean history: $T_0 = 0.70$
  - Established paid account with clean history: $T_0 = 0.85$
- **Graduated Enforcement (Dynamic eBPF / nftables Policies):**

| Trust Band | Enforcement Policy (`enforcement_band`) | Effect on Legitimate Users (FP Blast Radius) |
| :--- | :--- | :--- |
| **$T_t > 0.7$** | `full_egress` | Zero impact; full normal internet egress. |
| **$0.4 < T_t \le 0.7$** | `throttle_web_only` | Throttle bandwidth, block non-80/443 ports, block direct-to-IP connections. Standard web/package traffic still works. |
| **$0.2 < T_t \le 0.4$** | `curated_allowlist` | Restrict egress strictly to curated allowlist (PyPI, npm, GitHub, Docker Hub, major LLM/cloud APIs). |
| **$T_t \le 0.2$** | `cut_and_escalate` | Cut egress immediately and trigger **Tier 2** deep inspection. |

### 3.3 Tier 2: "System 2" Deep Inspection Escalation (`< 1%` of VMs)
Grounded in `arXiv:2109.03878` (Unsupervised Malicious TLS Clustering).

Only invoked when $T_t \le 0.2$ (or on a severe anomaly flag), keeping heavy compute strictly under 1% of fleet traffic:
- **TLS SNI / JA4 & Unsupervised HDBSCAN Clustering (`2109.03878`):** Reassembles TLS handshake + encrypted payload metadata for the escalated VM, normalizes features (z-score numerical + TF-weighted categorical), and matches against known benign/malicious HDBSCAN clusters (`~0.032%` FDR) or flags novel outlier clusters.
- **DNS Query Entropy & Tunneling Analysis:** Inspects recent DNS resolver logs for the VM (subdomain entropy, TXT/NULL record abuse, NXDOMAIN bursts).
- **Out-of-Band VM Process Snapshot:** Captures the running process tree / binary hashes (or VMI/cgroup exec telemetry) to confirm malicious intent (e.g., `xmrig`, `masscan`, SOCKS relay).
- **Ground-Truth Feedback:** Confirmed Tier 2 outcomes feed directly into `training/` as **gold labels** to retrain Tier 1's shallow GBDT.

### 3.4 Periodic Async Jev Auditor & Continuous Heuristic Grader (`auditor/`)
Grounded in `arXiv:2610.01079` (Jev-IDS), `arXiv:2610.03073` (SecJev), and `arXiv:2610.18612` (JPDH).

**Explicitly NOT inline.** Runs periodically (e.g., every 5 minutes) on a small, budget-capped stratified sample of Tier 0 sketches + Tier 1 trust states:
- **4-Stratum Sampler:**
  - `40% HIGH_TRUST_ALLOWED` ($T_t > 0.7$): Confirms allowed usage is truly non-malicious; measures **silent False Negative rate** (abuse slipping past Tier 0/1).
  - `30% MID_BAND_NEAR_THRESHOLD` ($0.4 < T_t \le 0.7$ or small heuristic margin): Catches threshold-hugging evasion.
  - `20% RESTRICTED_OR_CUT` ($T_t \le 0.4$): Measures **False Positive rate** on noisy legitimate dev workloads (`npm install`, `docker pull`, CI).
  - `10% TIER2_NOVEL_CLUSTER`: Audits novel HDBSCAN TLS clusters and Tier 2 escalations.
- **Anti-Hijacking Sanitizer (`2610.18612`):** Passes **only quantized sketch metrics, trust trajectory, and closed-enum tenant buckets**—zero raw guest strings (no URLs, HTTP headers, raw DNS/SNI, or raw cmdlines).
- **Jev / Distilled SecJev Single-Pass Auditor:** Returns typed `{is_malicious_prob, abuse_category, confidence_tier}` without prose generation. Starts with hosted Jev / teacher API on small samples and distills into a self-hosted **0.8B–1.5B `SecJev`-style** checkpoint (`2610.03073`) via `training/`.
- **Continuous Heuristic & Tier-1 Grader:** Maintains live per-heuristic and per-model scorecards (FN miss rate, FP over-trigger rate, MCC drift, band-transition stability) and exports high-confidence audited windows as silver labels for Tier 1 retraining.

### 3.5 Offline Calibration, Anti-Leakage & Distillation (`training/`)
Grounded in `arXiv:2610.20658` and `arXiv:2610.03073`.

- **Automated Leakage Gate $L^*(f)$:** Computes majority-adjusted single-feature leakage on every candidate feature before fitting Tier 1 models; rejects identifier/collection artifacts ($L^*(f) > 0.85$).
- **Mandatory Evaluation Splits:** Temporal holdout + leave-one-abuse-class-out (unseen attack) + hard-negative benign dev suite (`npm`/`docker`/`git`/LLM APIs), with fold-local SMOTE only when class imbalance $< 10\%$.
- **Promotion Gates:** MCC, per-class attack recall, benign FPR $\le 0.5\%$ (Band 2/3) and $\le 0.05\%$ (Band 4 cut), and Tier 1 CPU latency $\le 50\text{ }\mu\text{s}$/VM.

---

## 4. Paper Traceability Matrix

| Paper | Core Mechanism Adopted in Reo | Target Module(s) |
| :--- | :--- | :--- |
| **`2608.27511`** (eBPF SLR, 2026) | O(1) in-kernel eBPF sketches + userspace ML (~2.4% median CPU); CO-RE BTF; bounded `LRU` maps against map-exhaustion DoS | `bpf/`, `collector/` |
| **`2410.20244`** (SmartX, 2024) | Closed-loop eBPF/XDP capture & dynamic enforcement map updates (`hw`/`native`/`skb` fallback) | `bpf/`, `engine/` |
| **`1910.09272`** (Crypto-Aegis, 2019) | Directional egress/ingress packet-size & IAT variance sketches detect cryptojacking even inside TLS/VPN tunnels | `bpf/`, `collector/`, `engine/` |
| **`2109.03878`** (Malicious TLS, 2021) | Tier 2 port-agnostic TLS handshake/payload features + unsupervised HDBSCAN clustering (`0.032%` FDR) for novel encrypted families | `engine/` (Tier 2) |
| **`2610.20658`** (Cryptojacking ML Eval, 2026) | Adjusted leakage score $L^*(f)$, strip identifier artifacts, unseen-attack holdouts, fold-local SMOTE, MCC + attack precision/recall | `training/`, `auditor/` |
| **Hara & Sasabe (2024)** (*Computer Networks*) | Integer Decision Trees cut inference latency to 1.6% vs. 15.3% for quantized NNs; validates shallow Tier 1 GBDT/DTs and optional future in-kernel eBPF DT compilation | `engine/`, `bpf/` |
| **`2009.01122`** (Novo & Morla, 2020) | Protocol-feasible proxy-based C2 flow shaping (flow lengthening/padding) + iterative adversarial hardening loop instead of static detectors | `tests/`, `training/` |
| **`2610.01079` / `2610.03073` / `2610.18612`** (Jev / SecJev / JPDH, 2026) | Periodic out-of-band single-pass Jev auditor to grade heuristics & confirm benign traffic; distilled 0.8B–1.5B checkpoint; zero-raw-string anti-hijacking sanitizer | `auditor/`, `training/` |

---

## 5. Non-Negotiable Invariants

1. **Zero Per-Packet Userspace Shipping:** Tier 0 aggregates in-kernel in $O(1)$ per packet; userspace polls sketches every 5–15 s.
2. **Zero GPUs in the Real-Time Path:** Tier 1 runs strictly on CPU (`~10 µs`/VM via shallow GBDT / Isolation Forest / heuristics).
3. **Graceful Graduated Degradation:** False positives hit throttling or curated allowlists first—never an immediate silent VM kill unless $T_t \le 0.2$ or a hard DoS safety fuse trips.
4. **Fail-Open on Jev Auditor:** If `auditor/` is unavailable, Tier 0/1/2 enforcement continues completely unaffected.
5. **Zero Guest Strings in Jev Context:** Strict schema validation guarantees no attacker-controlled strings enter `auditor/` (`2610.18612`).
6. **No Unchecked Promotion:** Every Tier 1 model or heuristic update must pass `L*(f)` leakage checks and unseen-attack holdouts (`2610.20658`).
