# Reo

**Reo** is a low-cost, research-grounded network abuse detection, continuous trust-scoring, and periodic heuristic-grading system for multi-tenant, general-access VM sandboxes.

> **Origin & Problem Context:** See [docs/CONTEXT.md](docs/CONTEXT.md) for the operational motivation—preserving proven baseline controls (free-tier CPU caps, per-`(VM, Dst IP)` leaky-bucket packet counters, hard TCP/UDP connection caps), tying usage patterns to **malicious vs. acceptable intent** (with **DNS-to-IP correlation + Destination ASN reputation** as the highest-leverage signal), and solving the core cost problem: **how to compute a calibrated Trust Value super cheaply**.

## How Reo Works

Reo avoids per-packet ML and inline deep learning by combining a **3-tier System 0 / System 1 / System 2 pipeline** with an **out-of-band Periodic Jev Grader**:

1. **Tier 0 — In-Kernel Feature Sketches (`bpf/`, Nanoseconds):** Maintains a compact per-VM sketch struct in an eBPF map updated in $O(1)$ per packet using exponentially decayed counters, a tiny HLL/capped set for unique `(dst_ip, dst_port)`, direct-to-IP tracking against a DNS-proxy map, TCP failure counters, running IAT mean/variance, and per-`(VM, Dst IP)` leaky buckets—**zero raw packet shipping to userspace**.
2. **Tier 1 — "System 1" Trust Scorer (`collector/` + `engine/`, ~10 µs CPU, Zero GPUs):** Polls each active VM's eBPF sketch every 5–15 s, scores ~15–20 features via heuristics + a shallow GBDT (30–50 trees) or Isolation Forest (~50k–100k VMs/sec per CPU core), and updates an EMA **Trust Value** $T_t = \alpha T_{t-1} + (1-\alpha) s_t$ initialized from account priors ($T_0 = 0.5$ free / $0.85$ established). Drives **4-band graduated enforcement** (`T > 0.7` full egress → `0.4–0.7` throttle + 80/443 + no raw IP → `0.2–0.4` curated allowlist → `T <= 0.2` cut egress & escalate).
3. **Tier 2 — "System 2" Deep Escalation (`< 1%` of VMs):** Triggered only when $T_t \le 0.2$ or on rare anomalies: inspects TLS SNI/JA4 + HDBSCAN clusters (`arXiv:2109.03878`), DNS query entropy, and VM process lists, feeding confirmed cases back as gold labels to retrain Tier 1.
4. **Periodic Async Jev Grader (`auditor/`, Out-of-Band):** Periodically samples sanitized Tier 0 sketches across all trust bands (especially $T > 0.7$ allowed VMs) using a Jev / distilled `SecJev` single-pass model to confirm non-maliciousness and **continuously grade Tier 1 heuristics and GBDT** (tracking silent FN miss rates, FP rates, and drift).
5. **Anti-Leakage Calibration & Distillation (`training/`):** Enforces the adjusted leakage score $L^*(f)$, temporal + unseen-attack holdouts, fold-local SMOTE, and MCC/FPR promotion gates (`arXiv:2610.20658`).

## Repository Layout

```text
reo/
├── adoption-guide/                  # Illustrated 5-part production adoption & rollout playbook (+ PNG/SVG)
├── ARCHITECTURE.md                  # Full Tier 0/1/2 + Async Jev Grader architecture & invariants
├── VULN_TRACKER.md                  # Live ledger of 37/37 verified vulnerabilities closed across audits
├── SWARM_PLAN.md                    # Parallel workstreams, module contracts, and test strategy
├── docs/
│   ├── CONTEXT.md                   # Origin story, baseline heuristics, intent taxonomy & cost thesis
│   ├── case-studies.md              # Industry post-mortems (Purpleurchin, Netlify, GitHub, Railway)
│   ├── papers.md                    # Paper-by-paper synthesis and traceability matrix
│   ├── telemetry-schema.md          # Feature dictionary & anti-hijacking sanitization rules
│   └── evaluation-protocol.md       # Leakage score L*(f), holdout splits, and grading KPIs
├── schemas/
│   └── telemetry_window.schema.json # Canonical cross-module sketch, trust-state & audit contract
├── bpf/                             # Tier 0: CO-RE eBPF sketches (152B), global enforce state (24B), leaky buckets
├── daemon/                          # Production Go Tier 1 daemon (0.489 us/VM, >2M VMs/s/core, 0 allocs/op)
├── configs/                         # Curated allowlist, heuristic thresholds, and trust band JSON configs
├── deploy/                          # Hardened nftables 4-band template and systemd unit
├── reo/                             # Python runtime: collector, dns_proxy, engine, auditor, training, config, cli
├── benchmarks/                      # Reproducible latency, case-study containment, and closed-loop reports
├── examples/
│   └── showcase.py                  # Runnable end-to-end Tier 0-2, Jev grading & vuln-defense showcase
└── tests/                           # 187+ unit, adversarial (JPDH/Novo-Morla/leakage), and closed-loop E2E tests
```

## Research Lineage

- **eBPF Architecture & Meta-Security:** [arXiv:2608.27511](https://arxiv.org/abs/2608.27511) (eBPF Cybersecurity SLR, 2026), [arXiv:2410.20244](https://arxiv.org/abs/2410.20244) (SmartX Intelligent Sec, 2024)
- **Encrypted Network-Only & TLS Abuse Detection:** [arXiv:1910.09272](https://arxiv.org/abs/1910.09272) (Crypto-Aegis, 2019), [arXiv:2109.03878](https://arxiv.org/abs/2109.03878) (Unsupervised Malicious TLS Clustering, 2021)
- **Classical ML Rigor & Anti-Leakage:** [arXiv:2610.20658](https://arxiv.org/abs/2610.20658) (Empirical Evaluation of Cloud Cryptojacking ML, 2026)
- **Periodic System One Auditing (Jev):** [arXiv:2610.01079](https://arxiv.org/abs/2610.01079) (Jev-IDS), [arXiv:2610.03073](https://arxiv.org/abs/2610.03073) (SecJev), [arXiv:2610.18612](https://arxiv.org/abs/2610.18612) (Jev Program Decision Hijacking)
