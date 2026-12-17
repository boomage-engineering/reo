# Reo

**Low-cost, continuous network abuse defense for multi-tenant VM sandboxes — without per-packet ML or hot-path GPUs.**

[![License](https://img.shields.io/badge/license-Apache%202.0%20%2F%20Dual%20BSD%2FGPL%20(BPF)-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Go 1.23+](https://img.shields.io/badge/go-1.23%2B-00add8.svg)](daemon/go.mod)
[![eBPF CO-RE](https://img.shields.io/badge/eBPF-XDP%20%2F%20tc%20CO--RE-10b981.svg)](bpf/)
[![Security Audit](https://img.shields.io/badge/security%20audit-37%2F37%20closed-22c55e.svg)](VULN_TRACKER.md)

![Reo 3-Tier Architecture and Periodic Async Jev Grader](adoption-guide/assets/01-reo-architecture-overview.png)

Reo protects general-access VM and microVM sandbox platforms from outbound network abuse — **cryptojacking (Stratum/VPN miners), outbound DDoS, raw-IP scanning, C2 beaconing, DNS tunneling, and proxy farms** — while keeping legitimate developer workloads (`npm install`, `docker pull`, `git clone`, LLM API calls) fast and unblocked.

> **Why Reo?** See [docs/CONTEXT.md](docs/CONTEXT.md) and [docs/case-studies.md](docs/case-studies.md) (Purpleurchin, Netlify, GitHub Actions, Railway) for the operational origin story and the core economic thesis: **how to compute a calibrated sliding-window Trust Value super cheaply**.

---

## 30-Second Quickstart

```bash
git clone https://github.com/boomage-engineering/reo.git
cd reo

# 1. Create venv and install Reo + dev tools (uses uv if available, else pip)
make setup

# 2. Run the interactive end-to-end showcase (EMA trust bands, Jev grading & 6 live exploit proofs)
make showcase

# 3. Run the unified CLI
.venv/bin/reo simulate          # 500-VM fleet + 12 case-study trajectories
.venv/bin/reo audit             # 4-stratum periodic Jev heuristic grading scorecard
.venv/bin/reo train             # L*(f) leakage gate + unseen-attack holdouts + LightGBM export
.venv/bin/reo bench             # Tier 1 CPU throughput & latency benchmark

# 4. Run ALL verification suites (eBPF C compile/stack/tests + Go -race + 187 Python tests)
make test
```

---

## How Reo Works

Reo avoids the cost trap of per-packet ML and inline LLMs by separating **accounting**, **real-time trust scoring**, **deep investigation**, and **periodic AI auditing** into four decoupled planes:

1. **Tier 0 — In-Kernel Feature Sketches ([`bpf/`](bpf/), Nanoseconds, Zero Packet Shipping):**
   Updates a fixed `152 B` per-CPU eBPF sketch (`vm_sketch_map`) and `24 B` cross-CPU enforcement map (`vm_enforce_state_map`) in $O(1)$ per packet — exponentially decayed egress/ingress bytes & packets, `64×4-bit` HyperLogLog for `(dst_ip, dst_port)` cardinality, per-`(vm_id, dst_ip)` lazy-decay leaky buckets, and O(1) **DNS-to-IP correlation** (`vm_dns_resolved_ip_map`).
2. **Tier 1 — "System 1" Go Trust Scorer ([`daemon/`](daemon/), `0.489 µs/VM`, Zero GPUs):**
   Polls active VM sketches every `5–15 s`, scores 22 behavioral features with 9 versioned heuristics + a shallow compiled GBDT (`30–50` trees, `0 allocs/op`, `>2.04M VMs/sec/core`), and updates an **asymmetric EMA Trust Value** $T_t \in [0, 1]$ (`alpha_down=0.50`, `alpha_up=0.90`) initialized from account priors ($T_0 = 0.50$ new free / $0.85$ established paid). Drives **4-band graduated enforcement** instead of binary bans:
   - **$T_t > 0.7$ (`full_egress`):** Full outbound access with leaky-bucket safety fuse.
   - **$0.4 < T_t \le 0.7$ (`throttle_web_only`):** Bandwidth cap, TCP 80/443 + UDP 443 only, block direct raw-IP egress.
   - **$0.2 < T_t \le 0.4$ (`curated_allowlist`):** Restrict to curated package registries, GitHub, Docker Hub, and major cloud/LLM APIs ([`configs/curated_allowlist.json`](configs/curated_allowlist.json)).
   - **$T_t \le 0.2$ (`cut_and_escalate`):** Cut egress and trigger Tier 2.
3. **Tier 2 — "System 2" Deep Escalation ([`reo/engine/tier2.py`](reo/engine/tier2.py), `< 1%` of VMs):**
   Triggered strictly on $T_t \le 0.2$ or rare anomalies: port-agnostic **HDBSCAN TLS flow clustering** (`arXiv:2109.03878`), DNS entropy analysis, and VM process snapshotting to emit verified gold labels.
4. **Periodic Async Jev Grader ([`reo/auditor/`](reo/auditor/), Out-of-Band & Fail-Open):**
   Periodically audits a stratified `40/30/20/10` sample (including `T > 0.7` allowed VMs) using a zero-raw-string sanitized payload (`AntiJPDHSanitizer`, `arXiv:2610.18612`) and single-pass Jev / distilled `SecJev` scorer (`arXiv:2610.03073`) to grade Tier 1 heuristics for silent false negatives and export silver labels for leakage-checked retraining (`L*(f)`, `arXiv:2610.20658`).

---

## Measured Performance ([`benchmarks/REPORT.md`](benchmarks/REPORT.md))

| Metric | Measured Result | Target |
| :--- | :--- | :--- |
| **Go Tier 1 End-to-End (`50`-tree GBDT + heuristics + EMA)** | **`0.489 µs/VM`** (**2.04M VMs/sec/core**, `0 allocs/op`) | `<= 50 µs/VM` |
| **Python Compiled `40`-Tree Walker (model-only)** | **`12.43 µs/VM`** (`80.4k VMs/sec/core`, `0.00e+00` diff vs LightGBM) | `<= 50 µs/VM` |
| **Tier 0 eBPF Verifier Stack Footprint** | **`288 B`** (XDP) / **`280 B`** (`tc_egress`) | `< 512 B` |
| **Case-Study Containment (Purpleurchin, Netlify, Railway, Scan, DDoS, C2)** | **`100%`** contained in **2–4 windows** | Rapid containment |
| **Hard-Negative Benign FPR (`npm`, `docker`, `git`, LLM APIs; 5,400 windows)** | **`0.000%`** `curated_allowlist` & `cut_and_escalate` FPR | `<= 0.05%` |
| **Fleet Tier 2 Escalation Rate (`400` VMs, `8,000` windows)** | **`0.050%`** unique escalations/window (`0.90%` cut windows) | `< 1%` |
| **Closed-Loop Periodic Jev Grading → Retrain Lift** | MCC **`0.749 → 0.988`**, unseen/shaped recall **`29.1% → 97.1%`** | Positive lift, `L*(f) <= 0.85` |

---

## Production Adoption Guide & Cloud HBM GPU Distillation

- **Start here for deployment:** [**`adoption-guide/README.md`**](adoption-guide/README.md) — 5-part illustrated production rollout guide (Week 1 Shadow Telemetry → Week 4 Closed-Loop Jev Grading):
  1. [Tier 0 eBPF, DNS-to-IP Proxy & `nftables`](adoption-guide/01-tier0-ebpf-and-dns.md)
  2. [Tier 1 Go Daemon, Account Priors & Graduated Trust Bands](adoption-guide/02-tier1-go-daemon-and-trust-bands.md)
  3. [Tier 2 HDBSCAN, Periodic Jev Grading & HBM GPU Distillation](adoption-guide/03-tier2-and-async-jev-grading.md)
  4. [Security Hardening Checklist & Incident Runbooks](adoption-guide/04-security-hardening-and-runbooks.md)
- **Cloud HBM GPU Distillation Notebook:** [`reo/training/notebooks/distill_secjev_hbm_gpu.ipynb`](reo/training/notebooks/distill_secjev_hbm_gpu.ipynb) — Ready-to-run A100/H100 80 GB HBM (`bfloat16`, TF32, SDPA/FlashAttention-2) notebook that distills a `0.5B–1.5B` single-pass `SecJev` auditor and exports `secjev_head.json` + PEFT checkpoints directly loadable by [`LocalSecJevClient`](reo/auditor/jev_client.py).

---

## Repository Structure

```text
reo/
├── adoption-guide/                  # Illustrated 5-part production adoption playbook (+ PNG/SVG assets)
├── ARCHITECTURE.md                  # Full Tier 0/1/2 + Async Jev Grader architecture & invariants
├── VULN_TRACKER.md                  # Public security audit ledger (37/37 vulnerabilities verified closed)
├── SECURITY.md                      # Disclosure policy & threat model
├── CONTRIBUTING.md                  # Dev setup, module guide & PR security gates
├── Makefile                         # Unified developer targets (setup, test, bpf, daemon, showcase, bench)
├── bpf/                             # Tier 0: CO-RE eBPF sketches (152B), global enforce (24B), policy (32B)
├── daemon/                          # Production Go Tier 1 daemon (0.489 us/VM, >2M VMs/s/core, 0 allocs)
├── configs/                         # Curated allowlist, heuristic thresholds, and trust band JSON configs
├── deploy/                          # Hardened nftables 4-band template and systemd unit
├── docs/                            # Context, industry case studies, paper lineage, schema & eval protocol
├── schemas/                         # Canonical JSON Schema (telemetry_window.schema.json)
├── reo/                             # Python package: collector, dns_proxy, engine, auditor, training, config, cli
├── benchmarks/                      # Reproducible latency, case-study containment & closed-loop reports
├── examples/                        # Runnable end-to-end showcase (examples/showcase.py)
└── tests/                           # 187 unit, adversarial (JPDH/Novo-Morla/leakage), and E2E tests
```

---

## Research Lineage ([`docs/papers.md`](docs/papers.md))

- **eBPF Architecture & Meta-Security:** [arXiv:2608.27511](https://arxiv.org/abs/2608.27511) (eBPF Cybersecurity SLR, 2026) · [arXiv:2410.20244](https://arxiv.org/abs/2410.20244) (SmartX Intelligent Sec, 2024) · Hara & Sasabe (*Computer Networks*, 2024)
- **Encrypted Network-Only & TLS Abuse Detection:** [arXiv:1910.09272](https://arxiv.org/abs/1910.09272) (Crypto-Aegis, 2019) · [arXiv:2109.03878](https://arxiv.org/abs/2109.03878) (Unsupervised Malicious TLS Clustering, 2021) · [arXiv:2009.01122](https://arxiv.org/abs/2009.01122) (Proxy-Based C2 Evasion, 2020)
- **Classical ML Rigor & Anti-Leakage:** [arXiv:2610.20658](https://arxiv.org/abs/2610.20658) (Empirical Evaluation of Cloud Cryptojacking ML, 2026)
- **Periodic System One Auditing (Jev / SecJev):** [arXiv:2610.01079](https://arxiv.org/abs/2610.01079) (Jev-IDS) · [arXiv:2610.03073](https://arxiv.org/abs/2610.03073) (SecJev) · [arXiv:2610.18612](https://arxiv.org/abs/2610.18612) (Program Decision Hijacking)

## License

Apache License 2.0 (see [LICENSE](LICENSE)). eBPF kernel programs in `bpf/` are dual-licensed `Dual BSD/GPL` for Linux BPF verifier compatibility.
