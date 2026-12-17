# Reo Adoption & Implementation Guide

**Making Continuous VM Sandbox Trust Scoring Super Cheap — Without Per-Packet ML or Hot-Path GPUs**

Reo is a production-hardened, 3-tier network abuse defense and continuous trust scoring system built for multi-tenant Linux VM and MicroVM sandbox platforms. It bridges the gap between brittle static heuristics (which sophisticated miners, proxy farms, and scanners evade by threshold-hugging) and prohibitively expensive inline deep-learning inspection.

---

## Executive Summary: Why Reo ("Making Trust Scoring Super Cheap")

The core mistake that makes ML unaffordable in cloud network security is running inference **per packet** or placing **deep neural networks / LLMs** inline on raw guest traffic. Reo achieves high-precision behavioral intent scoring at pennies of infrastructure cost by decoupling **packet accounting**, **real-time trust scoring**, **deep investigation**, and **LLM auditing** across four specialized planes:

1. **Tier 0 — In-Kernel Feature Sketches (`bpf/`, Nanoseconds, Zero Packet Shipping):**
   Every packet passing a VM's host-side `tap`/`veth` updates a fixed `152`-byte per-CPU eBPF sketch (`struct vm_sketch`) in $O(1)$ using Q8 fixed-point exponentially decayed counters, a `32`-byte 64×4-bit HyperLogLog for unique `(dst_ip, dst_port)` cardinality, a per-`(vm_id, dst_ip)` lazy-decay leaky bucket, and a DNS-proxy correlation map (`vm_dns_resolved_ip_map`). Raw packets are **never** shipped to userspace.
2. **Tier 1 — "System 1" Go Trust Scorer (`daemon/`, `0.489 µs/VM`, Zero GPUs):**
   A single-binary Go daemon (`reo-daemon`) polls active VM sketches every `5–15 s` (default `10 s`), fuses cgroup v2 CPU/I/O and ASN reputation, and evaluates 9 baseline/intent heuristics plus a compiled zero-allocation 50-tree GBDT (`2,043,318 VMs/sec/core`, `0 allocs/op`). It maintains an asymmetric EMA Trust State $T_t \in [0, 1]$ initialized from account priors ($T_0 = 0.50 / 0.70 / 0.85$) to drive **4-band graduated enforcement** instead of binary VM kills.
3. **Tier 2 — "System 2" Deep Escalation (`reo/engine/tier2.py`, `< 1%` of Fleet):**
   Triggered **strictly** when $T_t \le 0.2$ (or on an explicit severe anomaly), performing port-agnostic HDBSCAN TLS clustering (`arXiv:2109.03878`), DNS query entropy analysis, and out-of-band VM process snapshotting to emit verified gold labels.
4. **Periodic Async Jev Grader (`reo/auditor/`, Out-of-Band & Fail-Open):**
   Every `300 s`, an out-of-band stratified sampler (`40%` High-Trust Allowed / `30%` Mid-Band / `20%` Restricted / `10%` Tier 2) passes **zero-raw-string sanitized telemetry** (`AntiJPDHSanitizer`, `arXiv:2610.18612`) to a single-pass Jev or distilled `0.5B–1.5B` SecJev model (`arXiv:2610.03073`) to grade Tier 1 heuristics for silent false negatives and drift.

![Reo 3-Tier Architecture and Periodic Async Jev Grader Overview](assets/01-reo-architecture-overview.png)

---

## Cost & Performance Economics (Measured Benchmarks)

All metrics below are directly observed from [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) (`benchmarks/run_benchmarks.py` and `daemon/` Go benchmarks) on commodity CPU hardware — **zero GPUs required in the real-time path**:

| Metric / Component | Measured Value | Architectural Target | Source |
| :--- | :--- | :--- | :--- |
| **Go Tier 1 End-to-End (`BenchmarkScoreVM_GBDT50Trees-24`)** | **`0.489 µs/VM`** (`489.4 ns/op`) | `<= 50 µs/VM` | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Go Tier 1 Fleet Throughput (per core)** | **`2,043,318 VMs/sec/core`** | `>= 50k–100k VMs/s/core` | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Go Tier 1 GBDT 50-Tree Eval Only** | **`0.307 µs/VM`** (`3,260,515 VMs/s/core`) | Zero-alloc hot path | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Go Tier 1 Heap Allocations** | **`0 B/op`, `0 allocs/op`** | Zero GC pressure | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Python Compiled 40-Tree GBDT (model-only p50)** | **`12.43 µs/VM`** (`80,431.1 VMs/s/core`) | `2.19x` faster than raw C-FFI | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Python `Tier1Scorer` End-to-End (p50)** | **`28.98 µs/VM`** (`34,512.5 VMs/s/core`) | `0.00e+00` parity delta | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Benign Hard-Negative Cut FPR (`cut_and_escalate`)** | **`0.000%`** (`5,400` dev windows) | `<= 0.05%` | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Steady-State Benign Throttling FPR (after `T_0=0.5` ramp)** | **`0.0000%`** (`4,275` windows) | `<= 0.5%` | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Tier 2 Escalation Rate (400-VM fleet, 1% abuse)** | **`0.0500%`** unique events (`0.900%` cut windows) | `< 1.0%` of fleet | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Closed-Loop Jev Retraining Uplift (Future Wave)** | **MCC `0.7490 -> 0.9875`** (Unseen recall `0.2913 -> 0.9709`) | Catch silent FNs | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Tier 0 eBPF Verifier Stack Footprint** | **`272 B`** (XDP) / **`280 B`** (`tc_egress`) | `< 512 B` kernel limit | [`benchmarks/REPORT.md`](../benchmarks/REPORT.md) |
| **Tier 0 Map ABI Sizes** | `vm_sketch`: **`152 B`** • `vm_policy`: **`32 B`** | Zero implicit padding | [`bpf/reo_common.h`](../bpf/reo_common.h) |

> **Defense Economics vs. Abuse Economics:** Campaigns like Purpleurchin forced cloud providers to burn over `$100,000` in infrastructure to mine a single Monero (`$7–$15/month` per free account). With Reo, scoring `100,000` VMs every `10 s` consumes less than `0.5%` of a single CPU core in the Go daemon and keeps heavy Tier 2 inspection below `1%` of fleet windows.

---

## Zero-Downtime 4-Phase Adoption Roadmap

Reo is designed to roll out incrementally alongside your existing firewall and cgroup limits without breaking legitimate customer workloads:

![Reo 4-Phase Zero-Downtime Adoption Roadmap](assets/04-rollout-timeline.svg)

| Phase | Timeline | Scope & Actions | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1: Shadow Telemetry** | Week 1 | Compile & attach Tier 0 eBPF (`reo_xdp.bpf.o` / `tc`), wire `reo/dns_proxy/`, run `reo-daemon` in shadow observation (`full_egress` only), record benign `npm`/`docker`/`git`/LLM baselines. | `make check-stack` `< 512 B`, `0` verifier errors, clean sketch polling. |
| **Phase 2: Soft Throttling** | Week 2 | Enable Band 2 (`throttle_web_only`: `2 Mbps`, ports `80/443`, block raw IP) + per-`(vm_id, dst_ip)` leaky-bucket safety fuse + account priors (`T_0 = 0.50 / 0.70 / 0.85`). | Cold-start Isolation Forest calibrated, Band 2/3 benign FPR `<= 0.5%`. |
| **Phase 3: Full 4-Band + Tier 2** | Week 3 | Apply `deploy/nftables_reo_template.nft`, activate Band 3 (`curated_allowlist.json`) & Band 4 (`cut_and_escalate`), enable Tier 2 HDBSCAN TLS clustering, export `L*(f)`-gated GBDT JSON. | `0.000%` benign cut FPR, `< 1%` Tier 2 escalation, Go `0.489 µs/VM`. |
| **Phase 4: Async Jev Flywheel** | Week 4+ | Enable out-of-band `40/30/20/10` `python -m reo audit` cycles, monitor `DECAYING_HEURISTIC` / `NOISY_HEURISTIC` alerts, optionally distill `SecJev` on Cloud A100/H100 HBM GPU. | Periodic scorecards healthy; fail-open verified when auditor stopped. |

---

## Host & Toolchain Prerequisites Matrix

| Component | Minimum Requirement | Verification Command | Purpose |
| :--- | :--- | :--- | :--- |
| **Linux Kernel** | `>= 5.8` with `CONFIG_DEBUG_INFO_BTF=y`, `CONFIG_BPF=y`, `CONFIG_BPF_SYSCALL=y`, `CONFIG_NET_CLS_BPF=m` | `uname -r && ls -lh /sys/kernel/btf/vmlinux` | CO-RE BTF, `BPF_MAP_TYPE_RINGBUF`, `LRU_PERCPU_HASH`, scoped `CAP_BPF` |
| **Cgroup Filesystem** | Cgroup v2 mounted at `/sys/fs/cgroup` | `stat -fc %T /sys/fs/cgroup` (`cgroup2fs`) | Out-of-band per-VM `cpu.stat` and `memory.current` reads |
| **BPF Filesystem** | `bpffs` mounted at `/sys/fs/bpf` | `mount \| grep /sys/fs/bpf` | Pinning shared Tier 0 maps under `/sys/fs/bpf/reo/` |
| **eBPF Build Toolchain** | `clang` (`>= 14`), `llvm` / `llvm-objdump`, `gcc`, `bpftool`, `iproute2` (`tc`, `ip`) | `clang --version && bpftool version` | Building `.bpf.o`, stack checks, attaching XDP/`tc` programs |
| **Packet Filter** | `nftables` (`nft >= 1.0` recommended) | `nft --version` | Atomic `table inet reo` graduated band sets & IPv6 fail-closed rules |
| **Go Toolchain** | **Go `1.23+`** (matches [`daemon/go.mod`](../daemon/go.mod)) | `go version` | Building and running the `0.489 µs/VM` `reo-daemon` |
| **Python Runtime** | **Python `3.11+`** (`numpy`, `scipy`, `scikit-learn`, `lightgbm`, `jsonschema`) | `python3 --version` | DNS proxy, Tier 2 HDBSCAN, periodic Jev auditor, `L*(f)` training |
| **Optional Cloud GPU** | NVIDIA A100 80GB (HBM2e) or H100 80GB (HBM3) | `nvidia-smi` | Offline `SecJev` LoRA + typed head distillation (`0.5B–1.5B`) |

---

## Table of Contents

1. **[01 — Tier 0 eBPF Sketches, DNS Correlation & nftables](01-tier0-ebpf-and-dns.md)**
   Kernel prerequisites, `make all test check-stack`, XDP native vs. `tc` `clsact` fallback (`reo_tc_egress` + `reo_tc_ingress`), DNS proxy correlation (`vm_dns_resolved_ip_map`), atomic `nftables` deployment, and troubleshooting.
2. **[02 — Tier 1 Go Daemon, Trust Bands & GBDT Export](02-tier1-go-daemon-and-trust-bands.md)**
   Deploying `reo-daemon` with `deploy/reo-daemon.service`, configuring `trust_bands.json` / `heuristics_default.json` / `curated_allowlist.json`, Account Priors ($T_0$), Asymmetric EMA ($\alpha_{\text{down}}=0.50$, $\alpha_{\text{up}}=0.90$), Safety Fuse clamping, and exporting LightGBM JSON models.
3. **[03 — Tier 2 Deep Escalation & Periodic Async Jev Grading](03-tier2-and-async-jev-grading.md)**
   Configuring `< 1%` HDBSCAN TLS clustering and process snapshotting safely, running the `40/30/20/10` Periodic Jev Auditor (`python -m reo audit`), acting on heuristic scorecards, enforcing the `L*(f)` leakage gate, and distilling `SecJev` on A100/H100 HBM GPUs.
4. **[04 — Security Hardening Checklist, Runbooks & Validation](04-security-hardening-and-runbooks.md)**
   Summary of all 33 verified security controls (`VULN-001`–`VULN-033`), incident runbooks (Purpleurchin Stratum Proxy, Netlify Polymorphic Miner, Railway Proxy Farm, Legitimate Customer FP Appeal), and end-to-end validation commands.
