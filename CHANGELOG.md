# Changelog

All notable changes to Reo are documented in this file.

## [0.1.0] - 2026-12-17

### Added
- **Tier 0 In-Kernel eBPF Plane (`bpf/`):**
  - `reo_xdp.bpf.c` and `reo_tc_egress.bpf.c` (egress + paired `reo_tc_ingress`) compiling cleanly with `clang -O2 -g -target bpf -Wall -Werror` (`288 B` / `280 B` max stack `< 512 B`).
  - Fixed `152 B` per-CPU `vm_sketch` (`64×4-bit` HyperLogLog, Q8 EWMA rates, EWMA IAT mean/variance), `24 B` cross-CPU `vm_enforce_state_map`, per-`(vm_id, dst_ip)` lazy-decay leaky bucket, `vm_dns_resolved_ip_map`, and `32 B` 4-band `vm_policy`.
- **Tier 1 Go Daemon (`daemon/`):**
  - Pure-stdlib Go Tier 1 scorer (`0.489 µs/VM`, `>2.04M VMs/sec/core`, `0 B/op`, `0 allocs/op`) with byte-exact `152 B`/`32 B` eBPF ABI, per-CPU sketch merging, compiled LightGBM JSON tree walker, asymmetric EMA (`alpha_down=0.50`, `alpha_up=0.90`), safety-fuse clamp (`T <= 0.40`), and bounded LRU state.
- **DNS-to-IP Correlator & Tunneling Analyzer (`reo/dns_proxy/`):**
  - Pure-stdlib RFC 1035 parser with amplification & pointer-loop protection, CNAME-chain anti-forgery, clamped monotonic TTLs, and aggregate multi-label tunneling entropy.
- **Tier 1 Python Engine & Tier 2 Escalation (`reo/engine/`):**
  - 9 versioned heuristics with threshold margins, compiled LightGBM tree walker (`12.43 µs/VM`), JSON-only model persistence (zero `pickle`), atomic `nftables` + `bpftool` controller, and Tier 2 port-agnostic HDBSCAN TLS clustering (`arXiv:2109.03878`).
- **Out-of-Band Periodic Jev Auditor & Grader (`reo/auditor/`):**
  - 4-stratum periodic sampler (`40/30/20/10`), zero-raw-string `AntiJPDHSanitizer` (`arXiv:2610.18612`), SSRF-hardened `HostedJevHTTPClient`, `LocalSecJevClient`, and IPW-weighted per-heuristic FN/FP/MCC scorecards.
- **Anti-Leakage Training & Cloud HBM GPU Distillation (`reo/training/`):**
  - Point-mass-aware adjusted leakage gate $L^*(f)$ (`arXiv:2610.20658`), pairwise leakage check, temporal & leave-one-abuse-class-out holdouts, fold-local SMOTE, and ready-to-run A100/H100 HBM GPU distillation notebook (`reo/training/notebooks/distill_secjev_hbm_gpu.ipynb`).
- **Ops, CLI, Benchmarks & Illustrated Adoption Guide:**
  - `configs/*.json` + runtime loader (`reo/config.py`), hardened `deploy/nftables_reo_template.nft` & `deploy/reo-daemon.service`, unified CLI (`reo {simulate,audit,train,bench}`), `benchmarks/run_benchmarks.py`, `examples/showcase.py`, and 5-part illustrated [`adoption-guide/`](adoption-guide/README.md).

### Security
- Conducted multi-pass security, ABI, and research-fidelity audits; resolved and verified **37/37** tracked vulnerabilities (`VULN-001`–`VULN-037`) in [VULN_TRACKER.md](VULN_TRACKER.md).
