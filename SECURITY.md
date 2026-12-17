# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` (`master`) | Yes |

## Reporting a Vulnerability

If you discover a security vulnerability or enforcement bypass in Reo (eBPF packet parser, Go Tier 1 daemon, DNS-to-IP proxy, Tier 1/2 engine, anti-JPDH sanitizer, or training/export pipeline):

1. **Do not open a public GitHub issue** with exploit details.
2. Report privately via **GitHub Security Advisories** (`https://github.com/boomage-engineering/reo/security/advisories/new`).
3. Include:
   - Affected component and exact file/line reference
   - Minimal reproducible proof-of-concept (Python, Go, C, or packet trace)
   - Observed vs. expected enforcement behavior

We aim to acknowledge reports within **48 hours** and publish a fix plus regression test before public disclosure.

## Threat Model & Non-Negotiable Security Invariants

Reo assumes **guest VMs are fully untrusted** (root inside guest, arbitrary binaries, crafted L2/L3/L4/DNS/TLS packets, account cohort rotation, and adversarial evasion):

- **Kernel Plane (`bpf/`):** Bounded LRU maps, `< 512 B` BPF stack, cross-CPU atomic enforcement (`vm_enforce_state_map`), and fail-closed handling for IPv6, QinQ, non-initial IPv4 fragments, and non-proxy port `53` in restricted bands.
- **DNS Proxy (`reo/dns_proxy/`):** Strict RFC 1035 bounds, CNAME-chain worst-tier classification (preventing CNAME reputation forgery), clamped monotonic TTLs, and aggregate multi-label tunneling entropy.
- **Anti-JPDH (`reo/auditor/`, `arXiv:2610.18612`):** Zero raw guest-controlled strings (no URLs, HTTP headers, raw DNS/SNI, or process cmdlines) ever enter the Jev auditor context.
- **Zero-Pickle Model Artifacts (`reo/engine/`, `reo/training/`):** All promoted models and checkpoints serialize strictly as validated JSON / `safetensors`; `pickle` deserialization is rejected.

See [VULN_TRACKER.md](VULN_TRACKER.md) for the complete public audit & remediation ledger (`37/37` vulnerabilities resolved).
