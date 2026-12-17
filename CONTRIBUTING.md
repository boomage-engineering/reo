# Contributing to Reo

Thank you for contributing to Reo! Whether you are adding a new heuristic, hardening an eBPF hook, improving the Go daemon, or contributing real-world benign/abuse telemetry fixtures, please follow the workflow and engineering gates below.

## Local Development Setup

### Prerequisites
- **Python 3.11+** (recommended: [`uv`](https://docs.astral.sh/uv/) or `venv`)
- **Go 1.23+** (stdlib-only — zero external Go dependencies)
- **Clang / LLVM** + Linux UAPI headers (`/usr/include/linux/bpf.h`) for compiling `bpf/*.bpf.c`

### Quick Setup
```bash
git clone https://github.com/boomage-engineering/reo.git
cd reo
make setup   # creates .venv and installs reo in editable mode with pytest
make test    # runs C/eBPF tests, Go race tests, Python pytest, and showcase
```

Or without `make`:
```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
(cd daemon && go vet ./... && go test -v -race ./...)
(cd bpf && make all test check-stack)
```

## Architecture & Module Ownership

| Path | Responsibility | Verification Command |
| :--- | :--- | :--- |
| `bpf/` | Tier 0 CO-RE eBPF sketches (`152 B`), global enforce map (`24 B`), policy map (`32 B`) | `cd bpf && make all test check-stack` |
| `daemon/` | Zero-alloc Go Tier 1 daemon (`< 1 µs/VM`, EMA trust bands) | `cd daemon && go test -v -race -bench=. ./...` |
| `reo/collector/` | Sketch mirror, poller, and synthetic sandbox traffic simulator | `.venv/bin/pytest tests/test_collector.py` |
| `reo/dns_proxy/` | Pure-stdlib RFC 1035 parser, DNS-to-IP correlator, tunneling entropy | `.venv/bin/pytest tests/test_dns_proxy.py` |
| `reo/engine/` | Heuristics, compiled LightGBM/IF scorer, asymmetric EMA, Tier 2 HDBSCAN | `.venv/bin/pytest tests/test_engine.py` |
| `reo/auditor/` | Periodic 4-stratum Jev sampler, anti-JPDH sanitizer, heuristic grader | `.venv/bin/pytest tests/test_auditor.py` |
| `reo/training/` | `L*(f)` leakage gate, temporal/unseen-attack splits, HBM GPU notebook | `.venv/bin/pytest tests/test_training.py` |
| `configs/` & `deploy/` | Curated allowlist, heuristic/trust JSON configs, `nftables`, `systemd` | `.venv/bin/pytest tests/test_configs.py tests/test_config_loader.py` |

## Non-Negotiable Pull Request Gates

Every PR must maintain all six invariants from [`ARCHITECTURE.md`](ARCHITECTURE.md#5-non-negotiable-invariants):

1. **ABI Sync:** Any change to `struct vm_sketch` (`152 B`), `struct vm_policy` (`32 B`), or `TIER1_FAST_FEATURES` (`22` features) must update `bpf/reo_common.h`, `daemon/sketch_abi.go`, `reo/engine/controller.py`, and `reo/schema.py` in lockstep.
2. **BPF Stack & Bounds:** `cd bpf && make all test check-stack` must compile with `-Wall -Werror` and keep stack usage well under `512 B`.
3. **Zero Raw Guest Strings in `auditor/`:** Never pass guest-controlled strings into `SanitizedAuditContext` or Jev prompts; `tests/test_adversarial.py` must pass `100%`.
4. **Zero `pickle`:** Do not introduce `pickle` / `joblib` deserialization for model artifacts.
5. **Anti-Leakage Discipline (`arXiv:2610.20658`):** New features must pass `audit_feature_leakage` (`L*(f) <= 0.85`) and unseen-attack holdout splits.
6. **Clean Tests:** `make test` must exit `0` with zero skipped security regressions.
