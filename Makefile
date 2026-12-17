.PHONY: help setup test test-py test-go test-bpf bpf daemon showcase bench clean

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTEST ?= $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)
GO ?= $(shell PATH="$$HOME/.local/bin:$$PATH" which go 2>/dev/null || echo go)

help:
	@echo "Reo Developer Targets:"
	@echo "  make setup     Create .venv and install reo + dev dependencies"
	@echo "  make test      Run all verification suites (C/eBPF + Go -race + Python pytest + showcase)"
	@echo "  make bpf       Compile Tier 0 eBPF CO-RE objects, run C tests & stack verifier"
	@echo "  make daemon    Run Go Tier 1 daemon vet, race tests, and throughput benchmarks"
	@echo "  make showcase  Run the end-to-end Tier 0-2, Jev grading & exploit-defense demo"
	@echo "  make bench     Regenerate benchmarks/REPORT.md and benchmarks/results.json"
	@echo "  make clean     Remove build outputs and caches"

setup:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"; \
	else \
		python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"; \
	fi

bpf:
	$(MAKE) -C bpf all test check-stack

test-bpf: bpf

daemon:
	cd daemon && $(GO) vet ./... && $(GO) test -v -race -bench=. -benchmem ./...

test-go:
	cd daemon && $(GO) vet ./... && $(GO) test -race ./...

test-py:
	$(PYTEST) tests/ -v

showcase:
	$(PYTHON) examples/showcase.py

bench:
	$(PYTHON) benchmarks/run_benchmarks.py

test: test-bpf test-go
	$(PYTEST) tests/ -q
	$(PYTHON) examples/showcase.py > /dev/null && echo "[PASS] examples/showcase.py"

clean:
	$(MAKE) -C bpf clean
	rm -rf .pytest_cache build dist *.egg-info
