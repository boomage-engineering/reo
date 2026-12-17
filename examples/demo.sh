#!/usr/bin/env bash
# Reo 60-Second Live Terminal Demo
# Usage: bash examples/demo.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY="python3"
GO_BIN="$(PATH="$HOME/.local/bin:$PATH" which go 2>/dev/null || echo go)"

step() {
  printf "\n\033[1m[%s]\033[0m %s\n" "$1" "$2"
  printf -- "------------------------------------------------------------------------------\n"
}

step "1/4" "Tier 0 — In-Kernel eBPF Sketches & Verifier Stack Check (< 512 B)"
make -s -C bpf all test check-stack && rm -f bpf/test_sketch_math

step "2/4" "Tier 1 — Go Trust Scorer (< 1 us/VM, 0 allocs/op, Zero GPUs)"
(cd daemon && "$GO_BIN" test -bench=BenchmarkScoreVM_GBDT50Trees -benchmem -benchtime=500ms ./...)

step "3/4" "End-to-End — 4-Band EMA Trust, Periodic Jev Grading & Live Exploit Defenses"
"$PY" examples/showcase.py

step "4/4" "Unified CLI — 250-VM Fleet Simulation Snapshot"
"$PY" -m reo simulate --n-vms 250 --abuse-rate 0.008 --n-windows 8

printf "\n\033[1mDemo complete.\033[0m See adoption-guide/README.md and VULN_TRACKER.md (37/37 closed).\n"
