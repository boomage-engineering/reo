"""Entry point for ``python -m reo``."""

from __future__ import annotations

import os
import sys

# Ensure deterministic single-core LightGBM/BLAS inference in CLI runs.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from reo.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
