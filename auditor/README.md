# `auditor/` — Periodic Jev Auditor & Continuous Heuristic Grader

Asynchronous, out-of-band grading plane: performs 4-stratum periodic sampling (`ALLOWED_RANDOM`, `NEAR_THRESHOLD`, `TRIGGERED`, `NOVEL_CLUSTER`), sanitizes/quantizes telemetry against Decision Hijacking (`arXiv:2610.18612`), queries a Jev / distilled `SecJev` single-pass model, and maintains live per-heuristic FN/FP/MCC scorecards.
