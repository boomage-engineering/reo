"""Stratified out-of-band sampler for the Periodic Async Jev Auditor."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class AuditStratum(str, Enum):
    """Four-stratum audit sampling buckets with target fleet budget allocations."""

    HIGH_TRUST_ALLOWED = "HIGH_TRUST_ALLOWED"            # 40%: T_t > 0.7
    MID_BAND_NEAR_THRESHOLD = "MID_BAND_NEAR_THRESHOLD"  # 30%: 0.4 < T_t <= 0.7 or small margin
    RESTRICTED_OR_CUT = "RESTRICTED_OR_CUT"              # 20%: T_t <= 0.4
    TIER2_NOVEL_CLUSTER = "TIER2_NOVEL_CLUSTER"          # 10%: tier2_escalated or novel_outlier


STRATUM_TARGET_WEIGHTS: dict[AuditStratum, float] = {
    AuditStratum.HIGH_TRUST_ALLOWED: 0.40,
    AuditStratum.MID_BAND_NEAR_THRESHOLD: 0.30,
    AuditStratum.RESTRICTED_OR_CUT: 0.20,
    AuditStratum.TIER2_NOVEL_CLUSTER: 0.10,
}

_BAND_TRUST_FALLBACK: dict[str, float] = {
    "full_egress": 0.85,
    "throttle_web_only": 0.55,
    "curated_allowlist": 0.30,
    "cut_and_escalate": 0.10,
}


@dataclass(frozen=True, slots=True)
class SampledWindow:
    """A sampled TelemetryWindow paired with its stratum and inverse-propensity weight."""

    window: dict[str, Any]
    stratum: AuditStratum
    sampling_weight: float


def _allocate_integer_quotas(
    total: int,
    weights: dict[AuditStratum, float],
    capacities: dict[AuditStratum, int],
) -> dict[AuditStratum, int]:
    """Allocate up to `total` slots proportionally to `weights`, capped by `capacities`.

    Uses largest-remainder rounding and iterative water-filling redistribution so
    unused quota from under-populated strata flows proportionally to remaining strata.
    """
    if total <= 0:
        return {s: 0 for s in weights}

    allocated: dict[AuditStratum, int] = {s: 0 for s in weights}
    remaining = min(total, sum(capacities.values()))

    while remaining > 0:
        active = [s for s in weights if capacities[s] > allocated[s] and weights[s] > 0]
        if not active:
            break

        weight_sum = sum(weights[s] for s in active)
        raw = {s: remaining * (weights[s] / weight_sum) for s in active}
        step_alloc = {
            s: min(int(raw[s]), capacities[s] - allocated[s])
            for s in active
        }
        assigned_now = sum(step_alloc.values())
        leftover = remaining - assigned_now

        if leftover > 0:
            # Distribute leftover 1-by-1 by largest fractional remainder among strata with spare cap
            by_rem = sorted(
                active,
                key=lambda s: (raw[s] - int(raw[s]), weights[s]),
                reverse=True,
            )
            for s in by_rem:
                if leftover == 0:
                    break
                if allocated[s] + step_alloc[s] < capacities[s]:
                    step_alloc[s] += 1
                    leftover -= 1

        progressed = sum(step_alloc.values())
        if progressed == 0:
            break
        for s, delta in step_alloc.items():
            allocated[s] += delta
        remaining -= progressed

    return allocated


class StratifiedAuditSampler:
    """Budget-capped 40/30/20/10 stratified sampler with inverse-propensity weights."""

    def __init__(
        self,
        budget: int = 100,
        seed: int = 42,
        *,
        near_threshold_margin: float = 0.15,
        target_weights: dict[AuditStratum, float] | None = None,
    ) -> None:
        if budget < 0:
            raise ValueError(f"budget must be non-negative, got {budget}")
        if near_threshold_margin < 0:
            raise ValueError("near_threshold_margin must be non-negative")

        self.budget = int(budget)
        self.seed = int(seed)
        self.near_threshold_margin = float(near_threshold_margin)
        self.target_weights = dict(target_weights or STRATUM_TARGET_WEIGHTS)
        total_w = sum(self.target_weights.values())
        if total_w <= 0:
            raise ValueError("target_weights must sum to a positive number")
        self.target_weights = {k: v / total_w for k, v in self.target_weights.items()}
        self._rng = np.random.default_rng(self.seed)

    def classify_stratum(self, window: dict[str, Any]) -> AuditStratum:
        """Assign a scored TelemetryWindow into exactly one disjoint AuditStratum."""
        verdict = window.get("realtime_verdict")
        if not isinstance(verdict, dict):
            raise ValueError("TelemetryWindow must contain a 'realtime_verdict' dict for audit sampling")

        tls_profile = window.get("tls_profile") or {}
        cluster_state = tls_profile.get("tls_hdbscan_cluster_state", "none")
        tier2_escalated = bool(verdict.get("tier2_escalated", False))

        if tier2_escalated or cluster_state == "novel_outlier":
            return AuditStratum.TIER2_NOVEL_CLUSTER

        if "trust_ema_tt" in verdict and verdict["trust_ema_tt"] is not None:
            trust_t = float(verdict["trust_ema_tt"])
        else:
            band = verdict.get("enforcement_band", "full_egress")
            trust_t = _BAND_TRUST_FALLBACK.get(str(band), 0.85)

        if trust_t <= 0.4:
            return AuditStratum.RESTRICTED_OR_CUT

        margin = verdict.get("min_heuristic_margin")
        is_small_positive_margin = (
            margin is not None and 0.0 < float(margin) <= self.near_threshold_margin
        )
        if trust_t <= 0.7 or is_small_positive_margin:
            return AuditStratum.MID_BAND_NEAR_THRESHOLD

        return AuditStratum.HIGH_TRUST_ALLOWED

    def sample(self, windows: list[dict[str, Any]]) -> list[SampledWindow]:
        """Draw up to `budget` windows across strata with inverse-propensity weights."""
        if self.budget == 0 or not windows:
            return []

        buckets: dict[AuditStratum, list[dict[str, Any]]] = {
            s: [] for s in AuditStratum
        }
        for w in windows:
            stratum = self.classify_stratum(w)
            buckets[stratum].append(w)

        capacities = {s: len(buckets[s]) for s in AuditStratum}
        quotas = _allocate_integer_quotas(self.budget, self.target_weights, capacities)

        sampled: list[SampledWindow] = []
        for stratum in AuditStratum:
            k = quotas.get(stratum, 0)
            pool = buckets[stratum]
            n_pop = len(pool)
            if k <= 0 or n_pop == 0:
                continue

            indices = self._rng.choice(n_pop, size=k, replace=False)
            inv_propensity_weight = float(n_pop) / float(k)
            for idx in indices:
                sampled.append(
                    SampledWindow(
                        window=pool[int(idx)],
                        stratum=stratum,
                        sampling_weight=inv_propensity_weight,
                    )
                )

        return sampled
