"""Continuous EMA Trust State tracker, account priors, and hard safety fuses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from reo.engine.heuristics import HeuristicResult
from reo.engine.scorer import ScoringResult, Tier1Scorer
from reo.schema import EnforcementBand, band_from_trust

_ALLOWED_BARRED_PATTERNS: frozenset[str] = frozenset(
    {
        "dst_ip_flood",
        "non_80_443_ports",
        "direct_raw_ip",
        "non_allowlist_egress",
        "stratum_cadence",
        "high_fanout_scan",
        "udp_amplification",
        "proxy_relay",
    }
)

_ESTABLISHED_AGES: frozenset[str] = frozenset({"7d_30d", "gt_30d"})
_NEW_AGES: frozenset[str] = frozenset({"lt_1h", "1h_24h"})


def _clip01(val: float) -> float:
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return val


def prior_from_tenant(tenant_context: dict[str, Any] | None) -> float:
    """Compute initial account-level trust prior T_0 from closed-enum tenant metadata.

    - anonymous / free + <24h (or missing context): T_0 = 0.50
    - free established (>=24h or >=11 clean windows) or pro/enterprise new: T_0 = 0.70
    - pro / enterprise established (>7d or >100 clean windows): T_0 = 0.85
    """
    if not tenant_context:
        return 0.50

    plan = str(tenant_context.get("plan_tier", "free"))
    age = str(tenant_context.get("account_age_bucket", "lt_1h"))
    clean = str(tenant_context.get("prior_clean_windows_bucket", "0"))

    if plan in {"pro", "enterprise"}:
        if age in _ESTABLISHED_AGES or clean == "gt_100":
            return 0.85
        return 0.70

    if plan == "anonymous":
        if clean == "gt_100":
            return 0.70
        return 0.50

    # plan == "free" (or unknown fallback)
    if age not in _NEW_AGES or clean in {"11_100", "gt_100"}:
        return 0.70
    return 0.50


def _is_severe_leaky_bucket_overflow(
    window: dict[str, Any],
    results: list[HeuristicResult],
    severe_overflow_count: int = 3,
) -> bool:
    overflows = int(window["fanout_scan"]["leaky_bucket_overflows"])
    if overflows >= severe_overflow_count:
        return True
    for res in results:
        if res.rule_id == "H_DST_IP_LEAKY_BUCKET" and res.fired and res.margin <= -0.5:
            return True
    return False


def _derive_barred_patterns(
    band: EnforcementBand,
    suggested_patterns: list[str],
    safety_fuse_tripped: bool,
) -> list[str]:
    patterns: list[str] = []
    seen: set[str] = set()

    def _add(pat: str) -> None:
        if pat in _ALLOWED_BARRED_PATTERNS and pat not in seen:
            seen.add(pat)
            patterns.append(pat)

    if safety_fuse_tripped:
        _add("dst_ip_flood")

    if band == EnforcementBand.FULL_EGRESS:
        return patterns

    if band == EnforcementBand.THROTTLE_WEB_ONLY:
        _add("non_80_443_ports")
        _add("direct_raw_ip")
    elif band in {EnforcementBand.CURATED_ALLOWLIST, EnforcementBand.CUT_AND_ESCALATE}:
        _add("non_allowlist_egress")
        _add("non_80_443_ports")
        _add("direct_raw_ip")

    for pat in suggested_patterns:
        _add(pat)

    return patterns


@dataclass
class TrustState:
    """Mutable per-VM continuous EMA trust state."""

    vm_id: str
    trust_prior_t0: float
    trust_ema_tt: float
    last_instant_st: float
    band: EnforcementBand
    windows_seen: int = 0
    safety_fuse_tripped: bool = False
    last_window_ms: int = 0


@dataclass(frozen=True, slots=True)
class TrustUpdate:
    """Snapshot returned after updating a VM's EMA trust state on one window."""

    vm_id: str
    trust_prior_t0: float
    trust_instant_st: float
    trust_ema_tt: float
    band: EnforcementBand
    safety_fuse_tripped: bool
    tier2_escalated: bool
    barred_patterns: list[str]
    scoring_result: ScoringResult
    realtime_verdict: dict[str, Any]


class TrustTracker:
    """Maintains per-VM EMA Trust State ``T_t = alpha * T_{t-1} + (1 - alpha) * s_t``."""

    def __init__(
        self,
        scorer: Tier1Scorer | None = None,
        *,
        alpha: float = 0.70,
        severe_overflow_count: int = 3,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.scorer = scorer or Tier1Scorer()
        self.alpha = float(alpha)
        self.severe_overflow_count = int(severe_overflow_count)
        self._states: dict[str, TrustState] = {}

    def get_state(self, vm_id: str) -> TrustState | None:
        return self._states.get(vm_id)

    def reset(self, vm_id: str | None = None) -> None:
        if vm_id is None:
            self._states.clear()
        else:
            self._states.pop(vm_id, None)

    def snapshot_all(self) -> dict[str, TrustState]:
        return dict(self._states)

    def update(
        self,
        window: dict[str, Any],
        scoring_result: ScoringResult | None = None,
        *,
        mutate_window: bool = True,
    ) -> TrustUpdate:
        """Score a TelemetryWindow (if needed), update EMA trust, and build realtime_verdict."""
        vm_id = str(window["envelope"]["vm_id"])
        window_ms = int(window["envelope"]["window_start_ms"])

        if scoring_result is None:
            scoring_result = self.scorer.score_window(window)

        s_t = _clip01(scoring_result.s_t)
        state = self._states.get(vm_id)
        if state is None:
            t_0 = prior_from_tenant(window.get("tenant_context"))
            t_prev = t_0
            windows_seen = 0
        else:
            t_0 = state.trust_prior_t0
            t_prev = state.trust_ema_tt
            windows_seen = state.windows_seen

        t_t = _clip01(self.alpha * t_prev + (1.0 - self.alpha) * s_t)
        band = band_from_trust(t_t)

        safety_fuse = _is_severe_leaky_bucket_overflow(
            window,
            scoring_result.heuristic_eval.results,
            severe_overflow_count=self.severe_overflow_count,
        )
        barred_patterns = _derive_barred_patterns(
            band,
            scoring_result.heuristic_eval.suggested_barred_patterns,
            safety_fuse,
        )
        tier2_escalated = band == EnforcementBand.CUT_AND_ESCALATE

        self._states[vm_id] = TrustState(
            vm_id=vm_id,
            trust_prior_t0=t_0,
            trust_ema_tt=t_t,
            last_instant_st=s_t,
            band=band,
            windows_seen=windows_seen + 1,
            safety_fuse_tripped=safety_fuse,
            last_window_ms=window_ms,
        )

        verdict: dict[str, Any] = {
            "enforcement_band": band.value,
            "trust_prior_t0": round(t_0, 6),
            "trust_instant_st": round(s_t, 6),
            "trust_ema_tt": round(t_t, 6),
            "ema_alpha": round(self.alpha, 6),
            "ml_abuse_prob": round(_clip01(scoring_result.p_abuse), 6),
            "tier2_escalated": tier2_escalated,
            "barred_patterns": barred_patterns,
            "triggered_heuristics": list(scoring_result.heuristic_eval.triggered_ids),
            "min_heuristic_margin": round(scoring_result.heuristic_eval.min_margin, 6),
        }

        if mutate_window:
            window["realtime_verdict"] = verdict

        return TrustUpdate(
            vm_id=vm_id,
            trust_prior_t0=t_0,
            trust_instant_st=s_t,
            trust_ema_tt=t_t,
            band=band,
            safety_fuse_tripped=safety_fuse,
            tier2_escalated=tier2_escalated,
            barred_patterns=barred_patterns,
            scoring_result=scoring_result,
            realtime_verdict=verdict,
        )

    def evaluate_trajectory(
        self,
        windows: list[dict[str, Any]],
        *,
        mutate_windows: bool = True,
    ) -> list[TrustUpdate]:
        """Score and update trust sequentially across a trajectory of windows."""
        if not windows:
            return []
        scoring_results = self.scorer.score_batch(windows)
        updates: list[TrustUpdate] = []
        for win, res in zip(windows, scoring_results):
            updates.append(self.update(win, res, mutate_window=mutate_windows))
        return updates
