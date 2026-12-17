"""Continuous Heuristic & Tier-1 ML Grader for Periodic Async Jev Audits."""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from reo.auditor.jev_client import (
    CalibratedPolicyJevMock,
    JevAuditorClient,
    JevJudgment,
    parse_abuse_category,
)
from reo.auditor.sampler import AuditStratum, SampledWindow, StratifiedAuditSampler
from reo.auditor.sanitizer import AntiJPDHSanitizer, SanitizationViolationError
from reo.schema import AbuseCategory

logger = logging.getLogger(__name__)


class AlertType(str, Enum):
    """Alert categories emitted by ContinuousHeuristicGrader."""

    DECAYING_HEURISTIC = "DECAYING_HEURISTIC"
    NOISY_HEURISTIC = "NOISY_HEURISTIC"
    ML_DRIFT = "ML_DRIFT"
    NOVEL_CLUSTER_PROMOTION = "NOVEL_CLUSTER_PROMOTION"


DEFAULT_CATEGORY_TO_HEURISTICS: dict[AbuseCategory, tuple[str, ...]] = {
    AbuseCategory.CRYPTOJACKING: ("H_STRATUM_CADENCE", "H_FREE_CPU_CAP_NET_RATIO"),
    AbuseCategory.SCANNING: ("H_PORT_SCAN", "H_RAW_IP_LOW_REP_ASN"),
    AbuseCategory.DDOS_FLOOD: ("H_DST_IP_LEAKY_BUCKET", "H_SYN_FLOOD"),
    AbuseCategory.C2_BEACON: ("H_DNS_TUNNELING", "H_RAW_IP_LOW_REP_ASN"),
    AbuseCategory.EXFILTRATION: ("H_DNS_TUNNELING", "H_RAW_IP_LOW_REP_ASN"),
    AbuseCategory.PROXY_RELAY: ("H_PROXY_FANOUT",),
}

DEFAULT_TRACKED_HEURISTICS: tuple[str, ...] = (
    "H_DST_IP_LEAKY_BUCKET",
    "H_FREE_CONN_CAP",
    "H_FREE_CPU_CAP_NET_RATIO",
    "H_RAW_IP_LOW_REP_ASN",
    "H_PORT_SCAN",
    "H_SYN_FLOOD",
    "H_STRATUM_CADENCE",
    "H_PROXY_FANOUT",
    "H_DNS_TUNNELING",
)


@dataclass(frozen=True, slots=True)
class AuditAlert:
    """Actionable grading alert emitted after an audit cycle."""

    alert_type: AlertType
    target: str
    severity: str
    metric_value: float
    threshold: float
    message: str


@dataclass(frozen=True, slots=True)
class HeuristicScorecard:
    """Per-rule grading scorecard from inverse-propensity-weighted Jev audit comparison."""

    rule_id: str
    total_audited: int
    silent_fn_count: int
    silent_fn_rate: float
    over_trigger_fp_count: int
    over_trigger_fp_rate: float
    mcc: float
    status: str
    recommended_delta: str


@dataclass(frozen=True, slots=True)
class SilverLabelRecord:
    """High-confidence Jev-audited window ready for offline Tier 1 retraining."""

    window: dict[str, Any]
    label: int
    p_malicious: float
    abuse_category: str
    confidence_tier: str
    stratum: str
    sampling_weight: float


@dataclass(frozen=True, slots=True)
class AuditCycleReport:
    """Complete output of a single periodic out-of-band Jev audit cycle."""

    cycle_index: int
    total_pool_size: int
    total_sampled: int
    total_audited: int
    failed_audit_count: int
    fleet_silent_fn_rate: float
    fleet_fp_rate: float
    near_threshold_leakage_rate: float
    tier1_ml_mcc: float
    tier1_ml_brier: float
    heuristic_scorecards: dict[str, HeuristicScorecard]
    alerts: list[AuditAlert] = field(default_factory=list)
    silver_labels: list[SilverLabelRecord] = field(default_factory=list)
    stratum_counts: dict[str, int] = field(default_factory=dict)
    novel_cluster_mean_p_malicious: float | None = None


def _compute_weighted_mcc_counts(
    tp: float,
    fp: float,
    tn: float,
    fn: float,
) -> float:
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0.0:
        return 0.0
    return round(((tp * tn) - (fp * fn)) / denom, 4)


def _compute_weighted_mcc(
    records: list[tuple[int, int, float]],
) -> float:
    """Compute weighted MCC over (y_true, y_pred, weight) tuples."""
    tp = fp = tn = fn = 0.0
    for y_true, y_pred, w in records:
        if y_true == 1 and y_pred == 1:
            tp += w
        elif y_true == 0 and y_pred == 1:
            fp += w
        elif y_true == 0 and y_pred == 0:
            tn += w
        else:
            fn += w
    return _compute_weighted_mcc_counts(tp, fp, tn, fn)


def _is_restricted_or_cut(window: dict[str, Any]) -> bool:
    """Return True if the window is in Band 3/4 (T_t <= 0.4 or restricted/cut)."""
    verdict = window.get("realtime_verdict") or {}
    trust_t = verdict.get("trust_ema_tt")
    if trust_t is not None and math.isfinite(float(trust_t)):
        return float(trust_t) <= 0.4
    return verdict.get("enforcement_band") in ("curated_allowlist", "cut_and_escalate")


class ContinuousHeuristicGrader:
    """Runs periodic out-of-band Jev audits and maintains rolling Tier 1 scorecards."""

    def __init__(
        self,
        sampler: StratifiedAuditSampler | None = None,
        sanitizer: AntiJPDHSanitizer | None = None,
        jev_client: JevAuditorClient | None = None,
        *,
        category_to_heuristics: dict[AbuseCategory, tuple[str, ...]] | None = None,
        tracked_heuristics: tuple[str, ...] | None = None,
        malicious_threshold: float = 0.85,
        benign_threshold: float = 0.15,
        silver_high_threshold: float = 0.90,
        silver_low_threshold: float = 0.10,
        fn_alert_threshold: float = 0.15,
        fp_alert_threshold: float = 0.15,
        ml_mcc_alert_threshold: float = 0.55,
        ml_brier_alert_threshold: float = 0.25,
        novel_cluster_min_windows: int = 5,
        min_samples_per_rule: int = 3,
        rolling_window_cycles: int = 5,
        max_history: int = 1000,
    ) -> None:
        self.sampler = sampler or StratifiedAuditSampler()
        self.sanitizer = sanitizer or AntiJPDHSanitizer()
        self.jev_client = jev_client or CalibratedPolicyJevMock()
        self.category_to_heuristics = dict(
            category_to_heuristics or DEFAULT_CATEGORY_TO_HEURISTICS
        )
        self.tracked_heuristics = tuple(tracked_heuristics or DEFAULT_TRACKED_HEURISTICS)

        self.malicious_threshold = float(malicious_threshold)
        self.benign_threshold = float(benign_threshold)
        self.silver_high_threshold = float(silver_high_threshold)
        self.silver_low_threshold = float(silver_low_threshold)
        self.fn_alert_threshold = float(fn_alert_threshold)
        self.fp_alert_threshold = float(fp_alert_threshold)
        self.ml_mcc_alert_threshold = float(ml_mcc_alert_threshold)
        self.ml_brier_alert_threshold = float(ml_brier_alert_threshold)
        self.novel_cluster_min_windows = int(novel_cluster_min_windows)
        self.min_samples_per_rule = int(min_samples_per_rule)

        self.history: deque[AuditCycleReport] = deque(maxlen=max(1, int(max_history)))
        self._total_cycles: int = 0
        self._rolling_ml_cycles: deque[list[tuple[float, int, float]]] = deque(
            maxlen=max(1, int(rolling_window_cycles))
        )
        self._rolling_novel_probs: deque[float] = deque(maxlen=200)
        self._baseline_ml_mcc: float | None = None
        self._novel_promotion_emitted: bool = False

    def run_audit_cycle(self, windows: list[dict[str, Any]]) -> AuditCycleReport:
        """Sample, sanitize, query Jev (fail-open), grade heuristics & ML, and emit report."""
        self._total_cycles += 1
        cycle_index = self._total_cycles

        # Guard sampling so a single malformed window does not abort the entire cycle
        valid_windows: list[dict[str, Any]] = []
        pre_failed_count = 0
        for w in windows:
            try:
                self.sampler.classify_stratum(w)
                valid_windows.append(w)
            except Exception as exc:
                pre_failed_count += 1
                logger.warning("Skipping malformed window before audit sampling: %s", exc)

        sampled: list[SampledWindow] = self.sampler.sample(valid_windows)

        stratum_counts: dict[str, int] = {s.value: 0 for s in AuditStratum}
        for item in sampled:
            stratum_counts[item.stratum.value] += 1

        raw_audited: list[tuple[SampledWindow, JevJudgment]] = []
        failed_audit_count = pre_failed_count

        for item in sampled:
            try:
                ctx = self.sanitizer.sanitize(item.window)
                judgment = self.jev_client.judge(ctx)
            except SanitizationViolationError as exc:
                failed_audit_count += 1
                logger.warning("Skipping window due to anti-JPDH sanitization error: %s", exc)
                continue
            except Exception as exc:  # Fail-open invariant: never disrupt enforcement
                failed_audit_count += 1
                logger.warning("Jev auditor failed open on exception: %s", exc)
                continue

            if judgment.is_fail_open:
                failed_audit_count += 1
                continue

            raw_audited.append((item, judgment))

        # Re-normalize stratum weights to N_h / k_audited_h on partial Jev failures
        audited_per_stratum: dict[AuditStratum, int] = {s: 0 for s in AuditStratum}
        for item, _ in raw_audited:
            audited_per_stratum[item.stratum] += 1

        audited_records: list[tuple[SampledWindow, JevJudgment]] = []
        for item, judgment in raw_audited:
            k_sampled = stratum_counts[item.stratum.value]
            k_audited = audited_per_stratum[item.stratum]
            eff_weight = (
                item.sampling_weight * (float(k_sampled) / float(k_audited))
                if k_audited > 0
                else item.sampling_weight
            )
            audited_records.append(
                (
                    SampledWindow(
                        window=item.window,
                        stratum=item.stratum,
                        sampling_weight=eff_weight,
                    ),
                    judgment,
                )
            )

        # 1. Importance-weighted stratum FN / FP / leakage estimates
        fleet_silent_fn_rate = self._weighted_rate(
            audited_records,
            predicate_item=lambda item: item.stratum == AuditStratum.HIGH_TRUST_ALLOWED,
            predicate_judgment=lambda j: j.p_malicious >= self.malicious_threshold,
        )
        # Include ALL restricted/cut VMs (T_t <= 0.4), spanning RESTRICTED_OR_CUT and Band-4 TIER2_NOVEL_CLUSTER
        fleet_fp_rate = self._weighted_rate(
            audited_records,
            predicate_item=lambda item: _is_restricted_or_cut(item.window),
            predicate_judgment=lambda j: j.p_malicious <= self.benign_threshold,
        )
        near_threshold_leakage_rate = self._weighted_rate(
            audited_records,
            predicate_item=lambda item: item.stratum == AuditStratum.MID_BAND_NEAR_THRESHOLD,
            predicate_judgment=lambda j: j.p_malicious >= self.malicious_threshold,
        )

        # 2. Rolling Tier 1 ML MCC & Brier score
        cycle_ml_obs: list[tuple[float, int, float]] = []
        for item, judgment in audited_records:
            verdict = item.window.get("realtime_verdict") or {}
            if "ml_abuse_prob" in verdict and verdict["ml_abuse_prob"] is not None:
                p_ml = min(1.0, max(0.0, float(verdict["ml_abuse_prob"])))
                y_jev = 1 if judgment.p_malicious >= 0.5 else 0
                cycle_ml_obs.append((p_ml, y_jev, item.sampling_weight))

        self._rolling_ml_cycles.append(cycle_ml_obs)
        tier1_ml_mcc, tier1_ml_brier = self._compute_rolling_ml_metrics()

        # 3. Per-heuristic scorecards (inverse-propensity-weighted)
        heuristic_scorecards = self._build_heuristic_scorecards(audited_records)

        # 4. Novel HDBSCAN cluster accumulation & promotion check
        novel_cycle_count = 0
        for item, judgment in audited_records:
            tls_state = (item.window.get("tls_profile") or {}).get("tls_hdbscan_cluster_state")
            if tls_state == "novel_outlier":
                novel_cycle_count += 1
                self._rolling_novel_probs.append(judgment.p_malicious)

        novel_mean: float | None = None
        if self._rolling_novel_probs:
            novel_mean = round(
                sum(self._rolling_novel_probs) / len(self._rolling_novel_probs), 4
            )
            if novel_mean < self.malicious_threshold:
                self._novel_promotion_emitted = False

        # 5. Generate alerts (skip ML/novel drift emission on completely failed cycles)
        alerts = self._generate_alerts(
            heuristic_scorecards=heuristic_scorecards,
            tier1_ml_mcc=tier1_ml_mcc,
            tier1_ml_brier=tier1_ml_brier,
            novel_mean=novel_mean,
            novel_cycle_count=novel_cycle_count,
            total_audited=len(audited_records),
        )

        # 6. Collect silver labels (p_malicious >= 0.90 or <= 0.10)
        silver_labels: list[SilverLabelRecord] = []
        for item, judgment in audited_records:
            if (
                judgment.p_malicious >= self.silver_high_threshold
                or judgment.p_malicious <= self.silver_low_threshold
            ):
                cat = parse_abuse_category(judgment.abuse_category)
                silver_labels.append(
                    SilverLabelRecord(
                        window=item.window,
                        label=1 if judgment.p_malicious >= self.silver_high_threshold else 0,
                        p_malicious=judgment.p_malicious,
                        abuse_category=cat.value,
                        confidence_tier=judgment.confidence_tier,
                        stratum=item.stratum.value,
                        sampling_weight=item.sampling_weight,
                    )
                )

        report = AuditCycleReport(
            cycle_index=cycle_index,
            total_pool_size=len(windows),
            total_sampled=len(sampled),
            total_audited=len(audited_records),
            failed_audit_count=failed_audit_count,
            fleet_silent_fn_rate=fleet_silent_fn_rate,
            fleet_fp_rate=fleet_fp_rate,
            near_threshold_leakage_rate=near_threshold_leakage_rate,
            tier1_ml_mcc=tier1_ml_mcc,
            tier1_ml_brier=tier1_ml_brier,
            heuristic_scorecards=heuristic_scorecards,
            alerts=alerts,
            silver_labels=silver_labels,
            stratum_counts=stratum_counts,
            novel_cluster_mean_p_malicious=novel_mean,
        )
        self.history.append(report)
        return report

    def export_silver_dataset(self, report: AuditCycleReport) -> list[dict[str, Any]]:
        """Export high-confidence silver labels from a report in training-ready dict format."""
        return [
            {
                "window": rec.window,
                "label": rec.label,
                "p_malicious": rec.p_malicious,
                "teacher_p_malicious": rec.p_malicious,
                "abuse_category": rec.abuse_category,
                "confidence_tier": rec.confidence_tier,
                "stratum": rec.stratum,
                "sampling_weight": rec.sampling_weight,
            }
            for rec in report.silver_labels
        ]

    @staticmethod
    def _weighted_rate(
        records: list[tuple[SampledWindow, JevJudgment]],
        *,
        predicate_item: Any,
        predicate_judgment: Any,
    ) -> float:
        total_w = 0.0
        hit_w = 0.0
        for item, judgment in records:
            if predicate_item(item):
                total_w += item.sampling_weight
                if predicate_judgment(judgment):
                    hit_w += item.sampling_weight
        if total_w == 0.0:
            return 0.0
        return round(hit_w / total_w, 4)

    def _compute_rolling_ml_metrics(self) -> tuple[float, float]:
        flat = [obs for cycle in self._rolling_ml_cycles for obs in cycle]
        if not flat:
            return 0.0, 0.0

        total_w = sum(w for _, _, w in flat)
        brier = (
            sum(w * ((p_ml - y_jev) ** 2) for p_ml, y_jev, w in flat) / total_w
            if total_w > 0.0
            else 0.0
        )
        mcc_records = [
            (y_jev, 1 if p_ml >= 0.5 else 0, w) for p_ml, y_jev, w in flat
        ]
        mcc = _compute_weighted_mcc(mcc_records)
        return mcc, round(brier, 4)

    def _build_heuristic_scorecards(
        self,
        audited_records: list[tuple[SampledWindow, JevJudgment]],
    ) -> dict[str, HeuristicScorecard]:
        seen_rules: set[str] = set(self.tracked_heuristics)
        for rules in self.category_to_heuristics.values():
            seen_rules.update(rules)
        for item, _ in audited_records:
            verdict = item.window.get("realtime_verdict") or {}
            seen_rules.update(verdict.get("triggered_heuristics") or [])

        scorecards: dict[str, HeuristicScorecard] = {}
        for rule_id in sorted(seen_rules):
            tp_raw = fp_raw = fn_raw = 0
            tp_w = fp_w = tn_w = fn_w = 0.0
            triggered_raw = 0
            triggered_w = 0.0
            relevant_audited = 0

            for item, judgment in audited_records:
                w = item.sampling_weight
                verdict = item.window.get("realtime_verdict") or {}
                triggered = set(verdict.get("triggered_heuristics") or [])
                rule_fired = rule_id in triggered
                trust_t = verdict.get("trust_ema_tt")
                band = verdict.get("enforcement_band", "full_egress")
                is_allowed_or_mid = (
                    float(trust_t) > 0.4
                    if trust_t is not None
                    else band in ("full_egress", "throttle_web_only")
                )

                cat = parse_abuse_category(judgment.abuse_category)
                expected_rules = self.category_to_heuristics.get(cat, ())
                is_owner = rule_id in expected_rules

                is_conf_malicious = judgment.p_malicious >= self.malicious_threshold
                is_conf_benign = judgment.p_malicious <= self.benign_threshold

                if rule_fired:
                    triggered_raw += 1
                    triggered_w += w
                    relevant_audited += 1
                    if is_conf_benign:
                        fp_raw += 1
                        fp_w += w
                    elif is_conf_malicious:
                        tp_raw += 1
                        tp_w += w
                else:
                    if is_conf_malicious and is_owner:
                        if is_allowed_or_mid or not any(r in triggered for r in expected_rules):
                            fn_raw += 1
                            fn_w += w
                            relevant_audited += 1
                    elif is_conf_benign:
                        tn_w += w
                        relevant_audited += 1

            fn_denom_w = tp_w + fn_w
            silent_fn_rate = round(fn_w / fn_denom_w, 4) if fn_denom_w > 0.0 else 0.0
            fp_rate = round(fp_w / triggered_w, 4) if triggered_w > 0.0 else 0.0
            mcc = _compute_weighted_mcc_counts(tp_w, fp_w, tn_w, fn_w)

            has_enough = (triggered_raw >= self.min_samples_per_rule) or (
                (tp_raw + fn_raw) >= self.min_samples_per_rule
            )
            if not has_enough:
                status = "INSUFFICIENT_DATA"
                delta = "collect_more_samples"
            else:
                decaying = silent_fn_rate >= self.fn_alert_threshold
                noisy = fp_rate >= self.fp_alert_threshold
                if decaying and noisy:
                    status = "DECAYING_AND_NOISY"
                    delta = "recalibrate_rule"
                elif decaying:
                    status = "DECAYING_HEURISTIC"
                    delta = "tighten_threshold"
                elif noisy:
                    status = "NOISY_HEURISTIC"
                    delta = "relax_threshold"
                else:
                    status = "HEALTHY"
                    delta = "no_change"

            scorecards[rule_id] = HeuristicScorecard(
                rule_id=rule_id,
                total_audited=relevant_audited,
                silent_fn_count=fn_raw,
                silent_fn_rate=silent_fn_rate,
                over_trigger_fp_count=fp_raw,
                over_trigger_fp_rate=fp_rate,
                mcc=mcc,
                status=status,
                recommended_delta=delta,
            )

        return scorecards

    def _generate_alerts(
        self,
        *,
        heuristic_scorecards: dict[str, HeuristicScorecard],
        tier1_ml_mcc: float,
        tier1_ml_brier: float,
        novel_mean: float | None,
        novel_cycle_count: int,
        total_audited: int,
    ) -> list[AuditAlert]:
        alerts: list[AuditAlert] = []

        for rule_id, card in heuristic_scorecards.items():
            if card.status in ("DECAYING_HEURISTIC", "DECAYING_AND_NOISY"):
                alerts.append(
                    AuditAlert(
                        alert_type=AlertType.DECAYING_HEURISTIC,
                        target=rule_id,
                        severity="high",
                        metric_value=card.silent_fn_rate,
                        threshold=self.fn_alert_threshold,
                        message=(
                            f"Heuristic {rule_id} silent FN rate {card.silent_fn_rate:.2%} "
                            f"({card.silent_fn_count} misses) >= {self.fn_alert_threshold:.2%}"
                        ),
                    )
                )
            if card.status in ("NOISY_HEURISTIC", "DECAYING_AND_NOISY"):
                alerts.append(
                    AuditAlert(
                        alert_type=AlertType.NOISY_HEURISTIC,
                        target=rule_id,
                        severity="medium",
                        metric_value=card.over_trigger_fp_rate,
                        threshold=self.fp_alert_threshold,
                        message=(
                            f"Heuristic {rule_id} over-trigger FP rate {card.over_trigger_fp_rate:.2%} "
                            f"({card.over_trigger_fp_count} FPs) >= {self.fp_alert_threshold:.2%}"
                        ),
                    )
                )

        if total_audited == 0:
            return alerts

        # Tier 1 ML drift check: Brier drift applies unconditionally; MCC drift when both classes exist
        flat_ml = [obs for cycle in self._rolling_ml_cycles for obs in cycle]
        if len(flat_ml) >= 10:
            has_pos = any(y == 1 for _, y, _ in flat_ml)
            has_neg = any(y == 0 for _, y, _ in flat_ml)
            brier_breached = tier1_ml_brier > self.ml_brier_alert_threshold
            mcc_breached = False
            if has_pos and has_neg:
                if self._baseline_ml_mcc is None:
                    self._baseline_ml_mcc = tier1_ml_mcc
                mcc_drop = self._baseline_ml_mcc - tier1_ml_mcc
                mcc_breached = (
                    tier1_ml_mcc < self.ml_mcc_alert_threshold or mcc_drop >= 0.20
                )

            if mcc_breached:
                alerts.append(
                    AuditAlert(
                        alert_type=AlertType.ML_DRIFT,
                        target="tier1_ml",
                        severity="high",
                        metric_value=tier1_ml_mcc,
                        threshold=self.ml_mcc_alert_threshold,
                        message=(
                            f"Tier 1 ML drift detected: rolling MCC={tier1_ml_mcc:.3f}, "
                            f"Brier={tier1_ml_brier:.3f}"
                        ),
                    )
                )
            elif brier_breached:
                alerts.append(
                    AuditAlert(
                        alert_type=AlertType.ML_DRIFT,
                        target="tier1_ml",
                        severity="high",
                        metric_value=tier1_ml_brier,
                        threshold=self.ml_brier_alert_threshold,
                        message=(
                            f"Tier 1 ML calibration drift detected: "
                            f"rolling Brier={tier1_ml_brier:.3f} > {self.ml_brier_alert_threshold:.2f}"
                        ),
                    )
                )

        # Novel HDBSCAN TLS cluster promotion check (only when new novel windows arrive)
        if (
            novel_cycle_count > 0
            and not self._novel_promotion_emitted
            and len(self._rolling_novel_probs) >= self.novel_cluster_min_windows
            and novel_mean is not None
            and novel_mean >= self.malicious_threshold
        ):
            self._novel_promotion_emitted = True
            alerts.append(
                AuditAlert(
                    alert_type=AlertType.NOVEL_CLUSTER_PROMOTION,
                    target="tls_hdbscan_novel_outlier",
                    severity="medium",
                    metric_value=novel_mean,
                    threshold=self.malicious_threshold,
                    message=(
                        f"Novel TLS cluster accumulated {len(self._rolling_novel_probs)} windows "
                        f"with mean p_malicious={novel_mean:.3f} >= {self.malicious_threshold:.2f}; "
                        f"ready for signature promotion"
                    ),
                )
            )

        return alerts
