"""Continuous Heuristic & Tier-1 ML Grader for Periodic Async Jev Audits."""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from reo.auditor.jev_client import CalibratedPolicyJevMock, JevAuditorClient, JevJudgment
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
    """Per-rule grading scorecard from Jev audit comparison."""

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


def _compute_mcc(tp: int, fp: int, tn: int, fn: int) -> float:
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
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
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0.0:
        return 0.0
    return round(((tp * tn) - (fp * fn)) / denom, 4)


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

        self.history: list[AuditCycleReport] = []
        self._rolling_ml_cycles: deque[list[tuple[float, int, float]]] = deque(
            maxlen=max(1, int(rolling_window_cycles))
        )
        self._rolling_novel_probs: deque[float] = deque(maxlen=200)
        self._baseline_ml_mcc: float | None = None

    def run_audit_cycle(self, windows: list[dict[str, Any]]) -> AuditCycleReport:
        """Sample, sanitize, query Jev (fail-open), grade heuristics & ML, and emit report."""
        cycle_index = len(self.history) + 1
        sampled: list[SampledWindow] = self.sampler.sample(windows)

        stratum_counts: dict[str, int] = {s.value: 0 for s in AuditStratum}
        for item in sampled:
            stratum_counts[item.stratum.value] += 1

        audited_records: list[tuple[SampledWindow, JevJudgment]] = []
        failed_audit_count = 0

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

            audited_records.append((item, judgment))

        # 1. Importance-weighted stratum FN / FP / leakage estimates
        fleet_silent_fn_rate = self._weighted_rate(
            audited_records,
            stratum=AuditStratum.HIGH_TRUST_ALLOWED,
            predicate=lambda j: j.p_malicious >= self.malicious_threshold,
        )
        fleet_fp_rate = self._weighted_rate(
            audited_records,
            stratum=AuditStratum.RESTRICTED_OR_CUT,
            predicate=lambda j: j.p_malicious <= self.benign_threshold,
        )
        near_threshold_leakage_rate = self._weighted_rate(
            audited_records,
            stratum=AuditStratum.MID_BAND_NEAR_THRESHOLD,
            predicate=lambda j: j.p_malicious >= self.malicious_threshold,
        )

        # 2. Rolling Tier 1 ML MCC & Brier score
        cycle_ml_obs: list[tuple[float, int, float]] = []
        for item, judgment in audited_records:
            verdict = item.window.get("realtime_verdict") or {}
            if "ml_abuse_prob" in verdict and verdict["ml_abuse_prob"] is not None:
                p_ml = min(1.0, max(0.0, float(verdict["ml_abuse_prob"])))
                y_jev = 1 if judgment.p_malicious >= 0.5 else 0
                cycle_ml_obs.append((p_ml, y_jev, item.sampling_weight))

        if cycle_ml_obs:
            self._rolling_ml_cycles.append(cycle_ml_obs)

        tier1_ml_mcc, tier1_ml_brier = self._compute_rolling_ml_metrics()

        # 3. Per-heuristic scorecards
        heuristic_scorecards = self._build_heuristic_scorecards(audited_records)

        # 4. Novel HDBSCAN cluster accumulation & promotion check
        novel_cycle_probs: list[float] = []
        for item, judgment in audited_records:
            tls_state = (item.window.get("tls_profile") or {}).get("tls_hdbscan_cluster_state")
            if tls_state == "novel_outlier":
                novel_cycle_probs.append(judgment.p_malicious)
                self._rolling_novel_probs.append(judgment.p_malicious)

        novel_mean: float | None = None
        if self._rolling_novel_probs:
            novel_mean = round(
                sum(self._rolling_novel_probs) / len(self._rolling_novel_probs), 4
            )

        # 5. Generate alerts
        alerts = self._generate_alerts(
            heuristic_scorecards=heuristic_scorecards,
            tier1_ml_mcc=tier1_ml_mcc,
            tier1_ml_brier=tier1_ml_brier,
            novel_mean=novel_mean,
        )

        # 6. Collect silver labels (p_malicious >= 0.90 or <= 0.10)
        silver_labels: list[SilverLabelRecord] = []
        for item, judgment in audited_records:
            if (
                judgment.p_malicious >= self.silver_high_threshold
                or judgment.p_malicious <= self.silver_low_threshold
            ):
                cat_str = (
                    judgment.abuse_category.value
                    if isinstance(judgment.abuse_category, AbuseCategory)
                    else str(judgment.abuse_category)
                )
                silver_labels.append(
                    SilverLabelRecord(
                        window=item.window,
                        label=1 if judgment.p_malicious >= self.silver_high_threshold else 0,
                        p_malicious=judgment.p_malicious,
                        abuse_category=cat_str,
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
        stratum: AuditStratum,
        predicate: Any,
    ) -> float:
        total_w = 0.0
        hit_w = 0.0
        for item, judgment in records:
            if item.stratum == stratum:
                total_w += item.sampling_weight
                if predicate(judgment):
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
            tp = fp = tn = fn = 0
            triggered_total = 0
            relevant_audited = 0

            for item, judgment in audited_records:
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

                cat = (
                    judgment.abuse_category
                    if isinstance(judgment.abuse_category, AbuseCategory)
                    else AbuseCategory(str(judgment.abuse_category))
                )
                expected_rules = self.category_to_heuristics.get(cat, ())
                is_owner = rule_id in expected_rules

                is_conf_malicious = judgment.p_malicious >= self.malicious_threshold
                is_conf_benign = judgment.p_malicious <= self.benign_threshold
                is_mal_binary = judgment.p_malicious >= 0.5

                if rule_fired:
                    triggered_total += 1
                    relevant_audited += 1
                    if is_conf_benign:
                        fp += 1
                    elif is_mal_binary:
                        tp += 1
                else:
                    if is_conf_malicious and is_owner:
                        # Count as silent FN if window slipped past restriction or no owner rule fired
                        if is_allowed_or_mid or not any(r in triggered for r in expected_rules):
                            fn += 1
                            relevant_audited += 1
                    elif is_conf_benign:
                        tn += 1
                        relevant_audited += 1

            fn_denom = tp + fn
            silent_fn_rate = round(fn / fn_denom, 4) if fn_denom > 0 else 0.0
            fp_rate = round(fp / triggered_total, 4) if triggered_total > 0 else 0.0
            mcc = _compute_mcc(tp, fp, tn, fn)

            has_enough = (triggered_total >= self.min_samples_per_rule) or (
                fn_denom >= self.min_samples_per_rule
            )
            if not has_enough:
                status = "INSUFFICIENT_DATA"
                delta = "collect_more_samples"
            elif silent_fn_rate >= self.fn_alert_threshold and fp_rate >= self.fp_alert_threshold:
                status = "DECAYING_HEURISTIC"
                delta = "recalibrate_rule"
            elif silent_fn_rate >= self.fn_alert_threshold:
                status = "DECAYING_HEURISTIC"
                delta = "tighten_threshold"
            elif fp_rate >= self.fp_alert_threshold:
                status = "NOISY_HEURISTIC"
                delta = "relax_threshold"
            else:
                status = "HEALTHY"
                delta = "no_change"

            scorecards[rule_id] = HeuristicScorecard(
                rule_id=rule_id,
                total_audited=relevant_audited,
                silent_fn_count=fn,
                silent_fn_rate=silent_fn_rate,
                over_trigger_fp_count=fp,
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
    ) -> list[AuditAlert]:
        alerts: list[AuditAlert] = []

        for rule_id, card in heuristic_scorecards.items():
            if card.status == "DECAYING_HEURISTIC":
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
            elif card.status == "NOISY_HEURISTIC":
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

        # Tier 1 ML drift check
        flat_ml = [obs for cycle in self._rolling_ml_cycles for obs in cycle]
        if len(flat_ml) >= 10:
            has_pos = any(y == 1 for _, y, _ in flat_ml)
            has_neg = any(y == 0 for _, y, _ in flat_ml)
            if has_pos and has_neg:
                if self._baseline_ml_mcc is None:
                    self._baseline_ml_mcc = tier1_ml_mcc
                mcc_drop = self._baseline_ml_mcc - tier1_ml_mcc
                if (
                    tier1_ml_mcc < self.ml_mcc_alert_threshold
                    or tier1_ml_brier > self.ml_brier_alert_threshold
                    or mcc_drop >= 0.20
                ):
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

        # Novel HDBSCAN TLS cluster promotion check
        if (
            len(self._rolling_novel_probs) >= self.novel_cluster_min_windows
            and novel_mean is not None
            and novel_mean >= self.malicious_threshold
        ):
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
