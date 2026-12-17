"""Reo offline anti-leakage auditing, split discipline, Tier 1 training, and SecJev distillation."""

from reo.training.leakage import (
    FeatureLeakageResult,
    LeakageGateError,
    LeakageReport,
    PairwiseLeakageResult,
    audit_feature_leakage,
    audit_pairwise_leakage,
    compute_leakage_score,
)
from reo.training.splits import (
    fold_local_smote,
    leave_one_abuse_class_out_splits,
    temporal_holdout_split,
)
from reo.training.train_tier1 import (
    EvaluationMetrics,
    LatencyBenchmark,
    TrainingResult,
    UnseenAttackFoldResult,
    benchmark_tier1_cpu_latency,
    evaluate_predictions,
    train_and_validate_tier1,
)

__all__ = [
    "EvaluationMetrics",
    "FeatureLeakageResult",
    "LatencyBenchmark",
    "LeakageGateError",
    "LeakageReport",
    "PairwiseLeakageResult",
    "TrainingResult",
    "UnseenAttackFoldResult",
    "audit_feature_leakage",
    "audit_pairwise_leakage",
    "benchmark_tier1_cpu_latency",
    "compute_leakage_score",
    "evaluate_predictions",
    "fold_local_smote",
    "leave_one_abuse_class_out_splits",
    "temporal_holdout_split",
    "train_and_validate_tier1",
]
