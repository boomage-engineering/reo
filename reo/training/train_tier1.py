"""Tier 1 shallow GBDT + IsolationForest training, evaluation, and promotion gates.

Grounded in arXiv:2610.20658 & Hara & Sasabe (2024):
- Extracts behavioral features strictly via `reo.schema.extract_feature_matrix(..., fast_subset=True)`.
- Audits all features via `audit_feature_leakage` (L*(f) <= threshold).
- Evaluates on BOTH temporal holdout and leave-one-abuse-class-out unseen-attack splits.
- Applies fold-local SMOTE strictly inside imbalanced training folds.
- Enforces MCC, benign FPR, leakage, and CPU latency gates before promotion.
"""

from __future__ import annotations

import gc
import json
import pickle
import time
import warnings
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from reo.schema import TIER1_FAST_FEATURE_NAMES, AbuseCategory, extract_feature_matrix
from reo.training.leakage import LeakageReport, audit_feature_leakage
from reo.training.splits import (
    fold_local_smote,
    leave_one_abuse_class_out_splits,
    temporal_holdout_split,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Comprehensive imbalanced-classification metrics (arXiv:2610.20658)."""

    mcc: float
    precision_attack: float
    recall_attack: float
    f1_attack: float
    pr_auc: float
    roc_auc: float
    benign_fpr: float
    brier_score: float
    threshold: float
    n_samples: int
    n_positive: int
    n_negative: int
    per_class_metrics: dict[str, dict[str, float]]


@dataclass(frozen=True)
class LatencyBenchmark:
    """Single-VM and batch CPU inference latency benchmark."""

    single_vm_us_mean: float
    single_vm_us_median: float
    single_vm_us_p95: float
    batch_us_per_vm: float
    vms_per_sec_single_core: float
    n_iterations: int


@dataclass(frozen=True)
class UnseenAttackFoldResult:
    """Metrics on a single leave-one-abuse-class-out fold."""

    held_out_class: str
    n_train: int
    n_test: int
    smote_applied: bool
    gbdt_metrics: EvaluationMetrics | None
    isolation_forest_metrics: EvaluationMetrics


@dataclass
class TrainingResult:
    """Full output of Tier 1 training, validation, and promotion gating."""

    promoted: bool
    gate_failures: list[str]
    leakage_report: LeakageReport
    feature_names: list[str]
    kept_feature_indices: list[int]
    temporal_gbdt_metrics: EvaluationMetrics
    temporal_if_metrics: EvaluationMetrics
    unseen_attack_results: list[UnseenAttackFoldResult]
    latency_benchmark: LatencyBenchmark
    promoted_model: LGBMClassifier | None
    isolation_forest_model: IsolationForest | None

    def save_promoted_artifact(self, output_dir: str | Path) -> Path:
        """Persist the promoted model artifact and validation metadata to `output_dir`."""
        if not self.promoted or self.promoted_model is None:
            raise RuntimeError(
                f"Refusing to export unpromoted Tier 1 model; gate_failures={self.gate_failures}"
            )
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        model_path = out_path / "tier1_lgbm.pkl"
        with model_path.open("wb") as fh:
            pickle.dump(self.promoted_model, fh)

        if self.isolation_forest_model is not None:
            if_path = out_path / "tier1_isolation_forest.pkl"
            with if_path.open("wb") as fh:
                pickle.dump(self.isolation_forest_model, fh)

        meta = {
            "promoted": self.promoted,
            "feature_names": self.feature_names,
            "kept_feature_indices": self.kept_feature_indices,
            "temporal_gbdt_metrics": asdict(self.temporal_gbdt_metrics),
            "temporal_if_metrics": asdict(self.temporal_if_metrics),
            "latency_benchmark": asdict(self.latency_benchmark),
            "leakage_summary": self.leakage_report.summary(),
        }
        (out_path / "tier1_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return model_path


def _normalize_label_str(val: Any) -> str:
    if isinstance(val, Enum):
        return str(val.value)
    return str(val)


def _coerce_binary_and_categories(
    labels: Sequence[int | bool | str | Enum],
    categories: Sequence[str | Enum] | None,
) -> tuple[np.ndarray, list[str] | None]:
    if len(labels) == 0:
        raise ValueError("labels must be non-empty")

    first = labels[0]
    if isinstance(first, (str, Enum)):
        cat_list = [_normalize_label_str(v) for v in labels]
        y_bin = np.array(
            [0 if c == AbuseCategory.BENIGN.value else 1 for c in cat_list],
            dtype=np.int64,
        )
        resolved_cats = (
            [_normalize_label_str(c) for c in categories]
            if categories is not None
            else cat_list
        )
    else:
        y_bin = np.asarray(labels, dtype=np.int64)
        resolved_cats = (
            [_normalize_label_str(c) for c in categories] if categories is not None else None
        )
    return y_bin, resolved_cats


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    categories: Sequence[str | Enum] | None = None,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    """Compute MCC, attack precision/recall (overall & per-class), PR-AUC, ROC-AUC, benign FPR, Brier."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape} vs y_prob={yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot evaluate predictions on 0 samples")

    y_pred = (yp >= threshold).astype(np.int64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mcc = float(matthews_corrcoef(yt, y_pred)) if len(np.unique(yt)) > 1 else 0.0

    prec = float(precision_score(yt, y_pred, pos_label=1, zero_division=0.0))
    rec = float(recall_score(yt, y_pred, pos_label=1, zero_division=0.0))
    f1 = float(f1_score(yt, y_pred, pos_label=1, zero_division=0.0))

    if n_neg > 0:
        fp = int(np.sum((yt == 0) & (y_pred == 1)))
        benign_fpr = float(fp / n_neg)
    else:
        benign_fpr = 0.0

    if n_pos > 0 and n_neg > 0:
        pr_auc = float(average_precision_score(yt, yp))
        roc_auc = float(roc_auc_score(yt, yp))
    else:
        pr_auc = 1.0 if n_pos == len(yt) else 0.0
        roc_auc = 0.5

    brier = float(np.mean((yp - yt) ** 2))

    per_class: dict[str, dict[str, float]] = {}
    if categories is not None:
        if len(categories) != len(yt):
            raise ValueError(
                f"categories length ({len(categories)}) != y_true length ({len(yt)})"
            )
        cats_arr = np.array([_normalize_label_str(c) for c in categories], dtype=object)
        total_fp = int(np.sum((yt == 0) & (y_pred == 1)))
        for cat in sorted(set(cats_arr)):
            if cat == AbuseCategory.BENIGN.value:
                continue
            mask = cats_arr == cat
            support = int(np.sum(mask))
            tp_cat = int(np.sum(y_pred[mask] == 1))
            fn_cat = support - tp_cat
            cls_rec = float(tp_cat / support) if support > 0 else 0.0
            cls_prec = float(tp_cat / (tp_cat + total_fp)) if (tp_cat + total_fp) > 0 else 0.0
            per_class[cat] = {
                "support": float(support),
                "tp": float(tp_cat),
                "fn": float(fn_cat),
                "recall": cls_rec,
                "precision": cls_prec,
            }

    return EvaluationMetrics(
        mcc=mcc,
        precision_attack=prec,
        recall_attack=rec,
        f1_attack=f1,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        benign_fpr=benign_fpr,
        brier_score=brier,
        threshold=threshold,
        n_samples=len(yt),
        n_positive=n_pos,
        n_negative=n_neg,
        per_class_metrics=per_class,
    )


def _fit_shallow_lgbm(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> LGBMClassifier:
    model = LGBMClassifier(
        n_estimators=40,
        max_depth=5,
        num_leaves=15,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(X_train, y_train)
    return model


def _fit_isolation_forest(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> IsolationForest:
    benign_mask = y_train == 0
    X_fit = X_train[benign_mask] if np.any(benign_mask) else X_train
    pos_ratio = float(np.mean(y_train))
    contamination = float(np.clip(pos_ratio, 0.01, 0.45)) if pos_ratio > 0.0 else 0.02
    iso = IsolationForest(
        n_estimators=50,
        contamination=contamination,
        random_state=seed,
        n_jobs=1,
    )
    iso.fit(X_fit)
    return iso


def _isolation_forest_probs(iso: IsolationForest, X: np.ndarray) -> np.ndarray:
    # decision_function > 0 for inliers, < 0 for anomalies; map smoothly to p_abuse in [0, 1]
    scores = iso.decision_function(X)
    return 1.0 / (1.0 + np.exp(np.clip(6.0 * scores, -30.0, 30.0)))


def benchmark_tier1_cpu_latency(
    model: LGBMClassifier,
    X_sample: np.ndarray,
    *,
    n_iterations: int = 500,
    batch_size: int = 1000,
) -> LatencyBenchmark:
    """Measure single-VM and batch CPU inference latency in microseconds via raw Booster."""
    booster = model.booster_
    single_row = np.ascontiguousarray(X_sample[:1], dtype=np.float64)

    # Warmup
    for _ in range(25):
        booster.predict(single_row)

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        latencies_us = np.empty(n_iterations, dtype=np.float64)
        for i in range(n_iterations):
            t0 = time.perf_counter_ns()
            booster.predict(single_row)
            t1 = time.perf_counter_ns()
            latencies_us[i] = (t1 - t0) / 1_000.0
    finally:
        if gc_was_enabled:
            gc.enable()

    reps = max(1, int(np.ceil(batch_size / max(1, len(X_sample)))))
    X_batch = np.ascontiguousarray(np.tile(X_sample, (reps, 1))[:batch_size], dtype=np.float64)
    booster.predict(X_batch)
    t0 = time.perf_counter_ns()
    n_batch_runs = 20
    for _ in range(n_batch_runs):
        booster.predict(X_batch)
    t1 = time.perf_counter_ns()
    batch_us_per_vm = ((t1 - t0) / 1_000.0) / (n_batch_runs * len(X_batch))

    single_mean = float(np.mean(latencies_us))
    single_median = float(np.median(latencies_us))
    single_p95 = float(np.percentile(latencies_us, 95))
    vms_per_sec = float(1_000_000.0 / max(single_median, 1e-6))

    return LatencyBenchmark(
        single_vm_us_mean=single_mean,
        single_vm_us_median=single_median,
        single_vm_us_p95=single_p95,
        batch_us_per_vm=float(batch_us_per_vm),
        vms_per_sec_single_core=vms_per_sec,
        n_iterations=n_iterations,
    )


def train_and_validate_tier1(
    windows: list[dict[str, Any]],
    labels: Sequence[int | bool | str | Enum],
    categories: Sequence[str | Enum] | None = None,
    leakage_threshold: float = 0.85,
    min_mcc: float = 0.60,
    max_benign_fpr: float = 0.02,
    max_latency_us: float = 250.0,
    *,
    whitelisted_features: Sequence[str] = (),
    strict_leakage: bool = False,
    train_frac: float = 0.7,
    imbalance_threshold: float = 0.10,
    seed: int = 42,
) -> TrainingResult:
    """Run the full anti-leakage Tier 1 training, validation, and promotion pipeline."""
    if len(windows) != len(labels):
        raise ValueError(f"windows ({len(windows)}) != labels ({len(labels)})")

    y_binary, resolved_cats = _coerce_binary_and_categories(labels, categories)
    X_full = extract_feature_matrix(windows, fast_subset=True)
    all_names = list(TIER1_FAST_FEATURE_NAMES)

    leakage_report = audit_feature_leakage(
        X_full,
        y_binary,
        all_names,
        threshold=leakage_threshold,
        whitelisted=whitelisted_features,
        strict=strict_leakage,
    )

    kept_idx = leakage_report.kept_indices
    kept_names = leakage_report.kept_names
    if not kept_idx:
        raise ValueError("All features were rejected by the leakage gate; cannot train Tier 1")

    X = X_full[:, kept_idx]

    # 1. Temporal Holdout Evaluation (Primary Split)
    tr_idx, te_idx = temporal_holdout_split(windows, y_binary, train_frac=train_frac)
    X_tr, y_tr = fold_local_smote(
        X[tr_idx], y_binary[tr_idx], imbalance_threshold=imbalance_threshold, seed=seed
    )
    X_te, y_te = X[te_idx], y_binary[te_idx]
    cats_te = [resolved_cats[int(i)] for i in te_idx] if resolved_cats is not None else None

    if len(np.unique(y_tr)) < 2:
        raise ValueError("Temporal training split contains fewer than 2 classes")

    temporal_gbdt = _fit_shallow_lgbm(X_tr, y_tr, seed=seed)
    temporal_gbdt_probs = temporal_gbdt.predict_proba(X_te)[:, 1]
    temporal_gbdt_metrics = evaluate_predictions(y_te, temporal_gbdt_probs, categories=cats_te)

    temporal_if = _fit_isolation_forest(X[tr_idx], y_binary[tr_idx], seed=seed)
    temporal_if_probs = _isolation_forest_probs(temporal_if, X_te)
    temporal_if_metrics = evaluate_predictions(y_te, temporal_if_probs, categories=cats_te)

    # 2. Leave-One-Abuse-Class-Out (Unseen Attack Benchmark)
    unseen_results: list[UnseenAttackFoldResult] = []
    if resolved_cats is not None:
        for held_out_cls, u_tr_idx, u_te_idx in leave_one_abuse_class_out_splits(
            windows, resolved_cats
        ):
            if len(u_tr_idx) == 0 or len(u_te_idx) == 0:
                continue
            X_u_tr_raw, y_u_tr_raw = X[u_tr_idx], y_binary[u_tr_idx]
            X_u_tr, y_u_tr = fold_local_smote(
                X_u_tr_raw, y_u_tr_raw, imbalance_threshold=imbalance_threshold, seed=seed
            )
            smote_applied = len(X_u_tr) > len(X_u_tr_raw)
            X_u_te, y_u_te = X[u_te_idx], y_binary[u_te_idx]
            cats_u_te = [resolved_cats[int(i)] for i in u_te_idx]

            gbdt_u_metrics: EvaluationMetrics | None = None
            if len(np.unique(y_u_tr)) >= 2:
                u_gbdt = _fit_shallow_lgbm(X_u_tr, y_u_tr, seed=seed)
                u_probs = u_gbdt.predict_proba(X_u_te)[:, 1]
                gbdt_u_metrics = evaluate_predictions(y_u_te, u_probs, categories=cats_u_te)

            u_if = _fit_isolation_forest(X_u_tr_raw, y_u_tr_raw, seed=seed)
            u_if_probs = _isolation_forest_probs(u_if, X_u_te)
            if_u_metrics = evaluate_predictions(y_u_te, u_if_probs, categories=cats_u_te)

            unseen_results.append(
                UnseenAttackFoldResult(
                    held_out_class=held_out_cls,
                    n_train=len(u_tr_idx),
                    n_test=len(u_te_idx),
                    smote_applied=smote_applied,
                    gbdt_metrics=gbdt_u_metrics,
                    isolation_forest_metrics=if_u_metrics,
                )
            )

    # 3. CPU Latency Benchmark
    latency_benchmark = benchmark_tier1_cpu_latency(temporal_gbdt, X_te)

    # 4. Enforce Promotion Gates
    gate_failures: list[str] = []
    if not leakage_report.passed:
        gate_failures.append(
            f"leakage_gate_failed: rejected={leakage_report.rejected_names}"
        )
    if temporal_gbdt_metrics.mcc < min_mcc:
        gate_failures.append(
            f"mcc_below_gate: {temporal_gbdt_metrics.mcc:.4f} < {min_mcc:.4f}"
        )
    if temporal_gbdt_metrics.benign_fpr > max_benign_fpr:
        gate_failures.append(
            f"benign_fpr_above_gate: {temporal_gbdt_metrics.benign_fpr:.4f} > {max_benign_fpr:.4f}"
        )
    if latency_benchmark.single_vm_us_p95 > max_latency_us:
        gate_failures.append(
            f"cpu_latency_above_gate: p95={latency_benchmark.single_vm_us_p95:.2f}us > {max_latency_us:.2f}us"
        )

    promoted = len(gate_failures) == 0
    promoted_model: LGBMClassifier | None = None
    final_if_model: IsolationForest | None = None
    if promoted:
        X_full_smote, y_full_smote = fold_local_smote(
            X, y_binary, imbalance_threshold=imbalance_threshold, seed=seed
        )
        promoted_model = _fit_shallow_lgbm(X_full_smote, y_full_smote, seed=seed)
        final_if_model = _fit_isolation_forest(X, y_binary, seed=seed)

    return TrainingResult(
        promoted=promoted,
        gate_failures=gate_failures,
        leakage_report=leakage_report,
        feature_names=kept_names,
        kept_feature_indices=kept_idx,
        temporal_gbdt_metrics=temporal_gbdt_metrics,
        temporal_if_metrics=temporal_if_metrics,
        unseen_attack_results=unseen_results,
        latency_benchmark=latency_benchmark,
        promoted_model=promoted_model,
        isolation_forest_model=final_if_model,
    )
