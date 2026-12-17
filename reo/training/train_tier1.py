"""Tier 1 shallow GBDT + IsolationForest training, evaluation, and promotion gates.

Grounded in arXiv:2610.20658 & Hara & Sasabe (2024):
- Extracts behavioral features strictly via `reo.schema.extract_feature_matrix(..., fast_subset=True)`.
- Audits all features via `audit_feature_leakage` (L*(f) <= threshold).
- Evaluates on BOTH temporal holdout and leave-one-abuse-class-out unseen-attack splits,
  plus optional hard-negative benign dev workloads.
- Applies fold-local SMOTE strictly inside imbalanced training folds.
- Enforces leakage, temporal MCC/FPR, unseen-attack recall/MCC, and CPU latency gates
  before exporting zero-pickle JSON/LightGBM artifacts compatible with Go and Python scorers.
"""

from __future__ import annotations

import gc
import json
import math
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
from sklearn.tree import DecisionTreeRegressor

from reo.schema import TIER1_FAST_FEATURE_NAMES, AbuseCategory, extract_feature_matrix
from reo.training.leakage import (
    LeakageReport,
    PairwiseLeakageResult,
    audit_feature_leakage,
    audit_pairwise_leakage,
)
from reo.training.splits import (
    fold_local_smote,
    leave_one_abuse_class_out_splits,
    temporal_holdout_split,
)

_MISSING_TYPE_MAP: dict[str, int] = {"None": 0, "Zero": 1, "NaN": 2}
_CompiledNode = tuple[int | None, float | None, bool | None, int | None, Any, Any]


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
    hard_negative_fpr: float | None = None
    decision_threshold: float = 0.5
    pairwise_leakage_findings: list[PairwiseLeakageResult] | None = None

    def save_promoted_artifact(self, output_dir: str | Path) -> Path:
        """Persist portable zero-pickle LightGBM JSON, text model, Tier1Scorer JSON, and metadata."""
        if not self.promoted or self.promoted_model is None:
            raise RuntimeError(
                f"Refusing to export unpromoted Tier 1 model; gate_failures={self.gate_failures}"
            )
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        booster = self.promoted_model.booster_

        # 1. Portable LightGBM JSON (compatible with Go daemon/gbdt.go)
        lgbm_json_path = out_path / "tier1_lgbm.json"
        lgbm_json_path.write_text(
            json.dumps(booster.dump_model(), indent=2), encoding="utf-8"
        )

        # 2. LightGBM native text format
        lgbm_txt_path = out_path / "tier1_lgbm.txt"
        booster.save_model(str(lgbm_txt_path))

        # 3. Pure-JSON Tier1Scorer v2.0 bundle (zero pickle, compatible with reo.engine.scorer.Tier1Scorer.load)
        if_payload = (
            _serialize_isolation_forest(self.isolation_forest_model)
            if self.isolation_forest_model is not None
            else None
        )
        scorer_payload: dict[str, Any] = {
            "format_version": "2.0",
            "mode": "gbdt",
            "if_weight": 0.45,
            "gbdt_weight": 0.70,
            "if_offset": 0.0,
            "if_scale": 0.15,
            "gbdt_model_str": booster.model_to_string(),
            "if_model_json": if_payload,
        }
        (out_path / "tier1_scorer.json").write_text(
            json.dumps(scorer_payload), encoding="utf-8"
        )

        # 4. Validation & ABI metadata sidecar
        full_names = list(TIER1_FAST_FEATURE_NAMES)
        meta = {
            "promoted": self.promoted,
            "feature_names": self.feature_names,
            "kept_feature_indices": self.kept_feature_indices,
            "full_feature_names": full_names,
            "go_feature_index_aligned": (
                self.kept_feature_indices == list(range(len(full_names)))
            ),
            "decision_threshold": self.decision_threshold,
            "temporal_gbdt_metrics": asdict(self.temporal_gbdt_metrics),
            "temporal_if_metrics": asdict(self.temporal_if_metrics),
            "hard_negative_fpr": self.hard_negative_fpr,
            "unseen_attack_results": [
                {
                    "held_out_class": r.held_out_class,
                    "n_train": r.n_train,
                    "n_test": r.n_test,
                    "smote_applied": r.smote_applied,
                    "gbdt_mcc": r.gbdt_metrics.mcc if r.gbdt_metrics else None,
                    "gbdt_recall": r.gbdt_metrics.recall_attack if r.gbdt_metrics else None,
                    "gbdt_benign_fpr": r.gbdt_metrics.benign_fpr if r.gbdt_metrics else None,
                }
                for r in self.unseen_attack_results
            ],
            "latency_benchmark": asdict(self.latency_benchmark),
            "leakage_summary": self.leakage_report.summary(),
        }
        (out_path / "tier1_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return lgbm_json_path


def _serialize_isolation_forest(model: IsolationForest) -> dict[str, Any]:
    """Serialize sklearn IsolationForest decision trees into pure JSON (zero pickle)."""
    trees_json: list[dict[str, Any]] = []
    for est, feat_idx in zip(model.estimators_, model.estimators_features_):
        if not isinstance(est, DecisionTreeRegressor):
            raise TypeError(f"Unsupported IsolationForest estimator type: {type(est)!r}")
        tr = est.tree_
        trees_json.append(
            {
                "features": [int(feat_idx[f]) if f >= 0 else -1 for f in tr.feature.tolist()],
                "children_left": [int(v) for v in tr.children_left.tolist()],
                "children_right": [int(v) for v in tr.children_right.tolist()],
                "threshold": [float(v) for v in tr.threshold.tolist()],
                "n_node_samples": [int(v) for v in tr.n_node_samples.tolist()],
            }
        )
    return {
        "max_samples": int(model.max_samples_),
        "offset": float(model.offset_),
        "trees": trees_json,
    }


def _compile_lgb_node(node: dict[str, Any]) -> _CompiledNode | None:
    if "leaf_value" in node:
        if "leaf_coeff" in node:
            return None
        return (None, None, None, None, float(node["leaf_value"]), None)
    if node.get("decision_type", "<=") != "<=":
        return None
    mtype_str = str(node.get("missing_type", "None"))
    if mtype_str not in _MISSING_TYPE_MAP:
        return None
    left = _compile_lgb_node(node["left_child"])
    right = _compile_lgb_node(node["right_child"])
    if left is None or right is None:
        return None
    return (
        int(node["split_feature"]),
        float(node["threshold"]),
        bool(node.get("default_left", True)),
        _MISSING_TYPE_MAP[mtype_str],
        left,
        right,
    )


def _compile_lgb_booster(booster: Any) -> tuple[list[_CompiledNode], float] | None:
    dump = booster.dump_model()
    if int(dump.get("num_class", 1)) != 1 or int(dump.get("num_tree_per_iteration", 1)) != 1:
        return None
    if dump.get("average_output", False):
        return None
    parts = str(dump.get("objective", "")).strip().split()
    if not parts or parts[0] != "binary":
        return None
    sigmoid_scale = 1.0
    for part in parts[1:]:
        if part.startswith("sigmoid:"):
            try:
                sigmoid_scale = float(part.split(":", 1)[1])
            except ValueError:
                return None
    compiled: list[_CompiledNode] = []
    for tree_info in dump.get("tree_info", []):
        root = _compile_lgb_node(tree_info["tree_structure"])
        if root is None:
            return None
        compiled.append(root)
    return compiled, sigmoid_scale


def _eval_compiled_trees(
    trees: list[_CompiledNode],
    x: list[float],
    sigmoid_scale: float = 1.0,
) -> float:
    raw = 0.0
    for feat, thr, default_left, mtype, left, right in trees:
        while feat is not None:
            val = x[feat]
            is_na = math.isnan(val)
            if mtype == 0:
                go_left = (0.0 if is_na else val) <= thr  # type: ignore[operator]
            elif mtype == 1:
                go_left = bool(default_left) if (is_na or val == 0.0) else (val <= thr)  # type: ignore[operator]
            else:
                go_left = bool(default_left) if is_na else (val <= thr)  # type: ignore[operator]
            feat, thr, default_left, mtype, left, right = left if go_left else right
        raw += left
    z = raw * sigmoid_scale
    if z >= 40.0:
        return 1.0
    if z <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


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
        objective="binary",
        n_estimators=40,
        max_depth=5,
        num_leaves=15,
        learning_rate=0.1,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(X_train, y_train)
    return model


def _fit_isolation_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    *,
    contamination: float = 0.02,
) -> IsolationForest:
    """Fit IsolationForest strictly on verified-benign training windows with low contamination."""
    benign_mask = y_train == 0
    X_fit = X_train[benign_mask] if np.any(benign_mask) else X_train
    iso = IsolationForest(
        n_estimators=50,
        contamination=contamination,
        random_state=seed,
        n_jobs=1,
    )
    iso.fit(X_fit)
    return iso


def _isolation_forest_probs(iso: IsolationForest, X: np.ndarray, scale: float = 0.15) -> np.ndarray:
    scores = iso.decision_function(X)
    return 1.0 / (1.0 + np.exp(np.clip(scores / max(scale, 1e-6), -30.0, 30.0)))


def benchmark_tier1_cpu_latency(
    model: LGBMClassifier,
    X_sample: np.ndarray,
    *,
    n_iterations: int = 1000,
    batch_size: int = 1000,
) -> LatencyBenchmark:
    """Measure single-VM (compiled tree walker) and batch CPU inference latency in microseconds."""
    booster = model.booster_
    compiled = _compile_lgb_booster(booster)
    single_list = [float(v) for v in X_sample[0]]
    single_row = np.ascontiguousarray(X_sample[:1], dtype=np.float64)

    if compiled is not None:
        trees, sig_scale = compiled
        for _ in range(50):
            _eval_compiled_trees(trees, single_list, sig_scale)
    else:
        for _ in range(25):
            booster.predict(single_row)

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        latencies_us = np.empty(n_iterations, dtype=np.float64)
        if compiled is not None:
            trees, sig_scale = compiled
            for i in range(n_iterations):
                t0 = time.perf_counter_ns()
                _eval_compiled_trees(trees, single_list, sig_scale)
                t1 = time.perf_counter_ns()
                latencies_us[i] = (t1 - t0) / 1_000.0
        else:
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


def _calibrate_threshold_for_prior(
    orig_pos_rate: float,
    resampled_pos_rate: float,
    base_threshold: float = 0.5,
) -> float:
    """Adjust classification threshold for SMOTE prior shift via exact Bayes log-odds correction."""
    pi0 = float(np.clip(orig_pos_rate, 1e-4, 1.0 - 1e-4))
    pi1 = float(np.clip(resampled_pos_rate, 1e-4, 1.0 - 1e-4))
    if abs(pi0 - pi1) < 1e-6:
        return base_threshold
    base_logit = math.log(base_threshold / (1.0 - base_threshold))
    shift = math.log((pi1 / (1.0 - pi1)) * ((1.0 - pi0) / pi0))
    adj_logit = base_logit + shift
    return float(np.clip(1.0 / (1.0 + math.exp(-adj_logit)), 0.05, 0.95))


def train_and_validate_tier1(
    windows: list[dict[str, Any]],
    labels: Sequence[int | bool | str | Enum],
    categories: Sequence[str | Enum] | None = None,
    leakage_threshold: float = 0.85,
    min_mcc: float = 0.60,
    max_benign_fpr: float = 0.005,
    max_latency_us: float = 50.0,
    *,
    min_unseen_attack_recall: float = 0.45,
    min_unseen_attack_mcc: float = 0.45,
    min_per_class_recall: float = 0.50,
    hard_negative_windows: list[dict[str, Any]] | None = None,
    max_hard_negative_fpr: float = 0.02,
    whitelisted_features: Sequence[str] = (),
    strict_leakage: bool = False,
    check_pairwise_leakage: bool = False,
    group_by_vm: bool = False,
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

    # 1. Split FIRST so leakage auditing never peeks at held-out test labels (VULN-032)
    tr_idx, te_idx = temporal_holdout_split(
        windows, y_binary, train_frac=train_frac, group_by_vm=group_by_vm
    )

    leakage_report = audit_feature_leakage(
        X_full[tr_idx],
        y_binary[tr_idx],
        all_names,
        threshold=leakage_threshold,
        whitelisted=whitelisted_features,
        strict=strict_leakage,
    )
    pairwise_findings: list[PairwiseLeakageResult] | None = None
    if check_pairwise_leakage:
        pairwise_findings = audit_pairwise_leakage(
            X_full[tr_idx],
            y_binary[tr_idx],
            all_names,
            threshold=leakage_threshold,
        )

    kept_idx = leakage_report.kept_indices
    kept_names = leakage_report.kept_names
    if not kept_idx:
        raise ValueError("All features were rejected by the leakage gate; cannot train Tier 1")

    X = X_full[:, kept_idx]

    # 2. Temporal Holdout Evaluation (Primary Split)
    X_tr_raw, y_tr_raw = X[tr_idx], y_binary[tr_idx]
    X_tr, y_tr = fold_local_smote(
        X_tr_raw, y_tr_raw, imbalance_threshold=imbalance_threshold, seed=seed
    )
    temporal_threshold = _calibrate_threshold_for_prior(
        float(np.mean(y_tr_raw)), float(np.mean(y_tr))
    )
    X_te, y_te = X[te_idx], y_binary[te_idx]
    cats_te = [resolved_cats[int(i)] for i in te_idx] if resolved_cats is not None else None

    if len(np.unique(y_tr)) < 2:
        raise ValueError("Temporal training split contains fewer than 2 classes")

    temporal_gbdt = _fit_shallow_lgbm(X_tr, y_tr, seed=seed)
    temporal_gbdt_probs = temporal_gbdt.predict_proba(X_te)[:, 1]
    temporal_gbdt_metrics = evaluate_predictions(
        y_te, temporal_gbdt_probs, categories=cats_te, threshold=temporal_threshold
    )

    temporal_if = _fit_isolation_forest(X_tr_raw, y_tr_raw, seed=seed)
    if_benign_scale = max(
        float(np.std(temporal_if.decision_function(X_tr_raw[y_tr_raw == 0])))
        if np.any(y_tr_raw == 0)
        else 0.15,
        0.05,
    )
    temporal_if_probs = _isolation_forest_probs(temporal_if, X_te, scale=if_benign_scale)
    temporal_if_metrics = evaluate_predictions(y_te, temporal_if_probs, categories=cats_te)

    # 2. Hard-Negative Benign Suite (Optional §2.3 Split)
    hard_neg_fpr: float | None = None
    if hard_negative_windows:
        X_hn = extract_feature_matrix(hard_negative_windows, fast_subset=True)[:, kept_idx]
        hn_probs = temporal_gbdt.predict_proba(X_hn)[:, 1]
        hard_neg_fpr = float(np.mean(hn_probs >= temporal_threshold))

    # 3. Leave-One-Abuse-Class-Out (Unseen Attack Benchmark)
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
            u_thresh = _calibrate_threshold_for_prior(
                float(np.mean(y_u_tr_raw)), float(np.mean(y_u_tr))
            )
            X_u_te, y_u_te = X[u_te_idx], y_binary[u_te_idx]
            cats_u_te = [resolved_cats[int(i)] for i in u_te_idx]

            gbdt_u_metrics: EvaluationMetrics | None = None
            if len(np.unique(y_u_tr)) >= 2:
                u_gbdt = _fit_shallow_lgbm(X_u_tr, y_u_tr, seed=seed)
                u_probs = u_gbdt.predict_proba(X_u_te)[:, 1]
                gbdt_u_metrics = evaluate_predictions(
                    y_u_te, u_probs, categories=cats_u_te, threshold=u_thresh
                )

            u_if = _fit_isolation_forest(X_u_tr_raw, y_u_tr_raw, seed=seed)
            u_if_scale = max(
                float(np.std(u_if.decision_function(X_u_tr_raw[y_u_tr_raw == 0])))
                if np.any(y_u_tr_raw == 0)
                else 0.15,
                0.05,
            )
            u_if_probs = _isolation_forest_probs(u_if, X_u_te, scale=u_if_scale)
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

    # 4. CPU Latency Benchmark
    latency_benchmark = benchmark_tier1_cpu_latency(temporal_gbdt, X_te)

    # 5. Enforce Promotion Gates (Invariant #6)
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
    for cls_name, cls_stats in temporal_gbdt_metrics.per_class_metrics.items():
        if cls_stats["support"] >= 3.0 and cls_stats["recall"] < min_per_class_recall:
            gate_failures.append(
                f"per_class_recall_below_gate[{cls_name}]: "
                f"{cls_stats['recall']:.4f} < {min_per_class_recall:.4f}"
            )
    if hard_neg_fpr is not None and hard_neg_fpr > max_hard_negative_fpr:
        gate_failures.append(
            f"hard_negative_fpr_above_gate: {hard_neg_fpr:.4f} > {max_hard_negative_fpr:.4f}"
        )

    evaluated_unseen = [f for f in unseen_results if f.gbdt_metrics is not None]
    if evaluated_unseen:
        mean_unseen_rec = float(
            np.mean([f.gbdt_metrics.recall_attack for f in evaluated_unseen if f.gbdt_metrics])
        )
        mean_unseen_mcc = float(
            np.mean([f.gbdt_metrics.mcc for f in evaluated_unseen if f.gbdt_metrics])
        )
        if mean_unseen_rec < min_unseen_attack_recall:
            gate_failures.append(
                f"unseen_attack_recall_below_gate: {mean_unseen_rec:.4f} < {min_unseen_attack_recall:.4f}"
            )
        if mean_unseen_mcc < min_unseen_attack_mcc:
            gate_failures.append(
                f"unseen_attack_mcc_below_gate: {mean_unseen_mcc:.4f} < {min_unseen_attack_mcc:.4f}"
            )
        for fold in evaluated_unseen:
            assert fold.gbdt_metrics is not None
            if fold.gbdt_metrics.benign_fpr > max_benign_fpr:
                gate_failures.append(
                    f"unseen_attack_fpr_above_gate[{fold.held_out_class}]: "
                    f"{fold.gbdt_metrics.benign_fpr:.4f} > {max_benign_fpr:.4f}"
                )

    if latency_benchmark.single_vm_us_p95 > max_latency_us:
        gate_failures.append(
            f"cpu_latency_above_gate: p95={latency_benchmark.single_vm_us_p95:.2f}us > {max_latency_us:.2f}us"
        )

    promoted = len(gate_failures) == 0
    promoted_model: LGBMClassifier | None = None
    final_if_model: IsolationForest | None = None
    final_threshold = 0.5
    if promoted:
        X_full_smote, y_full_smote = fold_local_smote(
            X, y_binary, imbalance_threshold=imbalance_threshold, seed=seed
        )
        final_threshold = _calibrate_threshold_for_prior(
            float(np.mean(y_binary)), float(np.mean(y_full_smote))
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
        hard_negative_fpr=hard_neg_fpr,
        decision_threshold=final_threshold,
        pairwise_leakage_findings=pairwise_findings,
    )
