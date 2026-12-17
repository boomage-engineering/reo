"""Automated feature leakage auditing (arXiv:2610.20658 §3.4).

Implements the lookup-classifier leakage score L(f) and majority-class-normalized
L*(f) = (L(f) - p_maj) / (1 - p_maj) to detect identifier or collection-artifact
leakage before Tier 1 model training or promotion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


class LeakageGateError(RuntimeError):
    """Raised in strict mode when unwhitelisted features exceed the L*(f) threshold."""


@dataclass(frozen=True)
class FeatureLeakageResult:
    """Leakage evaluation result for a single candidate feature."""

    feature_name: str
    feature_index: int
    l_raw: float
    l_star: float
    flagged: bool
    whitelisted: bool
    kept: bool


@dataclass(frozen=True)
class LeakageReport:
    """Full dataset leakage audit report across all candidate features."""

    threshold: float
    n_samples: int
    majority_proportion: float
    results: list[FeatureLeakageResult]
    kept_indices: list[int]
    kept_names: list[str]
    rejected_indices: list[int]
    rejected_names: list[str]
    flagged_names: list[str]
    whitelisted_flagged_names: list[str]
    passed: bool

    def summary(self) -> str:
        """Return a compact human-readable audit summary."""
        top = sorted(self.results, key=lambda r: r.l_star, reverse=True)[:5]
        top_str = ", ".join(f"{r.feature_name}={r.l_star:.3f}" for r in top)
        status = "PASS" if self.passed else "FAIL"
        return (
            f"LeakageAudit[{status}] n={self.n_samples} p_maj={self.majority_proportion:.3f} "
            f"threshold={self.threshold:.2f} kept={len(self.kept_indices)}/{len(self.results)} "
            f"rejected={self.rejected_names} top=[{top_str}]"
        )


def _discretize_feature(feature_values: Sequence[Any] | np.ndarray, n_bins: int) -> np.ndarray:
    """Discretize continuous numeric features into quantile bins; keep discrete/categorical exact."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    arr = np.asarray(feature_values)
    if arr.ndim != 1:
        raise ValueError(f"feature_values must be 1D, got shape {arr.shape}")

    # Attempt numeric interpretation (bools treated as discrete ints)
    is_numeric = np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)
    if not is_numeric:
        _, inv = np.unique(arr.astype(str), return_inverse=True)
        return inv

    vals = arr.astype(np.float64, copy=False)
    finite_mask = np.isfinite(vals)
    finite_vals = vals[finite_mask]

    bin_ids = np.empty(len(vals), dtype=np.int64)
    if len(finite_vals) == 0:
        bin_ids.fill(0)
        return bin_ids

    unique_finite = np.unique(finite_vals)
    if len(unique_finite) <= n_bins:
        # Discrete / low-cardinality feature: bin by exact unique values
        finite_bins = np.searchsorted(unique_finite, finite_vals)
        next_bin = len(unique_finite)
    else:
        # Continuous feature: quantile binning using unique quantile boundaries
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(finite_vals, quantiles))
        if len(edges) <= 2:
            finite_bins = np.zeros(len(finite_vals), dtype=np.int64)
            next_bin = 1
        else:
            interior = edges[1:-1]
            finite_bins = np.searchsorted(interior, finite_vals, side="right")
            next_bin = len(interior) + 1

    bin_ids[finite_mask] = finite_bins
    if not np.all(finite_mask):
        # Assign NaN / +inf / -inf to dedicated non-finite bins
        nan_mask = np.isnan(vals)
        posinf_mask = np.isposinf(vals)
        neginf_mask = np.isneginf(vals)
        if np.any(nan_mask):
            bin_ids[nan_mask] = next_bin
            next_bin += 1
        if np.any(posinf_mask):
            bin_ids[posinf_mask] = next_bin
            next_bin += 1
        if np.any(neginf_mask):
            bin_ids[neginf_mask] = next_bin
    return bin_ids


def compute_leakage_score(
    feature_values: Sequence[Any] | np.ndarray,
    y_binary: Sequence[int] | np.ndarray,
    n_bins: int = 20,
) -> tuple[float, float]:
    """Compute lookup-classifier leakage L(f) and majority-adjusted L*(f).

    Args:
        feature_values: 1D feature values (numeric or categorical).
        y_binary: 1D binary/discrete class labels aligned with feature_values.
        n_bins: Number of quantile bins for continuous numeric features.

    Returns:
        Tuple of (L(f), L*(f)) where L*(f) = (L(f) - p_maj) / (1 - p_maj).
    """
    y = np.asarray(y_binary)
    if y.ndim != 1:
        raise ValueError(f"y_binary must be 1D, got shape {y.shape}")
    n_samples = len(y)
    if n_samples == 0:
        raise ValueError("Cannot compute leakage score on empty arrays")
    if len(feature_values) != n_samples:
        raise ValueError(
            f"Length mismatch: feature_values={len(feature_values)} vs y_binary={n_samples}"
        )

    _, y_inv = np.unique(y, return_inverse=True)
    class_counts = np.bincount(y_inv)
    p_maj = float(np.max(class_counts) / n_samples)

    # Degenerate single-class labels: lookup accuracy equals p_maj == 1.0, normalized leakage is 0.0
    if p_maj >= 1.0 - 1e-12:
        return 1.0, 0.0

    bin_ids = _discretize_feature(feature_values, n_bins=n_bins)
    _, bin_inv = np.unique(bin_inv := bin_ids, return_inverse=True)
    n_unique_bins = int(np.max(bin_inv)) + 1
    n_classes = len(class_counts)

    # Accumulate (bin, class) contingency matrix in O(N)
    flat_idx = bin_inv * n_classes + y_inv
    contingency = np.bincount(flat_idx, minlength=n_unique_bins * n_classes).reshape(
        n_unique_bins, n_classes
    )

    # L(f) = sum_v (n_v / N) * max_c p(y=c | f=v) = sum_v max_c count(v, c) / N
    l_raw = float(np.sum(np.max(contingency, axis=1)) / n_samples)
    l_star = float((l_raw - p_maj) / (1.0 - p_maj))
    l_star = float(np.clip(l_star, 0.0, 1.0))
    return l_raw, l_star


def audit_feature_leakage(
    X: np.ndarray | Sequence[Sequence[Any]],
    y: Sequence[int] | np.ndarray,
    feature_names: Sequence[str],
    threshold: float = 0.85,
    whitelisted: Sequence[str] = (),
    *,
    n_bins: int = 20,
    strict: bool = False,
) -> LeakageReport:
    """Audit all columns of X against L*(f) > threshold.

    Flags any feature whose majority-normalized leakage L*(f) exceeds `threshold`
    and is not present in `whitelisted`. When `strict=True`, raises
    `LeakageGateError` if any unwhitelisted leaked feature is found.
    """
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
    if len(feature_names) != X_arr.shape[1]:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) != X columns ({X_arr.shape[1]})"
        )
    if len(y_arr) != X_arr.shape[0]:
        raise ValueError(f"y length ({len(y_arr)}) != X rows ({X_arr.shape[0]})")
    if X_arr.shape[0] == 0:
        raise ValueError("Cannot audit feature leakage on 0 samples")

    whitelist_set = set(whitelisted)
    _, y_inv = np.unique(y_arr, return_inverse=True)
    p_maj = float(np.max(np.bincount(y_inv)) / len(y_arr))

    results: list[FeatureLeakageResult] = []
    kept_indices: list[int] = []
    kept_names: list[str] = []
    rejected_indices: list[int] = []
    rejected_names: list[str] = []
    flagged_names: list[str] = []
    whitelisted_flagged_names: list[str] = []

    for idx, name in enumerate(feature_names):
        l_raw, l_star = compute_leakage_score(X_arr[:, idx], y_arr, n_bins=n_bins)
        flagged = l_star > threshold
        is_whitelisted = name in whitelist_set
        kept = (not flagged) or is_whitelisted

        results.append(
            FeatureLeakageResult(
                feature_name=name,
                feature_index=idx,
                l_raw=l_raw,
                l_star=l_star,
                flagged=flagged,
                whitelisted=is_whitelisted,
                kept=kept,
            )
        )
        if flagged:
            flagged_names.append(name)
            if is_whitelisted:
                whitelisted_flagged_names.append(name)
        if kept:
            kept_indices.append(idx)
            kept_names.append(name)
        else:
            rejected_indices.append(idx)
            rejected_names.append(name)

    report = LeakageReport(
        threshold=threshold,
        n_samples=len(y_arr),
        majority_proportion=p_maj,
        results=results,
        kept_indices=kept_indices,
        kept_names=kept_names,
        rejected_indices=rejected_indices,
        rejected_names=rejected_names,
        flagged_names=flagged_names,
        whitelisted_flagged_names=whitelisted_flagged_names,
        passed=(len(rejected_names) == 0),
    )

    if strict and not report.passed:
        raise LeakageGateError(
            f"Leakage gate failed (L*(f) > {threshold:.2f}): rejected features={rejected_names}. "
            f"{report.summary()}"
        )
    return report
