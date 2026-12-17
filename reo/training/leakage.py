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


def _try_coerce_numeric(arr: np.ndarray) -> np.ndarray | None:
    """Convert object/string arrays to float64 if every element represents a float or bool."""
    if np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
        return arr.astype(np.float64, copy=False)

    out = np.empty(len(arr), dtype=np.float64)
    for i, item in enumerate(arr):
        if item is None:
            out[i] = np.nan
            continue
        if isinstance(item, bool):
            out[i] = 1.0 if item else 0.0
            continue
        try:
            out[i] = float(item)
        except (TypeError, ValueError):
            return None
    return out


def _discretize_feature(feature_values: Sequence[Any] | np.ndarray, n_bins: int) -> np.ndarray:
    """Discretize continuous numeric features into quantile bins while isolating point masses.

    Point-mass values that appear at multiple quantile boundaries (e.g. zero-inflated features
    where >= 95% of samples are 0.0) are isolated into exact dedicated bins before quantile-binning
    the remaining continuous tail so deterministic sparse leaks cannot collapse into one bin.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    arr = np.asarray(feature_values)
    if arr.ndim != 1:
        raise ValueError(f"feature_values must be 1D, got shape {arr.shape}")

    vals = _try_coerce_numeric(arr)
    if vals is None:
        _, inv = np.unique(arr.astype(str), return_inverse=True)
        return inv

    finite_mask = np.isfinite(vals)
    finite_vals = vals[finite_mask]

    bin_ids = np.empty(len(vals), dtype=np.int64)
    next_bin = 0

    if len(finite_vals) > 0:
        unique_finite = np.unique(finite_vals)
        if len(unique_finite) <= n_bins:
            finite_bins = np.searchsorted(unique_finite, finite_vals)
            next_bin = len(unique_finite)
        else:
            raw_quantiles = np.quantile(finite_vals, np.linspace(0.0, 1.0, n_bins + 1))
            q_vals, q_counts = np.unique(raw_quantiles, return_counts=True)
            point_masses = q_vals[q_counts >= 2]

            finite_bins = np.empty(len(finite_vals), dtype=np.int64)
            tail_mask = np.ones(len(finite_vals), dtype=bool)
            for pm in point_masses:
                pm_mask = finite_vals == pm
                finite_bins[pm_mask] = next_bin
                tail_mask &= ~pm_mask
                next_bin += 1

            tail_vals = finite_vals[tail_mask]
            if len(tail_vals) > 0:
                tail_unique = np.unique(tail_vals)
                if len(tail_unique) <= n_bins:
                    tail_bins = np.searchsorted(tail_unique, tail_vals)
                    tail_bin_count = len(tail_unique)
                else:
                    tail_edges = np.unique(
                        np.quantile(tail_vals, np.linspace(0.0, 1.0, n_bins + 1))
                    )
                    if len(tail_edges) <= 2:
                        tail_bins = np.zeros(len(tail_vals), dtype=np.int64)
                        tail_bin_count = 1
                    else:
                        interior = tail_edges[1:-1]
                        tail_bins = np.searchsorted(interior, tail_vals, side="right")
                        tail_bin_count = len(interior) + 1
                finite_bins[tail_mask] = next_bin + tail_bins
                next_bin += tail_bin_count

        bin_ids[finite_mask] = finite_bins

    if not np.all(finite_mask):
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

    if p_maj >= 1.0 - 1e-12:
        return 1.0, 0.0

    bin_ids = _discretize_feature(feature_values, n_bins=n_bins)
    _, bin_inv = np.unique(bin_ids, return_inverse=True)
    n_unique_bins = int(np.max(bin_inv)) + 1
    n_classes = len(class_counts)

    flat_idx = bin_inv * n_classes + y_inv
    contingency = np.bincount(flat_idx, minlength=n_unique_bins * n_classes).reshape(
        n_unique_bins, n_classes
    )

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
    X_arr = X if isinstance(X, np.ndarray) else np.asarray(X, dtype=object)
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


@dataclass(frozen=True)
class PairwiseLeakageResult:
    """Pairwise interaction leakage result for a feature pair (f_i, f_j)."""

    feature_i: str
    feature_j: str
    index_i: int
    index_j: int
    l_raw_pair: float
    l_star_pair: float
    marginal_max_l_star: float
    interaction_gain: float


def audit_pairwise_leakage(
    X: np.ndarray | Sequence[Sequence[Any]],
    y: Sequence[int] | np.ndarray,
    feature_names: Sequence[str],
    threshold: float = 0.85,
    *,
    min_interaction_gain: float = 0.15,
    n_bins_2d: int | None = None,
) -> list[PairwiseLeakageResult]:
    """Detect two-feature interaction leaks (e.g., f_i - f_j encoding label) missed by 1D L*(f).

    Bins each feature into coarse quantile bins (scaled to sqrt(N/25) to prevent sparse-cell
    overfitting) and flags pairs where 2D lookup L*(f_i, f_j) > `threshold` AND exceeds
    the strongest single-feature L*(f) by at least `min_interaction_gain`.
    """
    X_arr = X if isinstance(X, np.ndarray) else np.asarray(X, dtype=object)
    y_arr = np.asarray(y)
    n_samples, n_features = X_arr.shape
    if len(feature_names) != n_features:
        raise ValueError("feature_names length mismatch")
    if len(y_arr) != n_samples or n_samples < 20:
        return []

    _, y_inv = np.unique(y_arr, return_inverse=True)
    class_counts = np.bincount(y_inv)
    n_classes = len(class_counts)
    p_maj = float(np.max(class_counts) / n_samples)
    if p_maj >= 1.0 - 1e-12:
        return []

    bins_2d = (
        n_bins_2d
        if n_bins_2d is not None
        else max(6, min(12, int(np.sqrt(n_samples / 8.0))))
    )
    discretized: list[np.ndarray] = []
    marginal_l_star: list[float] = []
    for idx in range(n_features):
        col = X_arr[:, idx]
        b = _discretize_feature(col, n_bins=bins_2d)
        _, b_inv = np.unique(b, return_inverse=True)
        discretized.append(b_inv)
        _, l_star_1d = compute_leakage_score(col, y_arr, n_bins=bins_2d)
        marginal_l_star.append(l_star_1d)

    findings: list[PairwiseLeakageResult] = []
    for i in range(n_features):
        bi = discretized[i]
        ni = int(np.max(bi)) + 1
        for j in range(i + 1, n_features):
            bj = discretized[j]
            nj = int(np.max(bj)) + 1
            pair_bin = bi * nj + bj
            flat_idx = pair_bin * n_classes + y_inv
            contingency = np.bincount(flat_idx, minlength=ni * nj * n_classes).reshape(
                ni * nj, n_classes
            )
            l_raw_pair = float(np.sum(np.max(contingency, axis=1)) / n_samples)
            l_star_pair = float(np.clip((l_raw_pair - p_maj) / (1.0 - p_maj), 0.0, 1.0))
            marg_max = max(marginal_l_star[i], marginal_l_star[j])
            gain = l_star_pair - marg_max
            if l_star_pair > threshold and gain >= min_interaction_gain:
                findings.append(
                    PairwiseLeakageResult(
                        feature_i=feature_names[i],
                        feature_j=feature_names[j],
                        index_i=i,
                        index_j=j,
                        l_raw_pair=l_raw_pair,
                        l_star_pair=l_star_pair,
                        marginal_max_l_star=marg_max,
                        interaction_gain=gain,
                    )
                )
    findings.sort(key=lambda r: r.l_star_pair, reverse=True)
    return findings
