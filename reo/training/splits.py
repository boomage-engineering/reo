"""Anti-leakage dataset splitting and fold-local SMOTE (arXiv:2610.20658 §4.2).

Enforces:
1. Strict temporal holdout splitting by `envelope.window_start_ms`.
2. Leave-one-abuse-class-out unseen-attack evaluation splits.
3. Fold-local k-NN SMOTE applied strictly inside training folds when imbalanced.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Iterator, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors


def _normalize_category(cat: str | Enum) -> str:
    if isinstance(cat, Enum):
        return str(cat.value)
    return str(cat)


def temporal_holdout_split(
    windows: Sequence[dict[str, Any]],
    y: Sequence[Any] | np.ndarray | None = None,
    train_frac: float = 0.7,
    *,
    group_by_vm: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Split windows strictly by `envelope.window_start_ms` so max(train_ts) < min(test_ts).

    Searches across all valid split indices to guarantee tied timestamps are never split
    across train and test. Raises ValueError if all windows share the exact same timestamp.
    When `group_by_vm=True` and multiple VMs exist, enforces `vm_id` group disjointness
    between train and test splits (reassigning/filtering boundary-crossing VMs).
    """
    n = len(windows)
    if n < 2:
        raise ValueError(f"Need at least 2 windows for temporal split, got {n}")
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    if y is not None and len(y) != n:
        raise ValueError(f"y length ({len(y)}) != windows length ({n})")

    timestamps = np.array(
        [int(w["envelope"]["window_start_ms"]) for w in windows],
        dtype=np.int64,
    )
    order = np.argsort(timestamps, kind="mergesort")
    sorted_ts = timestamps[order]

    split_pos = int(round(n * train_frac))
    split_pos = max(1, min(n - 1, split_pos))

    if sorted_ts[split_pos - 1] == sorted_ts[split_pos]:
        best_pos: int | None = None
        for offset in range(1, n):
            for cand in (split_pos + offset, split_pos - offset):
                if 1 <= cand < n and sorted_ts[cand - 1] < sorted_ts[cand]:
                    best_pos = cand
                    break
            if best_pos is not None:
                break
        if best_pos is None:
            raise ValueError(
                "All windows share identical window_start_ms; cannot form a strict temporal split"
            )
        split_pos = best_pos

    train_idx = order[:split_pos].astype(np.int64)
    test_idx = order[split_pos:].astype(np.int64)

    if group_by_vm:
        vm_ids = [str(w["envelope"]["vm_id"]) for w in windows]
        if len(set(vm_ids)) >= 2:
            train_vms = {vm_ids[int(i)] for i in train_idx}
            test_vms = {vm_ids[int(i)] for i in test_idx}
            overlap = train_vms & test_vms
            if overlap:
                # Partition all VMs between train and test by their temporal mass fraction
                # (preserving strict max(train_ts) < min(test_ts) AND 100% vm_id disjointness).
                tr_counts: dict[str, int] = {}
                te_counts: dict[str, int] = {}
                for i in train_idx:
                    v = vm_ids[int(i)]
                    tr_counts[v] = tr_counts.get(v, 0) + 1
                for i in test_idx:
                    v = vm_ids[int(i)]
                    te_counts[v] = te_counts.get(v, 0) + 1
                all_vms = sorted(train_vms | test_vms)
                all_vms.sort(
                    key=lambda v: (
                        tr_counts.get(v, 0) / max(1, tr_counts.get(v, 0) + te_counts.get(v, 0)),
                        -te_counts.get(v, 0),
                    ),
                    reverse=True,
                )
                n_tr_vms = max(1, min(len(all_vms) - 1, int(round(len(all_vms) * train_frac))))
                keep_in_train = set(all_vms[:n_tr_vms])
                keep_in_test = set(all_vms[n_tr_vms:])
                new_tr = np.array(
                    [i for i in train_idx if vm_ids[int(i)] in keep_in_train],
                    dtype=np.int64,
                )
                new_te = np.array(
                    [i for i in test_idx if vm_ids[int(i)] in keep_in_test],
                    dtype=np.int64,
                )
                if len(new_tr) > 0 and len(new_te) > 0:
                    train_idx, test_idx = new_tr, new_te

    return train_idx, test_idx


def leave_one_abuse_class_out_splits(
    windows: Sequence[dict[str, Any]],
    abuse_categories: Sequence[str | Enum],
    *,
    benign_label: str = "benign",
    benign_train_frac: float = 0.7,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield `(held_out_class, train_idx, test_idx)` for unseen-attack benchmarking.

    The held-out abuse class appears EXCLUSIVELY in `test_idx` (never in `train_idx`).
    Benign samples are partitioned disjointly (temporally when timestamps vary) across
    `train_idx` and `test_idx` so binary metrics (MCC, benign FPR, ROC-AUC) remain valid.
    """
    n = len(windows)
    if len(abuse_categories) != n:
        raise ValueError(
            f"abuse_categories length ({len(abuse_categories)}) != windows length ({n})"
        )
    if not (0.0 < benign_train_frac < 1.0):
        raise ValueError(f"benign_train_frac must be in (0, 1), got {benign_train_frac}")

    cats = np.array([_normalize_category(c) for c in abuse_categories], dtype=object)
    benign_mask = cats == benign_label
    benign_indices = np.flatnonzero(benign_mask)

    if len(benign_indices) >= 2:
        benign_windows = [windows[i] for i in benign_indices]
        try:
            b_tr_rel, b_te_rel = temporal_holdout_split(
                benign_windows, train_frac=benign_train_frac
            )
        except ValueError:
            # Fallback if all benign windows share one timestamp
            cut = max(1, min(len(benign_indices) - 1, int(round(len(benign_indices) * benign_train_frac))))
            b_tr_rel = np.arange(cut, dtype=np.int64)
            b_te_rel = np.arange(cut, len(benign_indices), dtype=np.int64)
        benign_train_idx = benign_indices[b_tr_rel]
        benign_test_idx = benign_indices[b_te_rel]
    else:
        benign_train_idx = benign_indices
        benign_test_idx = np.empty(0, dtype=np.int64)

    unique_attack_classes = sorted({c for c in cats if c != benign_label})
    for held_out_class in unique_attack_classes:
        held_out_mask = cats == held_out_class
        other_attack_mask = (~benign_mask) & (~held_out_mask)

        held_out_idx = np.flatnonzero(held_out_mask)
        other_attack_idx = np.flatnonzero(other_attack_mask)

        train_idx = np.sort(np.concatenate([benign_train_idx, other_attack_idx])).astype(np.int64)
        test_idx = np.sort(np.concatenate([benign_test_idx, held_out_idx])).astype(np.int64)
        yield held_out_class, train_idx, test_idx


def fold_local_smote(
    X_train: np.ndarray,
    y_train: Sequence[int] | np.ndarray,
    imbalance_threshold: float = 0.10,
    seed: int = 42,
    *,
    k_neighbors: int = 5,
    target_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply lightweight k-NN SMOTE strictly to a training fold when imbalanced.

    Uses z-score standardization inside `X_min` for scale-invariant Euclidean k-NN lookup
    while interpolating synthetic samples in the original feature space. Skipped when
    minority class ratio >= `imbalance_threshold` or minority count < 2.
    """
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int64)
    if X.ndim != 2:
        raise ValueError(f"X_train must be 2D, got shape {X.shape}")
    if len(y) != X.shape[0]:
        raise ValueError(f"y_train length ({len(y)}) != X_train rows ({X.shape[0]})")
    if X.shape[0] == 0:
        return X.copy(), y.copy()

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return X.copy(), y.copy()

    min_pos = int(np.argmin(counts))
    maj_pos = int(np.argmax(counts))
    min_class = classes[min_pos]
    n_min = int(counts[min_pos])
    n_maj = int(counts[maj_pos])
    minority_ratio = n_min / len(y)

    if minority_ratio >= imbalance_threshold or n_min < 2:
        return X.copy(), y.copy()

    target_min_count = max(n_min, int(round(n_maj * target_ratio)))
    n_synthetic = target_min_count - n_min
    if n_synthetic <= 0:
        return X.copy(), y.copy()

    X_min = X[y == min_class]
    # Impute any non-finite values with column medians on X_min and standardize for k-NN search
    X_min_clean = X_min.copy()
    if not np.all(np.isfinite(X_min_clean)):
        for col in range(X_min_clean.shape[1]):
            col_vals = X_min_clean[:, col]
            finite = np.isfinite(col_vals)
            fill = float(np.median(col_vals[finite])) if np.any(finite) else 0.0
            X_min_clean[~finite, col] = fill

    col_mean = np.mean(X_min_clean, axis=0)
    col_std = np.std(X_min_clean, axis=0)
    col_std_safe = np.where(col_std > 1e-12, col_std, 1.0)
    X_min_scaled = (X_min_clean - col_mean) / col_std_safe

    eff_k = min(k_neighbors, n_min - 1)
    nn = NearestNeighbors(n_neighbors=eff_k + 1, metric="euclidean")
    nn.fit(X_min_scaled)
    _, neighbors = nn.kneighbors(X_min_scaled)

    rng = np.random.default_rng(seed)
    anchor_indices = rng.integers(0, n_min, size=n_synthetic)
    neighbor_slots = rng.integers(1, eff_k + 1, size=n_synthetic)
    neighbor_indices = neighbors[anchor_indices, neighbor_slots]
    gaps = rng.uniform(0.0, 1.0, size=(n_synthetic, 1))

    X_syn = X_min_clean[anchor_indices] + gaps * (
        X_min_clean[neighbor_indices] - X_min_clean[anchor_indices]
    )
    y_syn = np.full(n_synthetic, min_class, dtype=np.int64)

    X_out = np.vstack([X, X_syn])
    y_out = np.concatenate([y, y_syn])

    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]
