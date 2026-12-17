"""Tier 1 ("System 1") ultra-fast CPU trust scorer.

Supports three operational modes:
- ``heuristic_only``: Deterministic fallback using the versioned HeuristicBank.
- ``cold_start``: HeuristicBank + IsolationForest trained strictly on verified-benign baselines.
- ``gbdt``: HeuristicBank + shallow LightGBM (n_estimators=40, max_depth=5, num_leaves=15)
  trained on the 22 fast behavioral features from ``reo.schema.TIER1_FAST_FEATURES``.

Single-window LightGBM scoring compiles the shallow tree ensemble into a lightweight
in-memory tuple tree walker to eliminate Python/C FFI overhead (~4-10 us/window on CPU),
while batch scoring uses LightGBM's vectorized C++ predictor (~1 us/window).
"""

from __future__ import annotations

import base64
import json
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import IsolationForest

from reo.engine.heuristics import BankEvaluation, HeuristicBank
from reo.schema import (
    TIER1_FAST_FEATURES,
    TLS_CLUSTER_STATE_MAP,
)

ScorerMode = Literal["heuristic_only", "cold_start", "gbdt"]

_VALID_MODES: frozenset[str] = frozenset({"heuristic_only", "cold_start", "gbdt"})


def _clip01(val: float) -> float:
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return val


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _extract_fast_list(window: dict[str, Any]) -> list[float]:
    """Extract the 22 TIER1_FAST_FEATURES as a Python list without NumPy overhead."""
    df = window["directional_flow"]
    fs = window["fanout_scan"]
    tp = window["tls_profile"]
    dr = window["dns_reputation"]
    hc = window["host_context"]
    return [
        float(df["egress_pkt_len_median"]),
        float(df["egress_iat_cv"]),
        float(df["small_pkt_ratio_egress"]),
        float(df["bytes_out_in_ratio"]),
        float(df["periodicity_score"]),
        float(fs["unique_dst_ip_port_pairs"]),
        float(fs["dst_port_entropy"]),
        float(fs["syn_ack_ratio"]),
        float(fs["failed_conn_ratio"]),
        float(fs["active_tcp_udp_conns"]),
        float(fs["max_dst_ip_bucket_level"]),
        float(fs["leaky_bucket_overflows"]),
        float(tp["tls_nonstandard_port_ratio"]),
        TLS_CLUSTER_STATE_MAP.get(str(tp["tls_hdbscan_cluster_state"]), 0.0),
        float(dr["dns_nxdomain_ratio"]),
        float(dr["dns_high_entropy_label_count"]),
        float(dr["raw_ip_conn_ratio"]),
        float(dr["trusted_asn_cdn_ratio"]),
        float(dr["dst_reputation_bad_ratio"]),
        float(hc["cgroup_cpu_util_mean"]),
        float(hc["cpu_to_egress_kbps_ratio"]),
        float(hc["interactive_io_ratio"]),
    ]


# Compiled node tuple: (split_feature, threshold, default_left, left_node, right_node)
# Leaf tuple: (None, None, None, leaf_value, None)
_CompiledNode = tuple[int | None, float | None, bool | None, Any, Any]


def _compile_lgb_node(node: dict[str, Any]) -> _CompiledNode | None:
    if "leaf_value" in node:
        return (None, None, None, float(node["leaf_value"]), None)
    if node.get("decision_type", "<=") != "<=":
        return None
    left = _compile_lgb_node(node["left_child"])
    right = _compile_lgb_node(node["right_child"])
    if left is None or right is None:
        return None
    return (
        int(node["split_feature"]),
        float(node["threshold"]),
        bool(node.get("default_left", True)),
        left,
        right,
    )


def _compile_lgb_booster(booster: lgb.Booster) -> list[_CompiledNode] | None:
    dump = booster.dump_model()
    if dump.get("objective", "").split()[0] != "binary":
        return None
    if dump.get("average_output", False):
        return None
    compiled: list[_CompiledNode] = []
    for tree_info in dump.get("tree_info", []):
        root = _compile_lgb_node(tree_info["tree_structure"])
        if root is None:
            return None
        compiled.append(root)
    return compiled


def _eval_compiled_trees(trees: list[_CompiledNode], x: list[float]) -> float:
    raw = 0.0
    for feat, thr, default_left, left, right in trees:
        while feat is not None:
            val = x[feat]
            if math.isnan(val):
                feat, thr, default_left, left, right = left if default_left else right
            elif val <= thr:  # type: ignore[operator]
                feat, thr, default_left, left, right = left
            else:
                feat, thr, default_left, left, right = right
        raw += left
    return _sigmoid(raw)


@dataclass(frozen=True, slots=True)
class ScoringResult:
    """Result of Tier 1 scoring on a single TelemetryWindow."""

    p_abuse: float
    s_t: float
    heuristic_eval: BankEvaluation
    ml_p_abuse: float = 0.0
    mode: str = "heuristic_only"
    latency_us: float = 0.0


class Tier1Scorer:
    """Tier 1 ("System 1") trust scorer combining heuristics with IF or shallow GBDT."""

    def __init__(
        self,
        mode: ScorerMode = "heuristic_only",
        *,
        heuristic_bank: HeuristicBank | None = None,
        if_weight: float = 0.45,
        gbdt_weight: float = 0.70,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_MODES)}")
        self.mode: ScorerMode = mode
        self.heuristic_bank = heuristic_bank or HeuristicBank()
        self.if_weight = float(if_weight)
        self.gbdt_weight = float(gbdt_weight)

        self._if_model: IsolationForest | None = None
        self._if_offset: float = 0.0
        self._if_scale: float = 0.15

        self._gbdt_classifier: lgb.LGBMClassifier | None = None
        self._gbdt_booster: lgb.Booster | None = None
        self._compiled_trees: list[_CompiledNode] | None = None

    def fit_isolation_forest(
        self,
        X_benign: np.ndarray,
        *,
        n_estimators: int = 64,
        contamination: float = 0.02,
        random_state: int = 42,
        switch_mode: bool = True,
    ) -> Tier1Scorer:
        """Fit cold-start IsolationForest strictly on verified-benign feature baselines."""
        X_arr = np.asarray(X_benign, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(TIER1_FAST_FEATURES):
            raise ValueError(
                f"Expected shape (N, {len(TIER1_FAST_FEATURES)}), got {X_arr.shape}"
            )
        if X_arr.shape[0] < 10:
            raise ValueError("Need at least 10 benign samples to fit IsolationForest")

        model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(X_arr)
        scores = model.decision_function(X_arr)
        # Calibrate around the anomaly boundary (decision_function == 0.0) and benign spread.
        std = float(np.std(scores))
        self._if_scale = max(std, 0.05)
        self._if_offset = 0.0
        self._if_model = model
        if switch_mode:
            self.mode = "cold_start"
        return self

    def fit_gbdt(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        n_estimators: int = 40,
        max_depth: int = 5,
        num_leaves: int = 15,
        learning_rate: float = 0.08,
        random_state: int = 42,
        switch_mode: bool = True,
    ) -> Tier1Scorer:
        """Fit shallow LightGBM on the 22 leakage-checked fast behavioral features."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int32)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(TIER1_FAST_FEATURES):
            raise ValueError(
                f"Expected shape (N, {len(TIER1_FAST_FEATURES)}), got {X_arr.shape}"
            )
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of rows")

        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            max_depth=max_depth,
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            n_jobs=1,
            verbose=-1,
            random_state=random_state,
        )
        clf.fit(X_arr, y_arr)
        self._gbdt_classifier = clf
        self._gbdt_booster = clf.booster_
        self._compiled_trees = _compile_lgb_booster(self._gbdt_booster)
        if switch_mode:
            self.mode = "gbdt"
        return self

    def _if_prob_single(self, x_list: list[float]) -> float:
        if self._if_model is None:
            return 0.0
        arr = np.asarray([x_list], dtype=np.float64)
        dec = float(self._if_model.decision_function(arr)[0])
        return _sigmoid(-(dec - self._if_offset) / self._if_scale)

    def _if_prob_batch(self, X: np.ndarray) -> np.ndarray:
        if self._if_model is None:
            return np.zeros(X.shape[0], dtype=np.float64)
        dec = self._if_model.decision_function(X)
        z = np.clip(-(dec - self._if_offset) / self._if_scale, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def _gbdt_prob_single(self, x_list: list[float]) -> float:
        if self._compiled_trees is not None:
            return _eval_compiled_trees(self._compiled_trees, x_list)
        if self._gbdt_booster is not None:
            arr = np.asarray([x_list], dtype=np.float64)
            return float(self._gbdt_booster.predict(arr)[0])
        return 0.0

    def _gbdt_prob_batch(self, X: np.ndarray) -> np.ndarray:
        if self._gbdt_booster is None:
            return np.zeros(X.shape[0], dtype=np.float64)
        preds = np.asarray(self._gbdt_booster.predict(X), dtype=np.float64)
        return np.clip(preds, 0.0, 1.0)

    def _combine(self, h_risk: float, ml_p: float, active_mode: str) -> float:
        if active_mode == "heuristic_only":
            return _clip01(h_risk)
        if active_mode == "cold_start":
            if self._if_model is None:
                return _clip01(h_risk)
            blended = self.if_weight * ml_p + (1.0 - self.if_weight) * h_risk
            # Preserve baseline safety fuses when heuristics clearly trigger.
            if h_risk >= 0.70:
                blended = max(blended, 0.85 * h_risk)
            return _clip01(blended)
        if active_mode == "gbdt":
            if self._gbdt_booster is None:
                return _clip01(h_risk)
            blended = self.gbdt_weight * ml_p + (1.0 - self.gbdt_weight) * h_risk
            if h_risk >= 0.80:
                blended = max(blended, 0.85 * h_risk)
            return _clip01(blended)
        return _clip01(h_risk)

    def score_window(self, window: dict[str, Any]) -> ScoringResult:
        """Score a single TelemetryWindow and return (p_abuse, s_t, heuristic_eval)."""
        t0 = time.perf_counter_ns()
        h_eval = self.heuristic_bank.evaluate(window)
        h_risk = h_eval.heuristic_risk_score

        ml_p = 0.0
        effective_mode = self.mode
        if self.mode == "gbdt":
            if self._gbdt_booster is not None:
                ml_p = self._gbdt_prob_single(_extract_fast_list(window))
            else:
                effective_mode = "heuristic_only"
        elif self.mode == "cold_start":
            if self._if_model is not None:
                ml_p = self._if_prob_single(_extract_fast_list(window))
            else:
                effective_mode = "heuristic_only"

        p_abuse = self._combine(h_risk, ml_p, effective_mode)
        s_t = _clip01(1.0 - p_abuse)
        latency_us = (time.perf_counter_ns() - t0) / 1000.0
        return ScoringResult(
            p_abuse=p_abuse,
            s_t=s_t,
            heuristic_eval=h_eval,
            ml_p_abuse=ml_p,
            mode=effective_mode,
            latency_us=latency_us,
        )

    def score_batch(self, windows: list[dict[str, Any]]) -> list[ScoringResult]:
        """Vectorized batch scoring over a list of TelemetryWindow dicts."""
        n = len(windows)
        if n == 0:
            return []

        t0 = time.perf_counter_ns()
        h_evals = [self.heuristic_bank.evaluate(w) for w in windows]

        effective_mode = self.mode
        if self.mode == "gbdt" and self._gbdt_booster is not None:
            X = np.array([_extract_fast_list(w) for w in windows], dtype=np.float64)
            ml_probs = self._gbdt_prob_batch(X)
        elif self.mode == "cold_start" and self._if_model is not None:
            X = np.array([_extract_fast_list(w) for w in windows], dtype=np.float64)
            ml_probs = self._if_prob_batch(X)
        else:
            effective_mode = "heuristic_only"
            ml_probs = np.zeros(n, dtype=np.float64)

        total_us = (time.perf_counter_ns() - t0) / 1000.0
        per_row_us = total_us / n

        results: list[ScoringResult] = []
        for idx, h_eval in enumerate(h_evals):
            ml_p = float(ml_probs[idx])
            p_abuse = self._combine(h_eval.heuristic_risk_score, ml_p, effective_mode)
            results.append(
                ScoringResult(
                    p_abuse=p_abuse,
                    s_t=_clip01(1.0 - p_abuse),
                    heuristic_eval=h_eval,
                    ml_p_abuse=ml_p,
                    mode=effective_mode,
                    latency_us=per_row_us,
                )
            )
        return results

    def save(self, path: str | Path) -> Path:
        """Persist scorer configuration, thresholds, and fitted ML artifacts to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "mode": self.mode,
            "if_weight": self.if_weight,
            "gbdt_weight": self.gbdt_weight,
            "heuristic_version": self.heuristic_bank.version,
            "heuristic_thresholds": self.heuristic_bank.thresholds,
            "if_offset": self._if_offset,
            "if_scale": self._if_scale,
            "gbdt_model_str": (
                self._gbdt_booster.model_to_string() if self._gbdt_booster is not None else None
            ),
            "if_model_b64": (
                base64.b64encode(pickle.dumps(self._if_model)).decode("ascii")
                if self._if_model is not None
                else None
            ),
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> Tier1Scorer:
        """Load a persisted Tier1Scorer artifact from JSON."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        bank = HeuristicBank()
        thresholds = payload.get("heuristic_thresholds", {})
        if thresholds:
            bank.apply_threshold_overrides(thresholds)
        if "heuristic_version" in payload:
            bank.version = str(payload["heuristic_version"])

        scorer = cls(
            mode=payload.get("mode", "heuristic_only"),
            heuristic_bank=bank,
            if_weight=float(payload.get("if_weight", 0.45)),
            gbdt_weight=float(payload.get("gbdt_weight", 0.70)),
        )
        scorer._if_offset = float(payload.get("if_offset", 0.0))
        scorer._if_scale = float(payload.get("if_scale", 0.15))

        gbdt_str = payload.get("gbdt_model_str")
        if gbdt_str:
            booster = lgb.Booster(model_str=gbdt_str)
            scorer._gbdt_booster = booster
            scorer._compiled_trees = _compile_lgb_booster(booster)

        if_b64 = payload.get("if_model_b64")
        if if_b64:
            scorer._if_model = pickle.loads(base64.b64decode(if_b64.encode("ascii")))

        return scorer
