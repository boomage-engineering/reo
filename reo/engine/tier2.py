"""Tier 2 ("System 2") deep inspection escalation (< 1% of VMs).

Invoked strictly when T_t <= 0.2 (or an explicit anomaly flag is raised):
1. Unsupervised HDBSCAN TLS flow clustering (arXiv:2109.03878) using z-score normalized
   numerical features + TF-weighted one-hot encoded categorical handshake features.
2. DNS query entropy & tunneling inspection from the TelemetryWindow snapshot.
3. Pluggable VM process-list snapshotter for ground-truth confirmation & gold-label export.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from sklearn.cluster import HDBSCAN

from reo.schema import AbuseCategory

_KNOWN_ABUSIVE_PROCS: dict[str, AbuseCategory] = {
    "xmrig": AbuseCategory.CRYPTOJACKING,
    "minerd": AbuseCategory.CRYPTOJACKING,
    "cpuminer": AbuseCategory.CRYPTOJACKING,
    "kdevtmpfsi": AbuseCategory.CRYPTOJACKING,
    "kinsing": AbuseCategory.CRYPTOJACKING,
    "masscan": AbuseCategory.SCANNING,
    "zmap": AbuseCategory.SCANNING,
    "nmap": AbuseCategory.SCANNING,
    "hping3": AbuseCategory.DDOS_FLOOD,
    "chisel": AbuseCategory.PROXY_RELAY,
    "3proxy": AbuseCategory.PROXY_RELAY,
    "gost": AbuseCategory.PROXY_RELAY,
    "frpc": AbuseCategory.PROXY_RELAY,
    "iodine": AbuseCategory.C2_BEACON,
    "dnscat2": AbuseCategory.C2_BEACON,
}


@dataclass(frozen=True, slots=True)
class TLSFlowVector:
    """Port-agnostic TLS handshake & encrypted payload feature vector (arXiv:2109.03878)."""

    numerical: dict[str, float]
    categorical: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TLSClusterDecision:
    """Result of matching an escalated TLS flow vector against HDBSCAN clusters."""

    state: str  # "known_benign", "known_malicious", "novel_outlier"
    cluster_id: int
    distance: float
    radius: float
    confidence: float


@dataclass
class _ClusterStats:
    cluster_id: int
    centroid: np.ndarray
    radius: float
    state: str
    size: int


class TLSFlowClusterer:
    """Unsupervised HDBSCAN TLS clusterer with z-score + TF-weighted one-hot features."""

    def __init__(
        self,
        *,
        min_cluster_size: int = 5,
        min_samples: int | None = None,
        radius_quantile: float = 0.95,
        radius_std_mult: float = 2.0,
        purity_threshold: float = 0.85,
    ) -> None:
        self.min_cluster_size = int(min_cluster_size)
        self.min_samples = min_samples
        self.radius_quantile = float(radius_quantile)
        self.radius_std_mult = float(radius_std_mult)
        self.purity_threshold = float(purity_threshold)

        self._num_keys: tuple[str, ...] = ()
        self._num_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._num_std: np.ndarray = np.empty(0, dtype=np.float64)
        self._cat_tokens: tuple[tuple[str, str], ...] = ()
        self._cat_tf_weights: np.ndarray = np.empty(0, dtype=np.float64)
        self._clusters: dict[int, _ClusterStats] = {}
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def cluster_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._clusters))

    def _normalize_flow_input(
        self, flow: TLSFlowVector | dict[str, Any]
    ) -> tuple[dict[str, float], dict[str, str]]:
        if isinstance(flow, TLSFlowVector):
            return flow.numerical, flow.categorical
        if "numerical" in flow or "categorical" in flow:
            return dict(flow.get("numerical", {})), dict(flow.get("categorical", {}))
        num: dict[str, float] = {}
        cat: dict[str, str] = {}
        for k, v in flow.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                num[str(k)] = float(v)
            else:
                cat[str(k)] = str(v)
        return num, cat

    def _transform_batch_with_flags(
        self, flows: Sequence[TLSFlowVector | dict[str, Any]]
    ) -> tuple[np.ndarray, list[bool]]:
        n = len(flows)
        d_num = len(self._num_keys)
        d_cat = len(self._cat_tokens)
        cat_index = {tok: idx for idx, tok in enumerate(self._cat_tokens)}

        X_num = np.zeros((n, d_num), dtype=np.float64)
        X_cat = np.zeros((n, d_cat), dtype=np.float64)
        oov_or_sparse: list[bool] = [False] * n

        for i, flow in enumerate(flows):
            num, cat = self._normalize_flow_input(flow)
            missing_num = 0
            for j, key in enumerate(self._num_keys):
                raw_val = num.get(key)
                if raw_val is None or not math.isfinite(float(raw_val)):
                    X_num[i, j] = self._num_mean[j]
                    missing_num += 1
                else:
                    X_num[i, j] = float(raw_val)

            has_oov_cat = False
            for c_key, c_val in cat.items():
                idx = cat_index.get((str(c_key), str(c_val)))
                if idx is not None:
                    X_cat[i, idx] = self._cat_tf_weights[idx]
                else:
                    has_oov_cat = True

            if (d_num > 0 and (missing_num / float(d_num)) > 0.30) or has_oov_cat:
                oov_or_sparse[i] = True

        if d_num > 0:
            X_num = (X_num - self._num_mean) / self._num_std
        if d_num > 0 and d_cat > 0:
            return np.hstack([X_num, X_cat]), oov_or_sparse
        if d_num > 0:
            return X_num, oov_or_sparse
        return X_cat, oov_or_sparse

    def _transform_batch(
        self, flows: Sequence[TLSFlowVector | dict[str, Any]]
    ) -> np.ndarray:
        X, _ = self._transform_batch_with_flags(flows)
        return X

    def fit(
        self,
        flows: Sequence[TLSFlowVector | dict[str, Any]],
        labels: Sequence[str | int] | None = None,
    ) -> TLSFlowClusterer:
        """Fit HDBSCAN clusters on historical TLS flow feature vectors."""
        if len(flows) < max(self.min_cluster_size, 2):
            raise ValueError(
                f"Need at least {max(self.min_cluster_size, 2)} flows to fit HDBSCAN"
            )
        if labels is not None and len(labels) != len(flows):
            raise ValueError("labels length must match flows length")

        parsed = [self._normalize_flow_input(f) for f in flows]
        num_keys = sorted({k for num, _ in parsed for k in num})
        self._num_keys = tuple(num_keys)

        n = len(parsed)
        if self._num_keys:
            raw_num = np.array(
                [
                    [
                        float(num[k])
                        if (k in num and math.isfinite(float(num[k])))
                        else math.nan
                        for k in self._num_keys
                    ]
                    for num, _ in parsed
                ],
                dtype=np.float64,
            )
            means = np.nanmean(raw_num, axis=0)
            stds = np.nanstd(raw_num, axis=0)
            self._num_mean = np.where(np.isnan(means), 0.0, means)
            self._num_std = np.maximum(np.where(np.isnan(stds), 1.0, stds), 1e-6)
        else:
            self._num_mean = np.empty(0, dtype=np.float64)
            self._num_std = np.empty(0, dtype=np.float64)

        token_counts: Counter[tuple[str, str]] = Counter()
        for _, cat in parsed:
            for k, v in cat.items():
                token_counts[(str(k), str(v))] += 1

        self._cat_tokens = tuple(sorted(token_counts))
        if self._cat_tokens:
            # TF weighting per arXiv:2109.03878
            self._cat_tf_weights = np.array(
                [token_counts[tok] / float(n) for tok in self._cat_tokens],
                dtype=np.float64,
            )
        else:
            self._cat_tf_weights = np.empty(0, dtype=np.float64)

        X = self._transform_batch(flows)
        clusterer = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric="euclidean",
        )
        cluster_labels = clusterer.fit_predict(X)

        self._clusters = {}
        unique_cids = sorted(int(c) for c in set(cluster_labels) if int(c) >= 0)
        for cid in unique_cids:
            mask = cluster_labels == cid
            members = X[mask]
            centroid = np.mean(members, axis=0)
            dists = np.linalg.norm(members - centroid, axis=1)
            q_rad = float(np.quantile(dists, self.radius_quantile))
            s_rad = float(np.mean(dists) + self.radius_std_mult * np.std(dists))
            radius = max(q_rad, s_rad, 0.75)

            state = "novel_outlier"
            if labels is not None:
                c_labels = [labels[idx] for idx in np.flatnonzero(mask)]
                mal_cnt = sum(
                    1
                    for lb in c_labels
                    if str(lb).lower() in {"1", "malicious", "known_malicious", "abuse"}
                )
                ben_cnt = sum(
                    1
                    for lb in c_labels
                    if str(lb).lower() in {"0", "benign", "known_benign"}
                )
                total = max(len(c_labels), 1)
                if mal_cnt / total >= self.purity_threshold:
                    state = "known_malicious"
                elif ben_cnt / total >= self.purity_threshold:
                    state = "known_benign"

            self._clusters[cid] = _ClusterStats(
                cluster_id=cid,
                centroid=centroid,
                radius=radius,
                state=state,
                size=int(np.sum(mask)),
            )

        self._fitted = True
        return self

    def label_cluster(self, cluster_id: int, state: str) -> None:
        """Assign or update a cluster's state ('known_benign', 'known_malicious', 'novel_outlier')."""
        if state not in {"known_benign", "known_malicious", "novel_outlier"}:
            raise ValueError(f"Invalid cluster state: {state!r}")
        if cluster_id not in self._clusters:
            raise KeyError(f"Unknown cluster_id: {cluster_id}")
        self._clusters[cluster_id].state = state

    def classify_batch(
        self, flows: Sequence[TLSFlowVector | dict[str, Any]]
    ) -> list[TLSClusterDecision]:
        """Classify escalated TLS flows against fitted HDBSCAN cluster centroids."""
        if not self._fitted:
            raise RuntimeError("TLSFlowClusterer must be fitted before classify")
        if not flows:
            return []
        if not self._clusters:
            return [
                TLSClusterDecision(
                    state="novel_outlier",
                    cluster_id=-1,
                    distance=math.inf,
                    radius=0.0,
                    confidence=1.0,
                )
                for _ in flows
            ]

        X, oov_or_sparse = self._transform_batch_with_flags(flows)
        cids = list(self._clusters.keys())
        centroids = np.vstack([self._clusters[c].centroid for c in cids])
        radii = np.array([max(self._clusters[c].radius, 1e-6) for c in cids], dtype=np.float64)

        decisions: list[TLSClusterDecision] = []
        for idx, row in enumerate(X):
            dists = np.linalg.norm(centroids - row, axis=1)
            norm_dists = dists / radii
            if oov_or_sparse[idx]:
                best_pos = int(np.argmin(norm_dists))
                best_dist = float(dists[best_pos])
                stats = self._clusters[cids[best_pos]]
                decisions.append(
                    TLSClusterDecision(
                        state="novel_outlier",
                        cluster_id=-1,
                        distance=best_dist if math.isfinite(best_dist) else math.inf,
                        radius=stats.radius,
                        confidence=0.85,
                    )
                )
                continue
            within_mask = norm_dists <= 1.0
            if np.any(within_mask):
                cand_indices = np.flatnonzero(within_mask)
                best_pos = int(cand_indices[int(np.argmin(norm_dists[cand_indices]))])
                best_cid = cids[best_pos]
                best_dist = float(dists[best_pos])
                stats = self._clusters[best_cid]
                ratio = best_dist / max(stats.radius, 1e-6)
                conf = max(0.0, min(1.0, 1.0 - 0.5 * ratio))
                decisions.append(
                    TLSClusterDecision(
                        state=stats.state,
                        cluster_id=best_cid,
                        distance=best_dist,
                        radius=stats.radius,
                        confidence=conf,
                    )
                )
            else:
                best_pos = int(np.argmin(norm_dists))
                best_dist = float(dists[best_pos])
                stats = self._clusters[cids[best_pos]]
                if not math.isfinite(best_dist):
                    conf = 1.0
                else:
                    margin = (best_dist - stats.radius) / max(stats.radius, 1e-6)
                    conf = min(1.0, 0.6 + 0.4 * min(max(margin, 0.0), 1.0))
                decisions.append(
                    TLSClusterDecision(
                        state="novel_outlier",
                        cluster_id=-1,
                        distance=best_dist,
                        radius=stats.radius,
                        confidence=conf,
                    )
                )
        return decisions

    def classify(self, flow: TLSFlowVector | dict[str, Any]) -> TLSClusterDecision:
        return self.classify_batch([flow])[0]


# ---------------------------------------------------------------------------
# Pluggable VM process-list snapshotter
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProcessInfo:
    """Single process entry observed in a VM snapshot."""

    pid: int
    name: str
    cpu_pct: float
    exe_hash: str = ""
    suspicious: bool = False


@dataclass(frozen=True, slots=True)
class ProcessSnapshot:
    """Out-of-band process-tree summary for an escalated VM."""

    vm_id: str
    processes: list[ProcessInfo]
    suspicious_processes: list[str]
    suspected_category: AbuseCategory | None = None


class ProcessSnapshotter(ABC):
    """Abstract interface for out-of-band VM process snapshotting."""

    @abstractmethod
    def snapshot(self, vm_id: str) -> ProcessSnapshot:
        """Capture running processes inside the escalated VM."""


class MockProcessSnapshotter(ProcessSnapshotter):
    """Deterministic mock process snapshotter for CI and simulation."""

    def __init__(self, vm_processes: dict[str, list[ProcessInfo]] | None = None) -> None:
        self._vm_processes: dict[str, list[ProcessInfo]] = dict(vm_processes or {})
        self.call_count: int = 0

    def register_vm(self, vm_id: str, processes: list[ProcessInfo]) -> None:
        self._vm_processes[vm_id] = list(processes)

    def snapshot(self, vm_id: str) -> ProcessSnapshot:
        self.call_count += 1
        procs = self._vm_processes.get(
            vm_id,
            [
                ProcessInfo(pid=101, name="node", cpu_pct=12.0, suspicious=False),
                ProcessInfo(pid=102, name="python3", cpu_pct=8.0, suspicious=False),
            ],
        )
        suspicious: list[str] = []
        suspected_cat: AbuseCategory | None = None
        for p in procs:
            lname = p.name.lower()
            matched_cat = _KNOWN_ABUSIVE_PROCS.get(lname)
            if p.suspicious or matched_cat is not None:
                suspicious.append(p.name)
                if suspected_cat is None and matched_cat is not None:
                    suspected_cat = matched_cat
        return ProcessSnapshot(
            vm_id=vm_id,
            processes=list(procs),
            suspicious_processes=suspicious,
            suspected_category=suspected_cat,
        )


# ---------------------------------------------------------------------------
# Tier 2 Escalator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Tier2Verdict:
    """Deep inspection verdict produced by Tier 2 escalation."""

    vm_id: str
    confirmed_abuse: bool
    abuse_category: AbuseCategory
    tls_cluster_state: str
    gold_label: dict[str, Any] | None
    evidence: dict[str, Any]
    escalated: bool = True


def _infer_category_from_window(
    window: dict[str, Any],
    proc_snapshot: ProcessSnapshot,
    tls_state: str,
) -> AbuseCategory:
    if proc_snapshot.suspected_category is not None:
        return proc_snapshot.suspected_category

    fs = window["fanout_scan"]
    df = window["directional_flow"]
    dr = window["dns_reputation"]
    hc = window["host_context"]

    if int(fs["leaky_bucket_overflows"]) > 0 or float(fs["syn_ack_ratio"]) >= 8.0:
        return AbuseCategory.DDOS_FLOOD
    if int(fs["unique_dst_ip_port_pairs"]) >= 100 and float(fs["failed_conn_ratio"]) >= 0.35:
        return AbuseCategory.SCANNING
    if (
        int(dr["dst_known_mining_pool_hits"]) > 0
        or (
            float(df["periodicity_score"]) >= 0.7
            and float(hc["cgroup_cpu_util_mean"]) >= 0.75
            and float(hc["interactive_io_ratio"]) <= 0.15
        )
    ):
        return AbuseCategory.CRYPTOJACKING
    if float(dr["dns_high_entropy_label_count"]) >= 8 or float(dr["dns_nxdomain_ratio"]) >= 0.35:
        return AbuseCategory.C2_BEACON
    if abs(float(df["bytes_out_in_ratio"]) - 1.0) <= 0.35 and int(fs["unique_dst_asns"]) >= 15:
        return AbuseCategory.PROXY_RELAY
    if tls_state == "known_malicious":
        return AbuseCategory.C2_BEACON
    if float(dr["dst_reputation_bad_ratio"]) >= 0.35 or float(dr["raw_ip_conn_ratio"]) >= 0.75:
        return AbuseCategory.UNKNOWN_SUSPICIOUS
    return AbuseCategory.BENIGN


class Tier2Escalator:
    """System 2 deep escalation invoked ONLY when T_t <= 0.2 or explicit anomaly."""

    def __init__(
        self,
        *,
        tls_clusterer: TLSFlowClusterer | None = None,
        process_snapshotter: ProcessSnapshotter | None = None,
        trust_cutoff: float = 0.20,
    ) -> None:
        self.tls_clusterer = tls_clusterer or TLSFlowClusterer()
        self.process_snapshotter = process_snapshotter or MockProcessSnapshotter()
        self.trust_cutoff = float(trust_cutoff)
        self.escalation_count: int = 0

    def should_escalate(
        self,
        window: dict[str, Any],
        *,
        explicit_anomaly: bool = False,
    ) -> bool:
        if explicit_anomaly:
            return True
        verdict = window.get("realtime_verdict")
        if not verdict:
            return False
        if bool(verdict.get("tier2_escalated", False)):
            return True
        return float(verdict.get("trust_ema_tt", 1.0)) <= self.trust_cutoff

    def escalate(
        self,
        window: dict[str, Any],
        *,
        tls_flows: Sequence[TLSFlowVector | dict[str, Any]] | None = None,
        explicit_anomaly: bool = False,
    ) -> Tier2Verdict:
        """Perform deep TLS/DNS/process inspection ONLY if T_t <= 0.2 or explicit anomaly."""
        vm_id = str(window["envelope"]["vm_id"])
        fallback_tls = str(window["tls_profile"]["tls_hdbscan_cluster_state"])

        if not self.should_escalate(window, explicit_anomaly=explicit_anomaly):
            return Tier2Verdict(
                vm_id=vm_id,
                confirmed_abuse=False,
                abuse_category=AbuseCategory.BENIGN,
                tls_cluster_state=fallback_tls,
                gold_label=None,
                evidence={
                    "skipped": True,
                    "reason": "trust_above_cutoff_and_no_explicit_anomaly",
                },
                escalated=False,
            )

        self.escalation_count += 1

        # 1. TLS flow clustering inspection (arXiv:2109.03878)
        tls_decisions: list[TLSClusterDecision] = []
        tls_state = fallback_tls
        if tls_flows and self.tls_clusterer.is_fitted:
            tls_decisions = self.tls_clusterer.classify_batch(tls_flows)
            states = [d.state for d in tls_decisions]
            if "known_malicious" in states:
                tls_state = "known_malicious"
            elif "novel_outlier" in states:
                tls_state = "novel_outlier"
            elif "known_benign" in states:
                tls_state = "known_benign"

        # 2. DNS query entropy & reputation evaluation
        dr = window["dns_reputation"]
        dns_entropy_alert = (
            int(dr["dns_high_entropy_label_count"]) >= 6
            or (
                float(dr["dns_nxdomain_ratio"]) >= 0.30
                and float(dr["dns_query_rate"]) >= 8.0
            )
        )

        # 3. Process-list snapshot
        proc_snapshot = self.process_snapshotter.snapshot(vm_id)

        # 4. Synthesize confirmation & gold label
        inferred_cat = _infer_category_from_window(window, proc_snapshot, tls_state)
        verdict = window.get("realtime_verdict", {})
        triggered = list(verdict.get("triggered_heuristics", []))

        has_strong_signal = (
            bool(proc_snapshot.suspicious_processes)
            or tls_state == "known_malicious"
            or dns_entropy_alert
            or (
                inferred_cat != AbuseCategory.BENIGN
                and (len(triggered) >= 1 or tls_state == "novel_outlier")
            )
        )
        net_clean = (
            float(dr["raw_ip_conn_ratio"]) < 0.30
            and float(dr["dst_reputation_bad_ratio"]) < 0.10
            and int(dr["dst_known_mining_pool_hits"]) == 0
        )

        # Confirmed benign only if BOTH TLS is known_benign AND host/network signals confirm benign
        if (
            not proc_snapshot.suspicious_processes
            and tls_state == "known_benign"
            and not dns_entropy_alert
            and not triggered
            and net_clean
        ):
            confirmed_abuse = False
            inferred_cat = AbuseCategory.BENIGN
            verdict_status = "confirmed_benign"
        else:
            confirmed_abuse = bool(has_strong_signal)
            if confirmed_abuse:
                verdict_status = "confirmed_abuse"
            else:
                inferred_cat = AbuseCategory.BENIGN
                verdict_status = "unconfirmed"

        confidence = 0.95 if (proc_snapshot.suspicious_processes or tls_state == "known_malicious") else 0.85
        # Never emit y=0 gold labels from absence of hardcoded process names when signals are unconfirmed
        if confirmed_abuse or verdict_status == "confirmed_benign":
            gold_label: dict[str, Any] | None = {
                "vm_id": vm_id,
                "window": copy.deepcopy(window),
                "y": 1 if confirmed_abuse else 0,
                "abuse_category": inferred_cat.value,
                "confidence": confidence,
                "source": "tier2_escalation",
            }
        else:
            gold_label = None

        evidence = {
            "skipped": False,
            "verdict_status": verdict_status,
            "tls_cluster_state": tls_state,
            "tls_flows_inspected": len(tls_decisions),
            "tls_cluster_ids": [d.cluster_id for d in tls_decisions],
            "dns_entropy_alert": dns_entropy_alert,
            "dns_high_entropy_label_count": int(dr["dns_high_entropy_label_count"]),
            "dns_nxdomain_ratio": float(dr["dns_nxdomain_ratio"]),
            "suspicious_processes": list(proc_snapshot.suspicious_processes),
            "triggered_heuristics": triggered,
        }

        return Tier2Verdict(
            vm_id=vm_id,
            confirmed_abuse=confirmed_abuse,
            abuse_category=inferred_cat,
            tls_cluster_state=tls_state,
            gold_label=gold_label,
            evidence=evidence,
            escalated=True,
        )
