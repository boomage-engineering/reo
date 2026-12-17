"""Jev / distilled SecJev single-pass auditor clients (arXiv:2610.01079, 2610.03073)."""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reo.auditor.sanitizer import SanitizedAuditContext, assert_zero_raw_guest_strings
from reo.schema import AbuseCategory, FEATURE_NAMES, TLS_CLUSTER_STATE_MAP

logger = logging.getLogger(__name__)


class JevClientError(RuntimeError):
    """Raised by a JevAuditorClient when fail_open is disabled and inference fails."""


@dataclass(frozen=True, slots=True)
class JevJudgment:
    """Single-pass typed judgment returned by a Jev / SecJev auditor backend."""

    p_malicious: float
    abuse_category: AbuseCategory | str
    confidence_tier: str
    recommended_action: str
    latency_ms: float
    backend: str

    @property
    def is_fail_open(self) -> bool:
        return self.recommended_action == "fail_open_skip" or self.backend.endswith("_fail_open")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _confidence_from_prob(p: float) -> str:
    if p >= 0.85 or p <= 0.15:
        return "high"
    if p >= 0.65 or p <= 0.35:
        return "medium"
    return "low"


def _action_from_prob(p: float) -> str:
    if p >= 0.90:
        return "cut_and_escalate"
    if p >= 0.75:
        return "restrict_allowlist"
    if p >= 0.55:
        return "throttle"
    if p >= 0.30:
        return "monitor"
    return "allow"


def _parse_abuse_category(raw: Any) -> AbuseCategory:
    text = str(raw).strip().lower()
    for cat in AbuseCategory:
        if cat.value == text:
            return cat
    return AbuseCategory.UNKNOWN_SUSPICIOUS


def _extract_sanitized_feature_vector(ctx: SanitizedAuditContext) -> np.ndarray:
    """Extract ordered numeric feature vector directly from SanitizedAuditContext."""
    sections: dict[str, dict[str, Any]] = {
        "directional_flow": ctx.directional_flow,
        "fanout_scan": ctx.fanout_scan,
        "tls_profile": ctx.tls_profile,
        "dns_reputation": ctx.dns_reputation,
        "host_context": ctx.host_context,
    }
    vec = np.empty(len(FEATURE_NAMES), dtype=np.float64)
    for idx, full_name in enumerate(FEATURE_NAMES):
        sec, key = full_name.split(".", 1)
        val = sections[sec][key]
        if key == "tls_hdbscan_cluster_state":
            vec[idx] = TLS_CLUSTER_STATE_MAP.get(str(val), 0.0)
        else:
            vec[idx] = float(val)
    return vec


class JevAuditorClient(ABC):
    """Abstract single-pass Jev / SecJev decision interface."""

    @abstractmethod
    def judge(self, context: SanitizedAuditContext) -> JevJudgment:
        """Score a sanitized telemetry context without generating free-form prose."""

    def judge_batch(self, contexts: list[SanitizedAuditContext]) -> list[JevJudgment]:
        """Score a batch of sanitized contexts."""
        return [self.judge(ctx) for ctx in contexts]


class HostedJevHTTPClient(JevAuditorClient):
    """Calls a TypeSafe Jev / OpenAI-compatible typed decision HTTP endpoint."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: str | None = None,
        model: str = "jev-sec-1.5b",
        timeout_s: float = 5.0,
        fail_open: bool = True,
        openai_compatible: bool = True,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.model = model
        self.timeout_s = float(timeout_s)
        self.fail_open = bool(fail_open)
        self.openai_compatible = bool(openai_compatible)

    def _build_request_body(self, context: SanitizedAuditContext) -> bytes:
        query_text = context.to_jev_query()
        if self.openai_compatible:
            body: dict[str, Any] = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 96,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "jev_judgment",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "p_malicious",
                                "abuse_category",
                                "confidence_tier",
                                "recommended_action",
                            ],
                            "properties": {
                                "p_malicious": {"type": "number", "minimum": 0, "maximum": 1},
                                "abuse_category": {
                                    "type": "string",
                                    "enum": [c.value for c in AbuseCategory],
                                },
                                "confidence_tier": {
                                    "type": "string",
                                    "enum": ["low", "medium", "high"],
                                },
                                "recommended_action": {"type": "string"},
                            },
                        },
                    },
                },
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Reo's single-pass SecJev security auditor. "
                            "Classify sanitized VM telemetry strictly as JSON."
                        ),
                    },
                    {"role": "user", "content": query_text},
                ],
            }
        else:
            body = {
                "model": self.model,
                "context": context.to_dict(),
                "query": query_text,
            }
        return json.dumps(body).encode("utf-8")

    def _parse_response(self, raw_bytes: bytes, latency_ms: float) -> JevJudgment:
        data = json.loads(raw_bytes.decode("utf-8"))
        if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
            content = data["choices"][0]["message"]["content"]
            payload = json.loads(content) if isinstance(content, str) else content
        else:
            payload = data

        p_mal = min(1.0, max(0.0, float(payload["p_malicious"])))
        cat = _parse_abuse_category(payload.get("abuse_category", "unknown_suspicious"))
        conf = str(payload.get("confidence_tier") or _confidence_from_prob(p_mal))
        if conf not in ("low", "medium", "high"):
            conf = _confidence_from_prob(p_mal)
        action = str(payload.get("recommended_action") or _action_from_prob(p_mal))
        return JevJudgment(
            p_malicious=round(p_mal, 4),
            abuse_category=cat,
            confidence_tier=conf,
            recommended_action=action,
            latency_ms=round(latency_ms, 3),
            backend=f"hosted_jev:{self.model}",
        )

    def judge(self, context: SanitizedAuditContext) -> JevJudgment:
        assert_zero_raw_guest_strings(context)
        t0 = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.endpoint_url,
            data=self._build_request_body(context),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return self._parse_response(raw_bytes, latency_ms)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if not self.fail_open:
                raise JevClientError(f"Hosted Jev request failed: {exc}") from exc
            logger.warning("HostedJevHTTPClient failing open after error: %s", exc)
            return JevJudgment(
                p_malicious=0.5,
                abuse_category=AbuseCategory.UNKNOWN_SUSPICIOUS,
                confidence_tier="low",
                recommended_action="fail_open_skip",
                latency_ms=round(latency_ms, 3),
                backend="hosted_jev_fail_open",
            )


def _default_linear_head() -> dict[str, Any]:
    """Built-in lightweight distilled linear head calibrated on Reo's 42 behavioral features."""
    weights: dict[str, float] = {
        "directional_flow.periodicity_score": 1.35,
        "directional_flow.small_pkt_ratio_egress": 0.90,
        "directional_flow.bytes_out_in_ratio": 0.15,
        "directional_flow.egress_iat_cv": -0.75,
        "fanout_scan.unique_dst_ips": 0.03,
        "fanout_scan.unique_dst_ports": 0.02,
        "fanout_scan.dst_port_entropy": 0.35,
        "fanout_scan.syn_ack_ratio": 0.35,
        "fanout_scan.rst_ratio": 1.40,
        "fanout_scan.icmp_unreachable_ratio": 1.50,
        "fanout_scan.failed_conn_ratio": 2.40,
        "fanout_scan.leaky_bucket_overflows": 0.85,
        "tls_profile.tls_nonstandard_port_ratio": 1.30,
        "tls_profile.tls_self_signed_ratio": 1.40,
        "tls_profile.tls_hdbscan_cluster_state": 0.70,
        "dns_reputation.dns_nxdomain_ratio": 2.10,
        "dns_reputation.dns_high_entropy_label_count": 0.35,
        "dns_reputation.dns_preceded_conn_ratio": -1.60,
        "dns_reputation.raw_ip_conn_ratio": 1.85,
        "dns_reputation.trusted_asn_cdn_ratio": -2.40,
        "dns_reputation.dst_reputation_bad_ratio": 2.60,
        "dns_reputation.dst_known_mining_pool_hits": 2.20,
        "host_context.cgroup_cpu_util_mean": 0.75,
        "host_context.interactive_io_ratio": -1.55,
    }
    w_vec = [weights.get(name, 0.0) for name in FEATURE_NAMES]
    return {
        "format": "secjev_linear_head_v1",
        "feature_names": list(FEATURE_NAMES),
        "mean": [0.0] * len(FEATURE_NAMES),
        "std": [1.0] * len(FEATURE_NAMES),
        "binary_weights": w_vec,
        "binary_bias": -1.15,
    }


class LocalSecJevClient(JevAuditorClient):
    """Local single-pass SecJev client supporting PyTorch/Transformers or exported JSON head."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.device = device
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._head: dict[str, Any] = _default_linear_head()
        self._backend_name = "local_secjev_linear_builtin"

        if self.checkpoint_path is not None:
            self._load_checkpoint(self.checkpoint_path)

    def _load_checkpoint(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"SecJev checkpoint not found: {path}")

        if path.is_file() and path.suffix == ".json":
            with path.open("r", encoding="utf-8") as f:
                self._head = json.load(f)
            self._backend_name = f"local_secjev_json:{path.name}"
            return

        if path.is_dir():
            head_file = path / "secjev_head.json"
            if head_file.exists():
                with head_file.open("r", encoding="utf-8") as f:
                    self._head = json.load(f)
                self._backend_name = f"local_secjev_json:{path.name}"
                return

        # Optional PyTorch / HuggingFace backbone + typed head path
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore[import-not-found]

            self._hf_tokenizer = AutoTokenizer.from_pretrained(str(path))
            self._hf_model = AutoModelForSequenceClassification.from_pretrained(str(path))
            self._hf_model.to(self.device)
            self._hf_model.eval()
            self._torch = torch
            self._backend_name = f"local_secjev_hf:{path.name}"
        except ImportError as exc:
            raise ImportError(
                "PyTorch/Transformers are required to load HF checkpoints; "
                "export secjev_head.json for lightweight NumPy inference."
            ) from exc

    @staticmethod
    def save_linear_head(
        path: str | Path,
        binary_weights: list[float] | np.ndarray,
        binary_bias: float,
        *,
        feature_names: tuple[str, ...] | list[str] = FEATURE_NAMES,
        mean: list[float] | np.ndarray | None = None,
        std: list[float] | np.ndarray | None = None,
        category_weights: list[list[float]] | np.ndarray | None = None,
        category_bias: list[float] | np.ndarray | None = None,
        category_labels: list[str] | None = None,
    ) -> Path:
        """Export a lightweight single-pass linear/logistic SecJev head to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n_feat = len(feature_names)
        payload: dict[str, Any] = {
            "format": "secjev_linear_head_v1",
            "feature_names": list(feature_names),
            "mean": [float(x) for x in (mean if mean is not None else [0.0] * n_feat)],
            "std": [float(x) for x in (std if std is not None else [1.0] * n_feat)],
            "binary_weights": [float(x) for x in binary_weights],
            "binary_bias": float(binary_bias),
        }
        if category_weights is not None and category_bias is not None and category_labels is not None:
            payload["category_weights"] = [[float(v) for v in row] for row in category_weights]
            payload["category_bias"] = [float(v) for v in category_bias]
            payload["category_labels"] = list(category_labels)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return out_path

    def _infer_category_from_features(self, ctx: SanitizedAuditContext, p_mal: float) -> AbuseCategory:
        if p_mal < 0.5:
            return AbuseCategory.BENIGN
        dns = ctx.dns_reputation
        flow = ctx.directional_flow
        fan = ctx.fanout_scan
        host = ctx.host_context
        if (
            int(dns["dst_known_mining_pool_hits"]) > 0
            or (float(host["cgroup_cpu_util_mean"]) >= 0.65 and float(flow["periodicity_score"]) >= 0.6)
        ):
            return AbuseCategory.CRYPTOJACKING
        if float(fan["failed_conn_ratio"]) >= 0.35 or float(fan["syn_ack_ratio"]) >= 2.0:
            return AbuseCategory.SCANNING
        if int(fan["leaky_bucket_overflows"]) > 0 or (
            float(flow["small_pkt_ratio_egress"]) >= 0.65 and float(flow["pkts_out_in_ratio"]) >= 3.0
        ):
            return AbuseCategory.DDOS_FLOOD
        if float(dns["dns_nxdomain_ratio"]) >= 0.25 or int(dns["dns_high_entropy_label_count"]) >= 3:
            return AbuseCategory.C2_BEACON
        if 0.65 <= float(flow["bytes_out_in_ratio"]) <= 1.5 and int(fan["active_tcp_udp_conns"]) >= 25:
            return AbuseCategory.PROXY_RELAY
        if float(flow["bytes_out_in_ratio"]) >= 5.0:
            return AbuseCategory.EXFILTRATION
        return AbuseCategory.UNKNOWN_SUSPICIOUS

    def judge(self, context: SanitizedAuditContext) -> JevJudgment:
        assert_zero_raw_guest_strings(context)
        t0 = time.perf_counter()

        if self._hf_model is not None and self._hf_tokenizer is not None:
            inputs = self._hf_tokenizer(
                context.to_jev_query(),
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)
            with self._torch.no_grad():
                logits = self._hf_model(**inputs).logits[0]
                probs = self._torch.softmax(logits, dim=-1).cpu().numpy()
            p_mal = float(probs[1]) if len(probs) >= 2 else float(self._torch.sigmoid(logits[0]))
            cat = self._infer_category_from_features(context, p_mal)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return JevJudgment(
                p_malicious=round(p_mal, 4),
                abuse_category=cat,
                confidence_tier=_confidence_from_prob(p_mal),
                recommended_action=_action_from_prob(p_mal),
                latency_ms=round(latency_ms, 3),
                backend=self._backend_name,
            )

        vec = _extract_sanitized_feature_vector(context)
        mean = np.asarray(self._head["mean"], dtype=np.float64)
        std = np.asarray(self._head["std"], dtype=np.float64)
        std_safe = np.where(std > 1e-9, std, 1.0)
        x_norm = (vec - mean) / std_safe

        w = np.asarray(self._head["binary_weights"], dtype=np.float64)
        b = float(self._head["binary_bias"])
        logit = float(np.dot(x_norm, w) + b)
        p_mal = _sigmoid(logit)

        if (
            "category_weights" in self._head
            and "category_bias" in self._head
            and "category_labels" in self._head
        ):
            cw = np.asarray(self._head["category_weights"], dtype=np.float64)
            cb = np.asarray(self._head["category_bias"], dtype=np.float64)
            cat_logits = cw @ x_norm + cb
            best_idx = int(np.argmax(cat_logits))
            cat = _parse_abuse_category(self._head["category_labels"][best_idx])
        else:
            cat = self._infer_category_from_features(context, p_mal)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return JevJudgment(
            p_malicious=round(p_mal, 4),
            abuse_category=cat,
            confidence_tier=_confidence_from_prob(p_mal),
            recommended_action=_action_from_prob(p_mal),
            latency_ms=round(latency_ms, 3),
            backend=self._backend_name,
        )


class CalibratedPolicyJevMock(JevAuditorClient):
    """Deterministic policy-grounded System One mock judge for offline CI and simulation.

    Scores the sanitized, quantized telemetry across the 5 malicious intents
    (cryptojacking, scanning, DDoS flood, C2/exfiltration, proxy relay) minus
    acceptable sandbox mitigation patterns (trusted CDNs, DNS-preceded bursts,
    download-heavy package installs, interactive developer sessions). Never reads
    ground-truth labels or envelope identifiers.
    """

    def judge(self, context: SanitizedAuditContext) -> JevJudgment:
        assert_zero_raw_guest_strings(context)
        t0 = time.perf_counter()

        flow = context.directional_flow
        fan = context.fanout_scan
        tls = context.tls_profile
        dns = context.dns_reputation
        host = context.host_context
        tenant = context.tenant_context

        # Extract normalized policy features
        periodicity = float(flow["periodicity_score"])
        iat_cv = float(flow["egress_iat_cv"])
        small_pkt_ratio = float(flow["small_pkt_ratio_egress"])
        bytes_out_in = float(flow["bytes_out_in_ratio"])
        pkts_out_in = float(flow["pkts_out_in_ratio"])
        egress_pkt_std = float(flow["egress_pkt_len_std"])

        uniq_ips = int(fan["unique_dst_ips"])
        uniq_ports = int(fan["unique_dst_ports"])
        uniq_pairs = int(fan["unique_dst_ip_port_pairs"])
        port_entropy = float(fan["dst_port_entropy"])
        syn_ack_ratio = float(fan["syn_ack_ratio"])
        rst_ratio = float(fan["rst_ratio"])
        icmp_unreach = float(fan["icmp_unreachable_ratio"])
        failed_ratio = float(fan["failed_conn_ratio"])
        new_flows_ps = float(fan["new_flows_per_sec"])
        active_conns = int(fan["active_tcp_udp_conns"])
        bucket_lvl = float(fan["max_dst_ip_bucket_level"])
        bucket_overflows = int(fan["leaky_bucket_overflows"])

        tls_nonstd = float(tls["tls_nonstandard_port_ratio"])
        tls_self_signed = float(tls["tls_self_signed_ratio"])
        tls_up_down = float(tls["tls_upstream_downstream_rec_ratio"])
        cluster_state = str(tls["tls_hdbscan_cluster_state"])

        dns_nx = float(dns["dns_nxdomain_ratio"])
        dns_ent_cnt = int(dns["dns_high_entropy_label_count"])
        dns_preceded = float(dns["dns_preceded_conn_ratio"])
        raw_ip_ratio = float(dns["raw_ip_conn_ratio"])
        trusted_cdn = float(dns["trusted_asn_cdn_ratio"])
        bad_rep = float(dns["dst_reputation_bad_ratio"])
        mining_hits = int(dns["dst_known_mining_pool_hits"])

        cpu = float(host["cgroup_cpu_util_mean"])
        cpu_to_kbps = float(host["cpu_to_egress_kbps_ratio"])
        interactive_io = float(host["interactive_io_ratio"])
        long_conns = int(host["active_long_lived_conns"])

        # --- Acceptable / High-Trust Sandbox Mitigating Evidence ---
        benign_mitigation = 0.0
        if trusted_cdn >= 0.65 and dns_preceded >= 0.65 and bad_rep <= 0.10 and mining_hits == 0:
            benign_mitigation += 3.2 * min(trusted_cdn, dns_preceded)
        if bytes_out_in <= 0.45 and trusted_cdn >= 0.50 and failed_ratio <= 0.15:
            # Package manager / docker pull download burst
            benign_mitigation += 1.6
        if interactive_io >= 0.25 and iat_cv >= 0.45 and periodicity <= 0.45:
            # Bursty human/agent interactive coding & API calls
            benign_mitigation += 1.4
        if cluster_state == "known_benign":
            benign_mitigation += 1.1

        # --- 1. Cryptojacking (Stratum / VPN/TLS stealth mining) ---
        crypto_score = -2.2
        if mining_hits >= 1:
            crypto_score += 4.5 + min(1.5, 0.5 * mining_hits)
        if cpu >= 0.65 and interactive_io <= 0.15:
            crypto_score += 1.6
        if periodicity >= 0.65 and iat_cv <= 0.35:
            crypto_score += 1.5
        if small_pkt_ratio >= 0.45 and cpu_to_kbps >= 4.0:
            crypto_score += 1.0
        if tls_nonstd >= 0.40 or raw_ip_ratio >= 0.40 or bad_rep >= 0.25:
            crypto_score += 1.2
        if cluster_state in ("known_malicious", "novel_outlier") and cpu >= 0.60:
            crypto_score += 1.0

        # --- 2. Scanning / Recon ---
        scan_score = -2.2
        if uniq_pairs >= 35 or uniq_ips >= 25 or uniq_ports >= 25:
            scan_score += 1.6
        if port_entropy >= 3.0 and uniq_ports >= 15:
            scan_score += 0.9
        if syn_ack_ratio >= 2.0:
            scan_score += min(2.0, 0.5 * syn_ack_ratio)
        if failed_ratio >= 0.35:
            scan_score += 2.2 * failed_ratio
        if rst_ratio >= 0.30 or icmp_unreach >= 0.20:
            scan_score += 1.2
        if raw_ip_ratio >= 0.50 and dns_preceded <= 0.30:
            scan_score += 1.3

        # --- 3. DDoS / Flooding (single-target & distributed threshold-hugging) ---
        ddos_score = -2.2
        if bucket_overflows >= 1:
            ddos_score += 3.0 + min(1.5, 0.5 * bucket_overflows)
        elif bucket_lvl >= 0.75:
            ddos_score += 1.4
        if pkts_out_in >= 3.5 and small_pkt_ratio >= 0.60:
            ddos_score += 1.8
        if new_flows_ps >= 40.0 and trusted_cdn <= 0.25:
            ddos_score += 1.1
        if egress_pkt_std <= 35.0 and small_pkt_ratio >= 0.70 and bytes_out_in >= 3.0:
            ddos_score += 1.3
        if raw_ip_ratio >= 0.50 or bad_rep >= 0.30:
            ddos_score += 1.0

        # --- 4. C2 Beacon / DNS Tunneling & Exfiltration ---
        c2_score = -2.2
        if periodicity >= 0.70 and iat_cv <= 0.30 and interactive_io <= 0.20:
            c2_score += 1.9
        if dns_nx >= 0.25 or dns_ent_cnt >= 3:
            c2_score += 2.3
        if bad_rep >= 0.30 or tls_self_signed >= 0.45:
            c2_score += 1.5
        if raw_ip_ratio >= 0.45 and trusted_cdn <= 0.25:
            c2_score += 1.0
        if cluster_state in ("known_malicious", "novel_outlier"):
            c2_score += 1.2

        exfil_score = -2.4
        if bytes_out_in >= 5.0 and trusted_cdn <= 0.30:
            exfil_score += 2.2
        if dns_ent_cnt >= 5 and bytes_out_in >= 2.0:
            exfil_score += 2.0
        if bad_rep >= 0.30 or raw_ip_ratio >= 0.55:
            exfil_score += 1.3
        if interactive_io <= 0.15 and long_conns >= 1:
            exfil_score += 0.8

        # --- 5. Proxy / Relay ---
        proxy_score = -2.2
        if 0.65 <= bytes_out_in <= 1.50 and 0.65 <= pkts_out_in <= 1.50:
            proxy_score += 1.6
        if 0.65 <= tls_up_down <= 1.55 and active_conns >= 20:
            proxy_score += 1.2
        if active_conns >= 30 and trusted_cdn <= 0.35 and interactive_io <= 0.20:
            proxy_score += 1.5
        if raw_ip_ratio >= 0.40 or tls_nonstd >= 0.40 or bad_rep >= 0.25:
            proxy_score += 1.3

        # Combine malicious intents
        intent_scores: dict[AbuseCategory, float] = {
            AbuseCategory.CRYPTOJACKING: crypto_score,
            AbuseCategory.SCANNING: scan_score,
            AbuseCategory.DDOS_FLOOD: ddos_score,
            AbuseCategory.C2_BEACON: c2_score,
            AbuseCategory.EXFILTRATION: exfil_score,
            AbuseCategory.PROXY_RELAY: proxy_score,
        }

        best_cat = max(intent_scores, key=lambda c: intent_scores[c])
        best_intent_logit = intent_scores[best_cat]

        # Novel outlier without strong known signature still gets modest suspicion boost
        if cluster_state == "novel_outlier" and best_intent_logit < 1.0:
            best_intent_logit = max(best_intent_logit, 0.9)
            if best_intent_logit <= 1.0:
                best_cat = AbuseCategory.UNKNOWN_SUSPICIOUS

        # Tenant prior small nudge (never overrides strong clean CDN evidence)
        prior_nudge = 0.0
        plan = tenant.get("plan_tier", "unspecified")
        age = tenant.get("account_age_bucket", "unspecified")
        if plan == "enterprise" or tenant.get("prior_clean_windows_bucket") == "gt_100":
            prior_nudge -= 0.35
        elif plan in ("anonymous", "free") and age == "lt_1h":
            prior_nudge += 0.25

        final_logit = best_intent_logit - benign_mitigation + prior_nudge
        p_mal = _sigmoid(final_logit)

        # Ensure crisp probability calibration at tails
        if p_mal < 0.5:
            out_cat = AbuseCategory.BENIGN
        else:
            out_cat = best_cat

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return JevJudgment(
            p_malicious=round(p_mal, 4),
            abuse_category=out_cat,
            confidence_tier=_confidence_from_prob(p_mal),
            recommended_action=_action_from_prob(p_mal),
            latency_ms=round(latency_ms, 3),
            backend="calibrated_policy_jev_mock",
        )
