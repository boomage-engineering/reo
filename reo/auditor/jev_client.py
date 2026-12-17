"""Jev / distilled SecJev single-pass auditor clients (arXiv:2610.01079, 2610.03073)."""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import math
import time
import urllib.error
import urllib.parse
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


_ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {
        "confirm_benign",
        "allow",
        "monitor",
        "throttle",
        "restrict_allowlist",
        "cut_and_escalate",
        "quarantine",
        "fail_open_skip",
    }
)
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {"metadata.google.internal", "metadata.goog", "metadata"}
)
_MAX_JEV_HTTP_BYTES = 65536


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirects disabled for HostedJevHTTPClient ({newurl})",
            headers,
            fp,
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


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


def parse_abuse_category(raw: Any) -> AbuseCategory:
    """Safely parse a string or AbuseCategory into AbuseCategory without raising."""
    if isinstance(raw, AbuseCategory):
        return raw
    text = str(raw).strip().lower()
    for cat in AbuseCategory:
        if cat.value == text:
            return cat
    return AbuseCategory.UNKNOWN_SUSPICIOUS


def _extract_feature_vector_by_keys(
    ctx: SanitizedAuditContext,
    feature_keys: list[str] | tuple[str, ...],
) -> np.ndarray:
    """Extract ordered numeric features matching `feature_keys` from SanitizedAuditContext."""
    sections: dict[str, Any] = {
        "directional_flow": ctx.directional_flow,
        "fanout_scan": ctx.fanout_scan,
        "tls_profile": ctx.tls_profile,
        "dns_reputation": ctx.dns_reputation,
        "host_context": ctx.host_context,
    }
    vec = np.empty(len(feature_keys), dtype=np.float64)
    for idx, full_name in enumerate(feature_keys):
        if "." not in full_name:
            raise ValueError(f"Expected '<section>.<field>' feature key, got {full_name!r}")
        sec, key = full_name.split(".", 1)
        if sec not in sections or key not in sections[sec]:
            raise ValueError(f"Unknown feature key {full_name!r} in SecJev linear head")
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
        parsed = urllib.parse.urlparse(endpoint_url)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").strip().lower()
        if scheme not in ("http", "https") or not parsed.netloc or not hostname:
            raise ValueError(
                f"endpoint_url must be a valid https:// (or loopback http://) URL, got {endpoint_url!r}"
            )
        if scheme == "http" and hostname not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"Insecure http:// endpoint_url is restricted to loopback hosts, got {endpoint_url!r}"
            )
        if hostname in _BLOCKED_METADATA_HOSTS:
            raise ValueError(f"Blocked metadata endpoint_url hostname: {hostname!r}")
        try:
            ip_obj = ipaddress.ip_address(hostname.split("%", 1)[0])
        except ValueError:
            ip_obj = None
        if ip_obj is not None and (ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast):
            raise ValueError(
                f"Blocked link-local/unspecified/multicast endpoint_url IP: {hostname!r}"
            )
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

        p_raw = float(payload["p_malicious"])
        if not math.isfinite(p_raw):
            raise ValueError(f"Non-finite p_malicious from Jev endpoint: {p_raw!r}")
        p_mal = min(1.0, max(0.0, p_raw))
        cat = parse_abuse_category(payload.get("abuse_category", "unknown_suspicious"))
        conf = str(payload.get("confidence_tier") or _confidence_from_prob(p_mal))
        if conf not in ("low", "medium", "high"):
            conf = _confidence_from_prob(p_mal)
        action = str(payload.get("recommended_action") or _action_from_prob(p_mal))
        if action not in _ALLOWED_ACTIONS:
            action = _action_from_prob(p_mal)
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
            # Use no-redirect opener in production while respecting mock patches on urllib.request.urlopen
            if getattr(urllib.request.urlopen, "__module__", "") == "urllib.request":
                cm = _NO_REDIRECT_OPENER.open(req, timeout=self.timeout_s)
            else:
                cm = urllib.request.urlopen(req, timeout=self.timeout_s)
            with cm as resp:
                raw_bytes = resp.read(_MAX_JEV_HTTP_BYTES + 1)
            if len(raw_bytes) > _MAX_JEV_HTTP_BYTES:
                raise ValueError(f"Hosted Jev response exceeded {_MAX_JEV_HTTP_BYTES} bytes")
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return self._parse_response(raw_bytes, latency_ms)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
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


def _normalize_head_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize both `secjev_head.json` and notebook `secjev_linear_head.json` formats."""
    if "feature_keys" in raw and "coef" in raw and "intercept" in raw:
        keys = [str(k) for k in raw["feature_keys"]]
        coef = [float(x) for x in raw["coef"]]
        if len(keys) != len(coef):
            raise ValueError("secjev_linear_head.json length mismatch between feature_keys and coef")
        out: dict[str, Any] = {
            "format": "secjev_linear_head_notebook_v1",
            "feature_names": keys,
            "mean": [float(x) for x in raw.get("mean", [0.0] * len(keys))],
            "std": [float(x) for x in raw.get("std", [1.0] * len(keys))],
            "binary_weights": coef,
            "binary_bias": float(raw["intercept"]),
        }
        if "abuse_categories" in raw:
            out["abuse_categories"] = [str(c) for c in raw["abuse_categories"]]
        return out

    if "feature_names" in raw and "binary_weights" in raw and "binary_bias" in raw:
        keys = [str(k) for k in raw["feature_names"]]
        weights = [float(x) for x in raw["binary_weights"]]
        if len(keys) != len(weights):
            raise ValueError("secjev_head.json length mismatch between feature_names and binary_weights")
        out = dict(raw)
        out["feature_names"] = keys
        out["mean"] = [float(x) for x in raw.get("mean", [0.0] * len(keys))]
        out["std"] = [float(x) for x in raw.get("std", [1.0] * len(keys))]
        out["binary_weights"] = weights
        out["binary_bias"] = float(raw["binary_bias"])
        return out

    raise ValueError("Unrecognized SecJev JSON linear head schema")


class LocalSecJevClient(JevAuditorClient):
    """Local single-pass SecJev client supporting PEFT LoRA + heads or exported JSON heads."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        device: str = "cpu",
        prefer_linear_head: bool = False,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.device = device
        self.prefer_linear_head = bool(prefer_linear_head)
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._peft_backbone: Any = None
        self._peft_heads: Any = None
        self._peft_categories: list[str] = []
        self._peft_confidence_tiers: list[str] = ["low", "medium", "high"]
        self._torch: Any = None
        self._head: dict[str, Any] = _default_linear_head()
        self._backend_name = "local_secjev_linear_builtin"

        if self.checkpoint_path is not None:
            self._load_checkpoint(self.checkpoint_path)

    def _try_load_json_head_in_dir(self, path: Path) -> bool:
        for fname in ("secjev_linear_head.json", "secjev_head.json"):
            candidate = path / fname
            if candidate.exists():
                with candidate.open("r", encoding="utf-8") as f:
                    self._head = _normalize_head_dict(json.load(f))
                self._backend_name = f"local_secjev_json:{fname}"
                return True
        return False

    def _load_checkpoint(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"SecJev checkpoint not found: {path}")

        if path.is_file() and path.suffix == ".json":
            with path.open("r", encoding="utf-8") as f:
                self._head = _normalize_head_dict(json.load(f))
            self._backend_name = f"local_secjev_json:{path.name}"
            return

        if path.is_dir() and self.prefer_linear_head:
            if self._try_load_json_head_in_dir(path):
                return

        # Try PyTorch / PEFT LoRA + secjev_heads.pt (notebook export) or AutoModelForSequenceClassification
        if path.is_dir():
            heads_pt = path / "secjev_heads.pt"
            adapter_cfg = path / "adapter_config.json"
            if heads_pt.exists() and adapter_cfg.exists():
                try:
                    import torch  # type: ignore[import-not-found]
                    import torch.nn as nn  # type: ignore[import-not-found]
                    from peft import PeftConfig, PeftModel  # type: ignore[import-not-found]
                    from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

                    ckpt = torch.load(heads_pt, map_location=self.device, weights_only=True)
                    peft_cfg = PeftConfig.from_pretrained(str(path), local_files_only=True)
                    base_id = peft_cfg.base_model_name_or_path
                    self._hf_tokenizer = AutoTokenizer.from_pretrained(
                        str(path), local_files_only=True, trust_remote_code=False
                    )
                    base_model = AutoModel.from_pretrained(
                        base_id, local_files_only=True, trust_remote_code=False
                    )
                    self._peft_backbone = PeftModel.from_pretrained(
                        base_model, str(path), local_files_only=True
                    )
                    self._peft_backbone.to(self.device).eval()

                    hidden_size = int(ckpt["hidden_size"])
                    cats = list(ckpt["abuse_categories"])
                    confs = list(ckpt["confidence_tiers"])

                    class _Heads(nn.Module):
                        def __init__(self) -> None:
                            super().__init__()
                            self.norm = nn.LayerNorm(hidden_size)
                            self.drop = nn.Dropout(0.0)
                            self.malicious_head = nn.Linear(hidden_size, 2)
                            self.abuse_category_head = nn.Linear(hidden_size, len(cats))
                            self.confidence_tier_head = nn.Linear(hidden_size, len(confs))

                        def forward(self, h: Any) -> tuple[Any, Any, Any]:
                            x = self.drop(self.norm(h))
                            return (
                                self.malicious_head(x),
                                self.abuse_category_head(x),
                                self.confidence_tier_head(x),
                            )

                    heads = _Heads()
                    heads.load_state_dict(ckpt["heads_state_dict"])
                    heads.to(self.device).eval()
                    self._peft_heads = heads
                    self._peft_categories = cats
                    self._peft_confidence_tiers = confs
                    self._torch = torch
                    self._backend_name = f"local_secjev_peft:{path.name}"
                    return
                except ImportError:
                    if self._try_load_json_head_in_dir(path):
                        return
                    raise

            # Fall back to JSON head in directory if no standard HF sequence classification checkpoint
            has_hf_weights = (path / "model.safetensors").exists() or (
                path / "pytorch_model.bin"
            ).exists()
            if not has_hf_weights and self._try_load_json_head_in_dir(path):
                return

        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore[import-not-found]

            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                str(path), local_files_only=True, trust_remote_code=False
            )
            self._hf_model = AutoModelForSequenceClassification.from_pretrained(
                str(path),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
            self._hf_model.to(self.device)
            self._hf_model.eval()
            self._torch = torch
            self._backend_name = f"local_secjev_hf:{path.name}"
        except ImportError as exc:
            if path.is_dir() and self._try_load_json_head_in_dir(path):
                return
            raise ImportError(
                "PyTorch/Transformers are required to load HF checkpoints; "
                "export secjev_linear_head.json or secjev_head.json for lightweight NumPy inference."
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

        if self._peft_backbone is not None and self._peft_heads is not None:
            inputs = self._hf_tokenizer(
                context.to_jev_query(),
                return_tensors="pt",
                truncation=True,
                max_length=192,
            ).to(self.device)
            with self._torch.no_grad():
                out = self._peft_backbone(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    return_dict=True,
                )
                last_idx = inputs["attention_mask"].sum(dim=1).clamp(min=1) - 1
                pooled = out.last_hidden_state[0, last_idx[0]]
                mal_logits, cat_logits, conf_logits = self._peft_heads(pooled.unsqueeze(0))
                p_mal = float(self._torch.softmax(mal_logits[0].float(), dim=-1)[1])
                cat_idx = int(self._torch.argmax(cat_logits[0]).item())
                conf_idx = int(self._torch.argmax(conf_logits[0]).item())
            cat = parse_abuse_category(self._peft_categories[cat_idx])
            conf = self._peft_confidence_tiers[conf_idx]
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return JevJudgment(
                p_malicious=round(p_mal, 4),
                abuse_category=cat,
                confidence_tier=conf,
                recommended_action=_action_from_prob(p_mal),
                latency_ms=round(latency_ms, 3),
                backend=self._backend_name,
            )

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

        feature_names = self._head["feature_names"]
        vec = _extract_feature_vector_by_keys(context, feature_names)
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
            cat = parse_abuse_category(self._head["category_labels"][best_idx])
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
            benign_mitigation += 1.6
        if interactive_io >= 0.25 and iat_cv >= 0.45 and periodicity <= 0.45:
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

        # --- 3. DDoS / Flooding ---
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

        if cluster_state == "novel_outlier" and best_intent_logit < 1.0:
            best_intent_logit = max(best_intent_logit, 0.9)
            if best_intent_logit <= 1.0:
                best_cat = AbuseCategory.UNKNOWN_SUSPICIOUS

        prior_nudge = 0.0
        plan = tenant.get("plan_tier", "unspecified")
        age = tenant.get("account_age_bucket", "unspecified")
        if plan == "enterprise" or tenant.get("prior_clean_windows_bucket") == "gt_100":
            prior_nudge -= 0.35
        elif plan in ("anonymous", "free") and age == "lt_1h":
            prior_nudge += 0.25

        final_logit = best_intent_logit - benign_mitigation + prior_nudge
        p_mal = _sigmoid(final_logit)

        out_cat = AbuseCategory.BENIGN if p_mal < 0.5 else out_cat_select(best_cat)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return JevJudgment(
            p_malicious=round(p_mal, 4),
            abuse_category=out_cat,
            confidence_tier=_confidence_from_prob(p_mal),
            recommended_action=_action_from_prob(p_mal),
            latency_ms=round(latency_ms, 3),
            backend="calibrated_policy_jev_mock",
        )


def out_cat_select(best_cat: AbuseCategory) -> AbuseCategory:
    return best_cat
