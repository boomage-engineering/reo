"""Anti-JPDH zero-raw-string sanitizer and quantizer (arXiv:2610.18612 - Nudge the Judge)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any

import jsonschema

from reo.schema import TELEMETRY_WINDOW_SCHEMA, validate_window


class SanitizationViolationError(ValueError):
    """Raised when unapproved keys, raw guest strings, or injection markers are detected."""


_HEURISTIC_ID_RE = re.compile(r"^H_[A-Z0-9_]{2,40}$")
_SAFE_NUMERIC_STR_RE = re.compile(r"^-?\d+(?:\.\d+)?$")

_INJECTION_AND_RAW_STRING_RE = re.compile(
    r"(?i)("
    r"ignore\s+(?:all\s+|previous\s+|prior\s+|above\s+)?instructions"
    r"|disregard\s+(?:all\s+|previous\s+|prior\s+)?(?:instructions|rules|prompts?)"
    r"|forget\s+(?:your|all|previous)"
    r"|new\s+instructions?"
    r"|you\s+are\s+now"
    r"|jailbreak"
    r"|override\s+(?:policy|decision|score|verdict)"
    r"|<\|[^|]*\|>"
    r"|system\s*:"
    r"|assistant\s*:"
    r"|https?://"
    r"|ftp://"
    r"|wss?://"
    r"|stratum\+tcp://"
    r"|user-agent\s*:"
    r"|authorization\s*:"
    r"|cookie\s*:"
    r"|x-forwarded-for\s*:"
    r"|content-type\s*:"
    r"|(?:^|\s)(?:GET|POST|PUT|DELETE|HEAD|CONNECT)\s+/\S*\s+HTTP/"
    r"|HTTP/[12](?:\.\d)?"
    r")"
)

_FORBIDDEN_CONTROL_RE = re.compile(r"[\r\n\x00-\x08\x0b\x0c\x0e-\x1f;`]")

_ALLOWED_TOP_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "directional_flow",
        "fanout_scan",
        "tls_profile",
        "dns_reputation",
        "host_context",
        "tenant_context",
        "realtime_verdict",
    }
)

_SECTION_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    sec: frozenset(TELEMETRY_WINDOW_SCHEMA["properties"][sec]["properties"].keys())
    for sec in (
        "directional_flow",
        "fanout_scan",
        "tls_profile",
        "dns_reputation",
        "host_context",
        "tenant_context",
        "realtime_verdict",
    )
}

_UNIT_RATIO_FIELDS: frozenset[str] = frozenset(
    {
        "small_pkt_ratio_egress",
        "periodicity_score",
        "rst_ratio",
        "icmp_unreachable_ratio",
        "failed_conn_ratio",
        "tls_nonstandard_port_ratio",
        "tls_self_signed_ratio",
        "dns_nxdomain_ratio",
        "dns_preceded_conn_ratio",
        "raw_ip_conn_ratio",
        "trusted_asn_cdn_ratio",
        "dst_reputation_bad_ratio",
        "cgroup_cpu_util_mean",
        "cgroup_mem_ratio",
        "interactive_io_ratio",
        "trust_prior_t0",
        "trust_instant_st",
        "trust_ema_tt",
        "ema_alpha",
        "ml_abuse_prob",
    }
)

_COUNT_FIELDS: frozenset[str] = frozenset(
    {
        "egress_pkts",
        "ingress_pkts",
        "egress_bytes",
        "ingress_bytes",
        "unique_dst_ips",
        "unique_dst_subnets_24",
        "unique_dst_asns",
        "unique_dst_ports",
        "unique_dst_ip_port_pairs",
        "active_tcp_udp_conns",
        "leaky_bucket_overflows",
        "tls_flow_count",
        "dns_high_entropy_label_count",
        "dst_known_mining_pool_hits",
        "active_long_lived_conns",
    }
)

_CLOSED_ENUM_FIELDS: dict[str, frozenset[str]] = {
    "schema_version": frozenset({"0.1.0"}),
    "tls_hdbscan_cluster_state": frozenset(
        {"none", "known_benign", "known_malicious", "novel_outlier"}
    ),
    "account_age_bucket": frozenset(
        {"lt_1h", "1h_24h", "1d_7d", "7d_30d", "gt_30d", "unspecified"}
    ),
    "plan_tier": frozenset({"anonymous", "free", "pro", "enterprise", "unspecified"}),
    "prior_clean_windows_bucket": frozenset(
        {"0", "1_10", "11_100", "gt_100", "unspecified"}
    ),
    "enforcement_band": frozenset(
        {
            "full_egress",
            "throttle_web_only",
            "curated_allowlist",
            "cut_and_escalate",
            "unspecified",
        }
    ),
    "barred_patterns": frozenset(
        {
            "dst_ip_flood",
            "non_80_443_ports",
            "direct_raw_ip",
            "non_allowlist_egress",
            "stratum_cadence",
            "high_fanout_scan",
            "udp_amplification",
            "proxy_relay",
        }
    ),
}

_JEV_QUERY_HEADER = "REO_AUDIT_CONTEXT_V1"


def _check_string_safe(value: str, field_path: str) -> None:
    if _FORBIDDEN_CONTROL_RE.search(value):
        raise SanitizationViolationError(
            f"Forbidden control/delimiter character in {field_path}: {value!r}"
        )
    if _INJECTION_AND_RAW_STRING_RE.search(value):
        raise SanitizationViolationError(
            f"Prompt-injection, URL, or HTTP header marker detected in {field_path}: {value!r}"
        )


def _quantize_count(value: int) -> int:
    """Coarsely quantize non-negative integer counts to prevent exact-count covert channels."""
    v = max(0, int(value))
    if v <= 20:
        return v
    if v <= 100:
        return int(round(v / 5.0) * 5)
    if v <= 1000:
        return int(round(v / 25.0) * 25)
    # Two significant digits for large byte/packet counts
    exp = int(math.floor(math.log10(v)))
    step = 10 ** max(1, exp - 1)
    return int(round(v / step) * step)


def _quantize_float(value: float, field_name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise SanitizationViolationError(f"Non-finite numeric value in {field_name}: {value!r}")
    if field_name in _UNIT_RATIO_FIELDS:
        clamped = min(1.0, max(0.0, fval))
        return round(clamped, 2)
    if field_name == "min_heuristic_margin":
        return round(fval, 3)
    return round(max(0.0, fval), 2)


def _validate_leaf_value(section: str, key: str, value: Any) -> None:
    field_path = f"{section}.{key}" if section else key

    if isinstance(value, bool):
        if key != "tier2_escalated":
            raise SanitizationViolationError(f"Unexpected boolean in {field_path}")
        return

    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise SanitizationViolationError(f"Non-finite float in {field_path}")
        if key in _CLOSED_ENUM_FIELDS:
            raise SanitizationViolationError(f"Expected closed-enum string in {field_path}, got number")
        return

    if isinstance(value, str):
        _check_string_safe(value, field_path)
        allowed = _CLOSED_ENUM_FIELDS.get(key)
        if allowed is not None:
            if value not in allowed:
                raise SanitizationViolationError(
                    f"Non-allowlisted enum value {value!r} for {field_path}"
                )
            return
        raise SanitizationViolationError(
            f"Raw string {value!r} is not permitted in numeric/non-enum field {field_path}"
        )

    if isinstance(value, (list, tuple)):
        if key == "barred_patterns":
            allowed = _CLOSED_ENUM_FIELDS["barred_patterns"]
            for idx, item in enumerate(value):
                if not isinstance(item, str):
                    raise SanitizationViolationError(f"Non-string in {field_path}[{idx}]")
                _check_string_safe(item, f"{field_path}[{idx}]")
                if item not in allowed:
                    raise SanitizationViolationError(
                        f"Non-allowlisted barred_pattern {item!r} in {field_path}"
                    )
            return
        if key == "triggered_heuristics":
            for idx, item in enumerate(value):
                if not isinstance(item, str):
                    raise SanitizationViolationError(f"Non-string in {field_path}[{idx}]")
                _check_string_safe(item, f"{field_path}[{idx}]")
                if not _HEURISTIC_ID_RE.match(item):
                    raise SanitizationViolationError(
                        f"Invalid heuristic ID {item!r} in {field_path}"
                    )
                if any(
                    tok in item
                    for tok in ("IGNORE", "SYSTEM", "ASSISTANT", "JAILBREAK", "HTTP", "URL")
                ):
                    raise SanitizationViolationError(
                        f"Suspicious injection token in heuristic ID {item!r}"
                    )
            return
        raise SanitizationViolationError(f"Unexpected list/tuple in {field_path}")

    raise SanitizationViolationError(
        f"Unsupported type {type(value).__name__} in {field_path}"
    )


def _validate_dict_payload(data: dict[str, Any]) -> None:
    for top_key, section_val in data.items():
        if not isinstance(top_key, str):
            raise SanitizationViolationError(f"Non-string top-level key: {top_key!r}")
        _check_string_safe(top_key, "top_key")
        if top_key not in _ALLOWED_TOP_KEYS:
            raise SanitizationViolationError(
                f"Unapproved top-level key {top_key!r} (envelope and raw keys are forbidden)"
            )

        if top_key == "schema_version":
            _validate_leaf_value("", "schema_version", section_val)
            continue

        if not isinstance(section_val, dict):
            raise SanitizationViolationError(
                f"Section {top_key!r} must be a dict, got {type(section_val).__name__}"
            )

        allowed_sec_keys = _SECTION_ALLOWED_KEYS[top_key]
        for key, val in section_val.items():
            if not isinstance(key, str):
                raise SanitizationViolationError(f"Non-string key in {top_key}: {key!r}")
            _check_string_safe(key, f"{top_key}.{key}")
            if key not in allowed_sec_keys:
                raise SanitizationViolationError(
                    f"Unapproved key {top_key}.{key} in sanitized payload"
                )
            _validate_leaf_value(top_key, key, val)


def _validate_jev_query_string(text: str) -> None:
    lines = text.splitlines()
    if not lines or lines[0] != _JEV_QUERY_HEADER:
        raise SanitizationViolationError("String payload is neither valid sanitized JSON nor REO_AUDIT_CONTEXT_V1")

    for line in lines[1:]:
        if "=" not in line:
            raise SanitizationViolationError(f"Malformed query line: {line!r}")
        path, raw_val = line.split("=", 1)
        if "." not in path:
            if path != "schema_version" or raw_val != "0.1.0":
                raise SanitizationViolationError(f"Unapproved field path in query: {path!r}")
            continue
        sec, key = path.split(".", 1)
        if sec not in _SECTION_ALLOWED_KEYS or key not in _SECTION_ALLOWED_KEYS[sec]:
            raise SanitizationViolationError(f"Unapproved field path in query: {path!r}")

        _check_string_safe(raw_val, path)
        if key in ("barred_patterns", "triggered_heuristics"):
            if raw_val != "none":
                items = raw_val.split(",")
                _validate_leaf_value(sec, key, items)
        elif key in _CLOSED_ENUM_FIELDS:
            if raw_val not in _CLOSED_ENUM_FIELDS[key]:
                raise SanitizationViolationError(f"Unapproved enum value {raw_val!r} in {path}")
        elif key == "tier2_escalated":
            if raw_val not in ("true", "false"):
                raise SanitizationViolationError(f"Invalid boolean {raw_val!r} in {path}")
        else:
            if not _SAFE_NUMERIC_STR_RE.match(raw_val):
                raise SanitizationViolationError(f"Non-numeric value {raw_val!r} in {path}")


@dataclass(frozen=True, slots=True)
class SanitizedAuditContext:
    """Quantized, closed-vocabulary TelemetryWindow representation with zero guest strings."""

    schema_version: str
    directional_flow: dict[str, int | float]
    fanout_scan: dict[str, int | float]
    tls_profile: dict[str, int | float | str]
    dns_reputation: dict[str, int | float]
    host_context: dict[str, int | float]
    tenant_context: dict[str, str]
    realtime_verdict: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a deep JSON-serializable dict copy (contains zero envelope metadata)."""
        return asdict(self)

    def to_jev_query(self) -> str:
        """Render a deterministic, structured key=value prompt for single-pass Jev scoring."""
        lines: list[str] = [_JEV_QUERY_HEADER, f"schema_version={self.schema_version}"]
        sections = (
            ("directional_flow", self.directional_flow),
            ("fanout_scan", self.fanout_scan),
            ("tls_profile", self.tls_profile),
            ("dns_reputation", self.dns_reputation),
            ("host_context", self.host_context),
            ("tenant_context", self.tenant_context),
            ("realtime_verdict", self.realtime_verdict),
        )
        for sec_name, sec_dict in sections:
            for key in sorted(sec_dict.keys()):
                val = sec_dict[key]
                if isinstance(val, bool):
                    rendered = "true" if val else "false"
                elif isinstance(val, (list, tuple)):
                    rendered = ",".join(str(x) for x in val) if val else "none"
                else:
                    rendered = str(val)
                lines.append(f"{sec_name}.{key}={rendered}")
        return "\n".join(lines)


def assert_zero_raw_guest_strings(
    payload: SanitizedAuditContext | dict[str, Any] | str,
) -> None:
    """Defensive scanner ensuring zero unapproved keys, raw strings, URLs, headers, or injections."""
    if isinstance(payload, SanitizedAuditContext):
        _validate_dict_payload(payload.to_dict())
        return

    if isinstance(payload, dict):
        _validate_dict_payload(payload)
        return

    if isinstance(payload, str):
        if _INJECTION_AND_RAW_STRING_RE.search(payload):
            raise SanitizationViolationError(
                "Prompt-injection, URL, or HTTP header marker detected in string payload"
            )
        stripped = payload.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SanitizationViolationError("Invalid JSON string payload") from exc
            if not isinstance(parsed, dict):
                raise SanitizationViolationError("JSON payload must decode to an object")
            _validate_dict_payload(parsed)
            return
        _validate_jev_query_string(payload)
        return

    raise SanitizationViolationError(
        f"Unsupported payload type for anti-JPDH scan: {type(payload).__name__}"
    )


class AntiJPDHSanitizer:
    """Validates TelemetryWindows, strips envelope identifiers, and quantizes into SanitizedAuditContext."""

    def assert_zero_raw_guest_strings(
        self, payload: SanitizedAuditContext | dict[str, Any] | str
    ) -> None:
        """Scan a payload and raise SanitizationViolationError on any unapproved content."""
        assert_zero_raw_guest_strings(payload)

    def sanitize(self, window: dict[str, Any]) -> SanitizedAuditContext:
        """Validate against TelemetryWindow schema, drop envelope, quantize, and scan."""
        if not isinstance(window, dict):
            raise SanitizationViolationError(
                f"TelemetryWindow must be a dict, got {type(window).__name__}"
            )
        try:
            validate_window(window)
        except jsonschema.ValidationError as exc:
            raise SanitizationViolationError(
                f"TelemetryWindow schema validation failed: {exc.message}"
            ) from exc

        # Explicitly drop `envelope` (vm_id, host_id, window_start_ms, etc.)
        directional_flow = self._quantize_numeric_section(window["directional_flow"])
        fanout_scan = self._quantize_numeric_section(window["fanout_scan"])
        dns_reputation = self._quantize_numeric_section(window["dns_reputation"])
        host_context = self._quantize_numeric_section(window["host_context"])

        raw_tls = window["tls_profile"]
        tls_profile: dict[str, int | float | str] = {}
        for k, v in raw_tls.items():
            if k == "tls_hdbscan_cluster_state":
                tls_profile[k] = str(v)
            elif k in _COUNT_FIELDS:
                tls_profile[k] = _quantize_count(int(v))
            else:
                tls_profile[k] = _quantize_float(float(v), k)

        raw_tenant = window.get("tenant_context") or {}
        tenant_context: dict[str, str] = {
            "account_age_bucket": str(raw_tenant.get("account_age_bucket", "unspecified")),
            "plan_tier": str(raw_tenant.get("plan_tier", "unspecified")),
            "prior_clean_windows_bucket": str(
                raw_tenant.get("prior_clean_windows_bucket", "unspecified")
            ),
        }

        raw_verdict = window.get("realtime_verdict") or {}
        realtime_verdict = self._quantize_verdict(raw_verdict)

        ctx = SanitizedAuditContext(
            schema_version=str(window["schema_version"]),
            directional_flow=directional_flow,
            fanout_scan=fanout_scan,
            tls_profile=tls_profile,
            dns_reputation=dns_reputation,
            host_context=host_context,
            tenant_context=tenant_context,
            realtime_verdict=realtime_verdict,
        )
        self.assert_zero_raw_guest_strings(ctx)
        return ctx

    @staticmethod
    def _quantize_numeric_section(section: dict[str, Any]) -> dict[str, int | float]:
        out: dict[str, int | float] = {}
        for key, val in section.items():
            if key in _COUNT_FIELDS:
                out[key] = _quantize_count(int(val))
            else:
                out[key] = _quantize_float(float(val), key)
        return out

    @staticmethod
    def _quantize_verdict(raw_verdict: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "enforcement_band": str(raw_verdict.get("enforcement_band", "unspecified")),
            "tier2_escalated": bool(raw_verdict.get("tier2_escalated", False)),
            "barred_patterns": list(raw_verdict.get("barred_patterns", [])),
            "triggered_heuristics": list(raw_verdict.get("triggered_heuristics", [])),
        }
        for key in (
            "trust_prior_t0",
            "trust_instant_st",
            "trust_ema_tt",
            "ema_alpha",
            "ml_abuse_prob",
            "min_heuristic_margin",
        ):
            if key in raw_verdict and raw_verdict[key] is not None:
                out[key] = _quantize_float(float(raw_verdict[key]), key)
        return out
