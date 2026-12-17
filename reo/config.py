"""Centralized runtime configuration loader, schema validator, and component builders for Reo.

Loads and strictly validates ``configs/heuristics_default.json``,
``configs/trust_bands.json``, and ``configs/curated_allowlist.json``, and
hydrates ``HeuristicBank``, ``TrustTracker``, and ``StratifiedAuditSampler``
directly from those configuration files so runtime defaults cannot drift
from ``configs/*.json``.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reo.auditor.sampler import AuditStratum, StratifiedAuditSampler
from reo.engine.heuristics import HeuristicBank, HeuristicRule, build_default_rules
from reo.engine.scorer import Tier1Scorer
from reo.engine.trust import TrustTracker, TrustUpdate, _derive_barred_patterns
from reo.schema import REPO_ROOT, EnforcementBand, band_from_trust

DEFAULT_CONFIGS_DIR: Path = REPO_ROOT / "configs"

_HEURISTICS_FILENAME = "heuristics_default.json"
_TRUST_BANDS_FILENAME = "trust_bands.json"
_CURATED_ALLOWLIST_FILENAME = "curated_allowlist.json"

_VALID_PROTOCOLS: frozenset[str] = frozenset({"tcp", "udp"})
_MAX_PORT = 65535
_MAX_ASN = 4294967295


def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _as_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    return val


def _validate_unit_interval(val: Any, name: str, *, allow_zero: bool = True) -> float:
    f = _as_finite_float(val, name)
    if allow_zero:
        if not (0.0 <= f <= 1.0):
            raise ValueError(f"{name} must be in [0.0, 1.0], got {f!r}")
    else:
        if not (0.0 < f <= 1.0):
            raise ValueError(f"{name} must be in (0.0, 1.0], got {f!r}")
    return f


def _validate_port(val: Any, name: str) -> int:
    port = _as_int(val, name)
    if not (1 <= port <= _MAX_PORT):
        raise ValueError(f"{name} must be in [1, {_MAX_PORT}], got {port!r}")
    return port


def _validate_heuristics_config(cfg: dict[str, Any]) -> None:
    if not isinstance(cfg, dict):
        raise ValueError("heuristics config must be a JSON object")

    if "gray_zone_margin_upper" in cfg:
        _validate_unit_interval(
            cfg["gray_zone_margin_upper"],
            "heuristics.gray_zone_margin_upper",
            allow_zero=False,
        )

    if "severe_overflow_count" in cfg:
        cnt = _as_int(cfg["severe_overflow_count"], "heuristics.severe_overflow_count")
        if cnt < 1:
            raise ValueError(
                f"heuristics.severe_overflow_count must be >= 1, got {cnt!r}"
            )

    rules = cfg.get("rules")
    if not isinstance(rules, dict) or not rules:
        raise ValueError("heuristics.rules must be a non-empty object")

    canonical_ids = {r.rule_id for r in build_default_rules()}
    if set(rules.keys()) != canonical_ids:
        missing = sorted(canonical_ids - set(rules.keys()))
        extra = sorted(set(rules.keys()) - canonical_ids)
        raise ValueError(
            f"heuristics.rules keys mismatch canonical rule set "
            f"(missing={missing}, extra={extra})"
        )

    for rule_id, rule_cfg in rules.items():
        if not isinstance(rule_cfg, dict):
            raise ValueError(f"heuristics.rules[{rule_id!r}] must be an object")

        threshold = _as_finite_float(
            rule_cfg.get("threshold"), f"heuristics.rules[{rule_id!r}].threshold"
        )
        if threshold <= 0.0:
            raise ValueError(
                f"heuristics.rules[{rule_id!r}].threshold must be > 0, got {threshold!r}"
            )

        _validate_unit_interval(
            rule_cfg.get("severity"),
            f"heuristics.rules[{rule_id!r}].severity",
            allow_zero=True,
        )

        if "scale_floor" in rule_cfg:
            scale_floor = _as_finite_float(
                rule_cfg["scale_floor"],
                f"heuristics.rules[{rule_id!r}].scale_floor",
            )
            if scale_floor <= 0.0:
                raise ValueError(
                    f"heuristics.rules[{rule_id!r}].scale_floor must be > 0, got {scale_floor!r}"
                )

        if "severe_margin_cutoff" in rule_cfg:
            cutoff = _as_finite_float(
                rule_cfg["severe_margin_cutoff"],
                f"heuristics.rules[{rule_id!r}].severe_margin_cutoff",
            )
            if cutoff > 0.0:
                raise ValueError(
                    f"heuristics.rules[{rule_id!r}].severe_margin_cutoff must be <= 0, got {cutoff!r}"
                )

        barred_pattern = rule_cfg.get("barred_pattern")
        if not isinstance(barred_pattern, str) or not barred_pattern.strip():
            raise ValueError(
                f"heuristics.rules[{rule_id!r}].barred_pattern must be a non-empty string"
            )


def _extract_band_bounds(band: dict[str, Any], idx: int) -> tuple[float, bool, float, bool]:
    has_min_inc = "min_inclusive" in band
    has_min_exc = "min_exclusive" in band
    if has_min_inc == has_min_exc:
        raise ValueError(
            f"trust_bands.enforcement_bands[{idx}] must define exactly one of "
            "'min_inclusive' or 'min_exclusive'"
        )
    lo_inc = has_min_inc
    lo = _validate_unit_interval(
        band["min_inclusive"] if lo_inc else band["min_exclusive"],
        f"trust_bands.enforcement_bands[{idx}].min",
    )

    has_max_inc = "max_inclusive" in band
    has_max_exc = "max_exclusive" in band
    if has_max_inc == has_max_exc:
        raise ValueError(
            f"trust_bands.enforcement_bands[{idx}] must define exactly one of "
            "'max_inclusive' or 'max_exclusive'"
        )
    hi_inc = has_max_inc
    hi = _validate_unit_interval(
        band["max_inclusive"] if hi_inc else band["max_exclusive"],
        f"trust_bands.enforcement_bands[{idx}].max",
    )

    if lo > hi or (lo == hi and not (lo_inc and hi_inc)):
        raise ValueError(
            f"trust_bands.enforcement_bands[{idx}] has empty/inverted interval [{lo}, {hi}]"
        )
    return lo, lo_inc, hi, hi_inc


def _validate_trust_bands_config(cfg: dict[str, Any]) -> None:
    if not isinstance(cfg, dict):
        raise ValueError("trust_bands config must be a JSON object")

    ema = cfg.get("ema")
    if not isinstance(ema, dict):
        raise ValueError("trust_bands.ema must be an object")

    _validate_unit_interval(ema.get("alpha"), "trust_bands.ema.alpha")
    _validate_unit_interval(ema.get("alpha_down"), "trust_bands.ema.alpha_down")
    _validate_unit_interval(ema.get("alpha_up"), "trust_bands.ema.alpha_up")

    safety_fuse = ema.get("safety_fuse")
    if not isinstance(safety_fuse, dict):
        raise ValueError("trust_bands.ema.safety_fuse must be an object")

    overflow_cnt = _as_int(
        safety_fuse.get("severe_overflow_count"),
        "trust_bands.ema.safety_fuse.severe_overflow_count",
    )
    if overflow_cnt < 1:
        raise ValueError(
            f"trust_bands.ema.safety_fuse.severe_overflow_count must be >= 1, got {overflow_cnt!r}"
        )

    _validate_unit_interval(
        safety_fuse.get("clamp_trust_max"),
        "trust_bands.ema.safety_fuse.clamp_trust_max",
    )

    if "severe_margin_cutoff" in safety_fuse:
        cutoff = _as_finite_float(
            safety_fuse["severe_margin_cutoff"],
            "trust_bands.ema.safety_fuse.severe_margin_cutoff",
        )
        if cutoff > 0.0:
            raise ValueError(
                f"trust_bands.ema.safety_fuse.severe_margin_cutoff must be <= 0, got {cutoff!r}"
            )

    if "account_priors" in cfg:
        priors = cfg["account_priors"]
        if not isinstance(priors, dict):
            raise ValueError("trust_bands.account_priors must be an object")
        if "default_fallback" in priors:
            _validate_unit_interval(
                priors["default_fallback"],
                "trust_bands.account_priors.default_fallback",
            )
        tiers = priors.get("tiers", [])
        if not isinstance(tiers, list):
            raise ValueError("trust_bands.account_priors.tiers must be a list")
        for idx, tier in enumerate(tiers):
            if not isinstance(tier, dict):
                raise ValueError(f"trust_bands.account_priors.tiers[{idx}] must be an object")
            _validate_unit_interval(
                tier.get("t0"),
                f"trust_bands.account_priors.tiers[{idx}].t0",
            )

    bands = cfg.get("enforcement_bands")
    expected_band_names = {b.value for b in EnforcementBand}
    if not isinstance(bands, list) or len(bands) != len(expected_band_names):
        raise ValueError(
            f"trust_bands.enforcement_bands must be a list of {len(expected_band_names)} bands"
        )

    parsed_bands: list[tuple[float, bool, float, bool, str]] = []
    seen_names: set[str] = set()
    for idx, band in enumerate(bands):
        if not isinstance(band, dict):
            raise ValueError(f"trust_bands.enforcement_bands[{idx}] must be an object")
        name = band.get("name")
        if not isinstance(name, str) or name not in expected_band_names:
            raise ValueError(
                f"trust_bands.enforcement_bands[{idx}].name invalid: {name!r}"
            )
        if name in seen_names:
            raise ValueError(f"Duplicate enforcement band name: {name!r}")
        seen_names.add(name)

        if "max_tcp_udp_conns" in band:
            max_conns = _as_int(
                band["max_tcp_udp_conns"],
                f"trust_bands.enforcement_bands[{idx}].max_tcp_udp_conns",
            )
            if max_conns < 0:
                raise ValueError(f"max_tcp_udp_conns must be >= 0, got {max_conns!r}")

        if "throttle_bps_limit" in band:
            bps = _as_int(
                band["throttle_bps_limit"],
                f"trust_bands.enforcement_bands[{idx}].throttle_bps_limit",
            )
            if bps < 0:
                raise ValueError(f"throttle_bps_limit must be >= 0, got {bps!r}")

        lo, lo_inc, hi, hi_inc = _extract_band_bounds(band, idx)
        parsed_bands.append((lo, lo_inc, hi, hi_inc, name))

    parsed_bands.sort(key=lambda item: (item[0], 0 if item[1] else 1))
    first_lo, first_lo_inc, _, _, first_name = parsed_bands[0]
    if abs(first_lo - 0.0) > 1e-9 or not first_lo_inc:
        raise ValueError(
            f"Lowest enforcement band {first_name!r} must start at 0.0 inclusive"
        )

    _, _, last_hi, last_hi_inc, last_name = parsed_bands[-1]
    if abs(last_hi - 1.0) > 1e-9 or not last_hi_inc:
        raise ValueError(
            f"Highest enforcement band {last_name!r} must end at 1.0 inclusive"
        )

    for idx in range(1, len(parsed_bands)):
        _, _, prev_hi, prev_hi_inc, prev_name = parsed_bands[idx - 1]
        curr_lo, curr_lo_inc, _, _, curr_name = parsed_bands[idx]
        if curr_lo < prev_hi - 1e-9:
            raise ValueError(
                f"Overlapping band cutoffs between {prev_name!r} (hi={prev_hi}) "
                f"and {curr_name!r} (lo={curr_lo})"
            )
        if curr_lo > prev_hi + 1e-9:
            raise ValueError(
                f"Gap between band cutoffs {prev_name!r} (hi={prev_hi}) "
                f"and {curr_name!r} (lo={curr_lo})"
            )
        if prev_hi_inc and curr_lo_inc:
            raise ValueError(
                f"Overlapping inclusive boundary at {prev_hi} between "
                f"{prev_name!r} and {curr_name!r}"
            )
        if not prev_hi_inc and not curr_lo_inc:
            raise ValueError(
                f"Uncovered boundary point at {prev_hi} between "
                f"{prev_name!r} and {curr_name!r}"
            )

    jev_cfg = cfg.get("periodic_jev_audit")
    if not isinstance(jev_cfg, dict):
        raise ValueError("trust_bands.periodic_jev_audit must be an object")

    budget = _as_int(
        jev_cfg.get("default_budget_per_cycle"),
        "trust_bands.periodic_jev_audit.default_budget_per_cycle",
    )
    if budget < 0:
        raise ValueError(
            f"trust_bands.periodic_jev_audit.default_budget_per_cycle must be >= 0, got {budget!r}"
        )

    near_margin = _as_finite_float(
        jev_cfg.get("near_threshold_margin"),
        "trust_bands.periodic_jev_audit.near_threshold_margin",
    )
    if near_margin < 0.0:
        raise ValueError(
            f"trust_bands.periodic_jev_audit.near_threshold_margin must be >= 0, got {near_margin!r}"
        )

    weights = jev_cfg.get("stratum_weights")
    expected_strata = {s.value for s in AuditStratum}
    if not isinstance(weights, dict) or set(weights.keys()) != expected_strata:
        raise ValueError(
            f"trust_bands.periodic_jev_audit.stratum_weights must have exact keys "
            f"{sorted(expected_strata)}"
        )

    weight_sum = 0.0
    for stratum_name, w_val in weights.items():
        w = _validate_unit_interval(
            w_val, f"trust_bands.periodic_jev_audit.stratum_weights[{stratum_name!r}]"
        )
        weight_sum += w
    if weight_sum <= 0.0 or abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(
            f"trust_bands.periodic_jev_audit.stratum_weights must sum to 1.0, got {weight_sum!r}"
        )


def _validate_curated_allowlist_config(cfg: dict[str, Any]) -> None:
    if not isinstance(cfg, dict):
        raise ValueError("curated_allowlist config must be a JSON object")

    if "band" in cfg and cfg["band"] != EnforcementBand.CURATED_ALLOWLIST.value:
        raise ValueError(
            f"curated_allowlist.band must be {EnforcementBand.CURATED_ALLOWLIST.value!r}, "
            f"got {cfg['band']!r}"
        )

    allowed_ports_raw = cfg.get("allowed_ports")
    if not isinstance(allowed_ports_raw, list) or not allowed_ports_raw:
        raise ValueError("curated_allowlist.allowed_ports must be a non-empty list")
    allowed_ports = {
        _validate_port(p, f"curated_allowlist.allowed_ports[{i}]")
        for i, p in enumerate(allowed_ports_raw)
    }

    allowed_proto: str | None = None
    if "allowed_protocol" in cfg:
        proto = cfg["allowed_protocol"]
        if not isinstance(proto, str) or proto.lower() not in _VALID_PROTOCOLS:
            raise ValueError(
                f"curated_allowlist.allowed_protocol must be one of {sorted(_VALID_PROTOCOLS)}, "
                f"got {proto!r}"
            )
        allowed_proto = proto.lower()

    categories = cfg.get("categories")
    if not isinstance(categories, dict) or not categories:
        raise ValueError("curated_allowlist.categories must be a non-empty object")

    for cat_name, entries in categories.items():
        if not isinstance(cat_name, str) or not cat_name.strip():
            raise ValueError(f"Invalid allowlist category name: {cat_name!r}")
        if not isinstance(entries, list) or not entries:
            raise ValueError(
                f"curated_allowlist.categories[{cat_name!r}] must be a non-empty list"
            )
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(
                    f"curated_allowlist.categories[{cat_name!r}][{idx}] must be an object"
                )
            svc = entry.get("service")
            if not isinstance(svc, str) or not svc.strip():
                raise ValueError(
                    f"curated_allowlist.categories[{cat_name!r}][{idx}].service must be non-empty"
                )

            ports = entry.get("ports")
            if not isinstance(ports, list) or not ports:
                raise ValueError(
                    f"curated_allowlist.{svc}.ports must be a non-empty list"
                )
            for p_idx, p in enumerate(ports):
                validated_port = _validate_port(
                    p, f"curated_allowlist.{svc}.ports[{p_idx}]"
                )
                if validated_port not in allowed_ports:
                    raise ValueError(
                        f"curated_allowlist.{svc}.ports[{p_idx}]={validated_port} "
                        f"not permitted by allowed_ports={sorted(allowed_ports)}"
                    )

            proto = entry.get("protocol")
            if not isinstance(proto, str) or proto.lower() not in _VALID_PROTOCOLS:
                raise ValueError(
                    f"curated_allowlist.{svc}.protocol must be one of {sorted(_VALID_PROTOCOLS)}, "
                    f"got {proto!r}"
                )
            if allowed_proto is not None and proto.lower() != allowed_proto:
                raise ValueError(
                    f"curated_allowlist.{svc}.protocol={proto!r} does not match "
                    f"allowed_protocol={allowed_proto!r}"
                )

            domains = entry.get("domains")
            if not isinstance(domains, list) or not domains:
                raise ValueError(
                    f"curated_allowlist.{svc}.domains must be a non-empty list"
                )
            for d in domains:
                if (
                    not isinstance(d, str)
                    or not d
                    or any(ch.isspace() for ch in d)
                    or "." not in d
                    or d.startswith(".")
                    or d.endswith(".")
                ):
                    raise ValueError(f"curated_allowlist.{svc} has invalid domain: {d!r}")

            asns = entry.get("asns")
            if not isinstance(asns, list) or not asns:
                raise ValueError(
                    f"curated_allowlist.{svc}.asns must be a non-empty list"
                )
            for a_idx, asn in enumerate(asns):
                asn_int = _as_int(asn, f"curated_allowlist.{svc}.asns[{a_idx}]")
                if not (1 <= asn_int <= _MAX_ASN):
                    raise ValueError(
                        f"curated_allowlist.{svc}.asns[{a_idx}] must be in [1, {_MAX_ASN}], got {asn_int!r}"
                    )


@dataclass(frozen=True, slots=True)
class ReoConfig:
    """Validated bundle of Reo heuristics, trust-band, and curated-allowlist configs."""

    heuristics: dict[str, Any]
    trust_bands: dict[str, Any]
    curated_allowlist: dict[str, Any]
    config_dir: Path | None = None

    def __post_init__(self) -> None:
        _validate_heuristics_config(self.heuristics)
        _validate_trust_bands_config(self.trust_bands)
        _validate_curated_allowlist_config(self.curated_allowlist)


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required config file: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a top-level JSON object")
    return data


def load_reo_config(config_dir: Path | str | None = None) -> ReoConfig:
    """Load and validate Reo runtime configs from ``config_dir`` (default: ``REPO_ROOT / 'configs'``)."""
    resolved_dir = Path(config_dir) if config_dir is not None else DEFAULT_CONFIGS_DIR
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Config directory does not exist: {resolved_dir}")

    return ReoConfig(
        heuristics=_read_json_object(resolved_dir / _HEURISTICS_FILENAME),
        trust_bands=_read_json_object(resolved_dir / _TRUST_BANDS_FILENAME),
        curated_allowlist=_read_json_object(resolved_dir / _CURATED_ALLOWLIST_FILENAME),
        config_dir=resolved_dir,
    )


def build_heuristic_bank_from_config(cfg: ReoConfig) -> HeuristicBank:
    """Construct a ``HeuristicBank`` hydrated directly from ``cfg.heuristics``."""
    canonical_by_id = {rule.rule_id: rule for rule in build_default_rules()}
    rules_cfg: dict[str, dict[str, Any]] = cfg.heuristics["rules"]

    hydrated_rules: list[HeuristicRule] = []
    for rule_id, rule_cfg in rules_cfg.items():
        canonical = canonical_by_id[rule_id]
        hydrated_rules.append(
            HeuristicRule(
                rule_id=rule_id,
                threshold=float(rule_cfg["threshold"]),
                severity=float(rule_cfg["severity"]),
                barred_pattern=str(rule_cfg["barred_pattern"]),
                description=str(rule_cfg.get("description", canonical.description)),
                signal_fn=canonical.signal_fn,
                scale_floor=float(rule_cfg.get("scale_floor", canonical.scale_floor)),
                severe_margin_cutoff=float(
                    rule_cfg.get("severe_margin_cutoff", canonical.severe_margin_cutoff)
                ),
            )
        )

    version = str(cfg.heuristics.get("bank_version", "1.0.0"))
    return HeuristicBank(rules=hydrated_rules, version=version)


class _ConfiguredTrustTracker(TrustTracker):
    """TrustTracker subclass that honors custom ``safety_fuse.clamp_trust_max`` values."""

    def __init__(
        self,
        scorer: Tier1Scorer | None = None,
        *,
        alpha: float = 0.70,
        alpha_down: float | None = None,
        alpha_up: float | None = None,
        severe_overflow_count: int = 3,
        clamp_trust_max: float = 0.40,
        max_vms: int = 65536,
    ) -> None:
        super().__init__(
            scorer=scorer,
            alpha=alpha,
            alpha_down=alpha_down,
            alpha_up=alpha_up,
            severe_overflow_count=severe_overflow_count,
            max_vms=max_vms,
        )
        self.clamp_trust_max = float(clamp_trust_max)

    def update(
        self,
        window: dict[str, Any],
        scoring_result: Any = None,
        *,
        mutate_window: bool = True,
    ) -> TrustUpdate:
        res = super().update(window, scoring_result, mutate_window=mutate_window)
        if not res.safety_fuse_tripped or res.trust_ema_tt <= self.clamp_trust_max:
            return res

        # Clamp tighter than TrustTracker's hardcoded 0.40 when configured.
        clamped_tt = round(self.clamp_trust_max, 6)
        band = band_from_trust(clamped_tt)
        barred_patterns = _derive_barred_patterns(
            band,
            res.scoring_result.heuristic_eval.suggested_barred_patterns,
            True,
        )
        tier2_escalated = band == EnforcementBand.CUT_AND_ESCALATE

        state = self._states[res.vm_id]
        state.trust_ema_tt = clamped_tt
        state.band = band

        verdict = copy.copy(res.realtime_verdict)
        verdict["enforcement_band"] = band.value
        verdict["trust_ema_tt"] = clamped_tt
        verdict["tier2_escalated"] = tier2_escalated
        verdict["barred_patterns"] = barred_patterns
        if mutate_window:
            window["realtime_verdict"] = verdict

        return TrustUpdate(
            vm_id=res.vm_id,
            trust_prior_t0=res.trust_prior_t0,
            trust_instant_st=res.trust_instant_st,
            trust_ema_tt=clamped_tt,
            band=band,
            safety_fuse_tripped=True,
            tier2_escalated=tier2_escalated,
            barred_patterns=barred_patterns,
            scoring_result=res.scoring_result,
            realtime_verdict=verdict,
        )


def build_trust_tracker_from_config(
    cfg: ReoConfig,
    scorer: Tier1Scorer | None = None,
) -> TrustTracker:
    """Construct a ``TrustTracker`` hydrated from ``cfg.trust_bands``."""
    ema = cfg.trust_bands["ema"]
    safety_fuse = ema["safety_fuse"]
    clamp_trust_max = float(safety_fuse["clamp_trust_max"])

    effective_scorer = (
        scorer
        if scorer is not None
        else Tier1Scorer(heuristic_bank=build_heuristic_bank_from_config(cfg))
    )

    if abs(clamp_trust_max - 0.40) <= 1e-12:
        tracker = TrustTracker(
            scorer=effective_scorer,
            alpha=float(ema["alpha"]),
            alpha_down=float(ema["alpha_down"]),
            alpha_up=float(ema["alpha_up"]),
            severe_overflow_count=int(safety_fuse["severe_overflow_count"]),
        )
        tracker.clamp_trust_max = clamp_trust_max  # type: ignore[attr-defined]
        return tracker

    return _ConfiguredTrustTracker(
        scorer=effective_scorer,
        alpha=float(ema["alpha"]),
        alpha_down=float(ema["alpha_down"]),
        alpha_up=float(ema["alpha_up"]),
        severe_overflow_count=int(safety_fuse["severe_overflow_count"]),
        clamp_trust_max=clamp_trust_max,
    )


def build_sampler_from_config(cfg: ReoConfig, seed: int = 42) -> StratifiedAuditSampler:
    """Construct a ``StratifiedAuditSampler`` hydrated from ``cfg.trust_bands['periodic_jev_audit']``."""
    jev_cfg = cfg.trust_bands["periodic_jev_audit"]
    target_weights = {
        AuditStratum(stratum_name): float(weight)
        for stratum_name, weight in jev_cfg["stratum_weights"].items()
    }
    return StratifiedAuditSampler(
        budget=int(jev_cfg["default_budget_per_cycle"]),
        seed=seed,
        near_threshold_margin=float(jev_cfg["near_threshold_margin"]),
        target_weights=target_weights,
    )


def get_curated_allowlist_domains(cfg: ReoConfig) -> frozenset[str]:
    """Return the normalized frozenset of curated Band 3 allowlist domains."""
    domains: set[str] = set()
    for entries in cfg.curated_allowlist["categories"].values():
        for entry in entries:
            for domain in entry["domains"]:
                domains.add(domain.strip().lower())
    return frozenset(domains)


def get_curated_allowlist_asns(cfg: ReoConfig) -> frozenset[int]:
    """Return the frozenset of curated Band 3 allowlist ASNs."""
    asns: set[int] = set()
    for entries in cfg.curated_allowlist["categories"].values():
        for entry in entries:
            for asn in entry["asns"]:
                asns.add(int(asn))
    return frozenset(asns)
