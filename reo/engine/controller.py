"""Graduated 4-band enforcement controller with pluggable eBPF / nftables backends."""

from __future__ import annotations

import ipaddress
import re
import subprocess
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Sequence

from reo.schema import EnforcementBand, vm_id_to_u32

_VM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
_NFT_TABLE_RE = re.compile(r"^(ip|ip6|inet|arp|bridge|netdev) [a-zA-Z0-9_-]{1,64}$")
_PIN_PATH_RE = re.compile(r"^/sys/fs/bpf/[a-zA-Z0-9_./-]{1,128}$")

_BAND_INT_MAP: dict[EnforcementBand, int] = {
    EnforcementBand.FULL_EGRESS: 0,
    EnforcementBand.THROTTLE_WEB_ONLY: 1,
    EnforcementBand.CURATED_ALLOWLIST: 2,
    EnforcementBand.CUT_AND_ESCALATE: 3,
}


@dataclass(frozen=True, slots=True)
class PolicyEntry:
    """Materialized per-VM enforcement policy pushed to Tier 0 eBPF / nftables."""

    vm_id: str
    band: EnforcementBand
    barred_patterns: tuple[str, ...]
    max_tcp_udp_conns: int
    throttle_bps_limit: int
    drop_raw_ip: bool
    drop_non_web_ports: bool
    allowlist_only: bool
    block_all_egress: bool
    drop_dst_ip_flood: bool
    updated_at_ms: int
    dns_proxy_ip: str = "0.0.0.0"


@dataclass(frozen=True, slots=True)
class PolicyTransition:
    """Audit record emitted when a VM's enforcement policy transitions."""

    vm_id: str
    prev_band: EnforcementBand | None
    new_band: EnforcementBand
    prev_barred_patterns: tuple[str, ...]
    new_barred_patterns: tuple[str, ...]
    changed: bool
    commands: tuple[str, ...] = ()
    timestamp_ms: int = 0


def _build_policy_entry(
    vm_id: str,
    band: EnforcementBand,
    barred_patterns: tuple[str, ...],
    timestamp_ms: int,
    dns_proxy_ip: str = "0.0.0.0",
) -> PolicyEntry:
    pat_set = set(barred_patterns)
    if band == EnforcementBand.FULL_EGRESS:
        max_conns = 512
        bps_limit = 0  # Unlimited
        drop_raw = "direct_raw_ip" in pat_set
        drop_non_web = "non_80_443_ports" in pat_set
        allowlist = False
        block_all = False
    elif band == EnforcementBand.THROTTLE_WEB_ONLY:
        max_conns = 128
        bps_limit = 2_000_000  # 2 Mbps
        drop_raw = True
        drop_non_web = True
        allowlist = False
        block_all = False
    elif band == EnforcementBand.CURATED_ALLOWLIST:
        max_conns = 64
        bps_limit = 1_000_000  # 1 Mbps
        drop_raw = True
        drop_non_web = True
        allowlist = True
        block_all = False
    else:  # CUT_AND_ESCALATE
        max_conns = 0
        bps_limit = 0
        drop_raw = True
        drop_non_web = True
        allowlist = True
        block_all = True

    return PolicyEntry(
        vm_id=vm_id,
        band=band,
        barred_patterns=barred_patterns,
        max_tcp_udp_conns=max_conns,
        throttle_bps_limit=bps_limit,
        drop_raw_ip=drop_raw,
        drop_non_web_ports=drop_non_web,
        allowlist_only=allowlist,
        block_all_egress=block_all,
        drop_dst_ip_flood="dst_ip_flood" in pat_set,
        updated_at_ms=timestamp_ms,
        dns_proxy_ip=str(ipaddress.IPv4Address(dns_proxy_ip)),
    )


class PolicyBackend(ABC):
    """Abstract enforcement backend interface (eBPF map / nftables)."""

    @abstractmethod
    def apply_policy(self, entry: PolicyEntry) -> tuple[str, ...]:
        """Persist policy entry to enforcement plane and return executed/generated commands."""

    @abstractmethod
    def get_policy(self, vm_id: str) -> PolicyEntry | None:
        """Return currently active policy entry for a VM, if any."""


class InMemoryBPFPolicyBackend(PolicyBackend):
    """In-memory mock of Tier 0 ``vm_policy_map`` for CI and simulation."""

    def __init__(self, *, max_policies: int = 65536) -> None:
        if max_policies <= 0:
            raise ValueError(f"max_policies must be > 0, got {max_policies}")
        self.max_policies = int(max_policies)
        self._policies: OrderedDict[str, PolicyEntry] = OrderedDict()
        self.apply_count: int = 0

    def apply_policy(self, entry: PolicyEntry) -> tuple[str, ...]:
        self._policies[entry.vm_id] = entry
        self._policies.move_to_end(entry.vm_id)
        while len(self._policies) > self.max_policies:
            self._policies.popitem(last=False)
        self.apply_count += 1
        return (
            f"inmem://vm_policy_map/{entry.vm_id} band={entry.band.value} "
            f"patterns={','.join(entry.barred_patterns) or 'none'}",
        )

    def get_policy(self, vm_id: str) -> PolicyEntry | None:
        return self._policies.get(vm_id)

    def all_policies(self) -> dict[str, PolicyEntry]:
        return dict(self._policies)


def _u32_le_hex_bytes(val: int) -> list[str]:
    v = max(0, int(val))
    return [f"0x{(v >> (8 * i)) & 0xFF:02x}" for i in range(4)]


def _u64_le_hex_bytes(val: int) -> list[str]:
    v = max(0, int(val))
    return [f"0x{(v >> (8 * i)) & 0xFF:02x}" for i in range(8)]


def _ipv4_nbo_hex_bytes(ip_str: str) -> list[str]:
    addr = ipaddress.IPv4Address(ip_str)
    return [f"0x{b:02x}" for b in addr.packed]


class SubprocessNftBpfBackend(PolicyBackend):
    """Generates (and optionally runs atomically via ``nft -f -``) ``bpftool`` & ``nft`` commands."""

    def __init__(
        self,
        *,
        dry_run: bool = True,
        pin_map_path: str = "/sys/fs/bpf/reo/vm_policy_map",
        nft_table: str = "inet reo",
        dns_proxy_ip: str = "0.0.0.0",
        max_policies: int = 65536,
        max_history: int = 4096,
        subprocess_timeout_s: float = 5.0,
    ) -> None:
        if not _NFT_TABLE_RE.match(nft_table):
            raise ValueError(f"Invalid nft_table specification: {nft_table!r}")
        if not _PIN_PATH_RE.match(pin_map_path) or ".." in pin_map_path:
            raise ValueError(f"Invalid BPF pin_map_path: {pin_map_path!r}")
        if max_policies <= 0 or max_history <= 0:
            raise ValueError("max_policies and max_history must be > 0")
        self.dry_run = dry_run
        self.pin_map_path = pin_map_path
        self.nft_table = nft_table
        self.dns_proxy_ip = str(ipaddress.IPv4Address(dns_proxy_ip))
        self.max_policies = int(max_policies)
        self.subprocess_timeout_s = float(subprocess_timeout_s)
        self._policies: OrderedDict[str, PolicyEntry] = OrderedDict()
        self.command_history: deque[list[str]] = deque(maxlen=int(max_history))

    def build_commands(self, entry: PolicyEntry) -> list[list[str]]:
        if not _VM_ID_RE.match(entry.vm_id):
            raise ValueError(f"Invalid vm_id for system command generation: {entry.vm_id!r}")

        key_bytes = _u32_le_hex_bytes(vm_id_to_u32(entry.vm_id))
        band_int = _BAND_INT_MAP[entry.band]
        proxy_ip = entry.dns_proxy_ip if entry.dns_proxy_ip != "0.0.0.0" else self.dns_proxy_ip
        # Exact 32-byte layout matching bpf/reo_common.h struct vm_policy
        val_bytes = (
            _u32_le_hex_bytes(band_int)
            + _u32_le_hex_bytes(entry.max_tcp_udp_conns)
            + _u32_le_hex_bytes(256)          # bucket_threshold
            + _u32_le_hex_bytes(64)           # bucket_decay_per_sec
            + _u64_le_hex_bytes(entry.throttle_bps_limit)
            + _ipv4_nbo_hex_bytes(proxy_ip)   # __be32 dns_proxy_ip
            + _u32_le_hex_bytes(0)            # __u32 _pad
        )

        bpf_cmd = [
            "bpftool",
            "map",
            "update",
            "pinned",
            self.pin_map_path,
            "key",
            "hex",
            *key_bytes,
            "value",
            "hex",
            *val_bytes,
        ]

        chain_name = f"vm_{entry.vm_id}"
        table_family, table_name = self.nft_table.split(" ", 1)
        cmds: list[list[str]] = [
            bpf_cmd,
            ["nft", "add", "chain", table_family, table_name, chain_name],
            ["nft", "flush", "chain", table_family, table_name, chain_name],
        ]

        if entry.block_all_egress:
            cmds.append(
                [
                    "nft",
                    "add",
                    "rule",
                    table_family,
                    table_name,
                    chain_name,
                    "counter",
                    "drop",
                ]
            )
            return cmds

        if entry.drop_dst_ip_flood:
            cmds.append(
                [
                    "nft",
                    "add",
                    "rule",
                    table_family,
                    table_name,
                    chain_name,
                    "ip",
                    "daddr",
                    "@reo_dst_blocklist",
                    "drop",
                ]
            )

        if entry.band != EnforcementBand.FULL_EGRESS:
            # Restricted bands drop IPv6 and non-TCP/UDP protocols cleanly.
            cmds.append(
                [
                    "nft",
                    "add",
                    "rule",
                    table_family,
                    table_name,
                    chain_name,
                    "meta",
                    "nfproto",
                    "ipv6",
                    "drop",
                ]
            )
            cmds.append(
                [
                    "nft",
                    "add",
                    "rule",
                    table_family,
                    table_name,
                    chain_name,
                    "meta",
                    "l4proto",
                    "!=",
                    "{",
                    "tcp,",
                    "udp",
                    "}",
                    "drop",
                ]
            )

        if entry.throttle_bps_limit > 0:
            kbytes_sec = max(1, entry.throttle_bps_limit // 8000)
            cmds.append(
                [
                    "nft",
                    "add",
                    "rule",
                    table_family,
                    table_name,
                    chain_name,
                    "limit",
                    "rate",
                    "over",
                    f"{kbytes_sec}",
                    "kbytes/second",
                    "drop",
                ]
            )

        if entry.drop_non_web_ports or entry.allowlist_only or entry.drop_raw_ip:
            if proxy_ip != "0.0.0.0":
                cmds.append(
                    [
                        "nft",
                        "add",
                        "rule",
                        table_family,
                        table_name,
                        chain_name,
                        "ip",
                        "daddr",
                        proxy_ip,
                        "udp",
                        "dport",
                        "53",
                        "accept",
                    ]
                )
            else:
                cmds.append(
                    [
                        "nft",
                        "add",
                        "rule",
                        table_family,
                        table_name,
                        chain_name,
                        "ip",
                        "daddr",
                        "@reo_dns_proxy",
                        "udp",
                        "dport",
                        "53",
                        "accept",
                    ]
                )

        if entry.drop_non_web_ports:
            cmds.append(
                [
                    "nft",
                    "add",
                    "rule",
                    table_family,
                    table_name,
                    chain_name,
                    "meta",
                    "l4proto",
                    "{",
                    "tcp,",
                    "udp",
                    "}",
                    "th",
                    "dport",
                    "!=",
                    "{",
                    "80,",
                    "443",
                    "}",
                    "drop",
                ]
            )

        if entry.allowlist_only:
            cmds.append(
                [
                    "nft",
                    "add",
                    "rule",
                    table_family,
                    table_name,
                    chain_name,
                    "ip",
                    "daddr",
                    "!=",
                    "@reo_curated_allowlist",
                    "drop",
                ]
            )
        elif entry.drop_raw_ip:
            cmds.append(
                [
                    "nft",
                    "add",
                    "rule",
                    table_family,
                    table_name,
                    chain_name,
                    "ip",
                    "saddr",
                    ".",
                    "ip",
                    "daddr",
                    "!=",
                    "@reo_dns_resolved",
                    "drop",
                ]
            )

        return cmds

    def apply_policy(self, entry: PolicyEntry) -> tuple[str, ...]:
        cmds = self.build_commands(entry)
        self.command_history.extend(cmds)
        if not self.dry_run:
            bpf_cmds = [c for c in cmds if c[0] == "bpftool"]
            nft_cmds = [c for c in cmds if c[0] == "nft"]
            for cmd in bpf_cmds:
                subprocess.run(
                    cmd,
                    check=True,
                    shell=False,
                    timeout=self.subprocess_timeout_s,
                    capture_output=True,
                    text=True,
                )
            if nft_cmds:
                # Apply nftables chain flush + rules atomically in one transaction.
                nft_batch = "\n".join(" ".join(c[1:]) for c in nft_cmds) + "\n"
                subprocess.run(
                    ["nft", "-f", "-"],
                    input=nft_batch,
                    check=True,
                    shell=False,
                    timeout=self.subprocess_timeout_s,
                    capture_output=True,
                    text=True,
                )
        self._policies[entry.vm_id] = entry
        self._policies.move_to_end(entry.vm_id)
        while len(self._policies) > self.max_policies:
            self._policies.popitem(last=False)
        return tuple(" ".join(c) for c in cmds)

    def get_policy(self, vm_id: str) -> PolicyEntry | None:
        return self._policies.get(vm_id)


@dataclass
class GraduatedPolicyController:
    """Translates (vm_id, EnforcementBand, barred_patterns) into idempotent updates."""

    backend: PolicyBackend = field(default_factory=InMemoryBPFPolicyBackend)
    audit_log: deque[PolicyTransition] = field(default_factory=lambda: deque(maxlen=10000))

    def apply(
        self,
        vm_id: str,
        band: EnforcementBand | str,
        barred_patterns: Sequence[str] = (),
        *,
        timestamp_ms: int | None = None,
    ) -> PolicyTransition:
        """Apply policy idempotently; skips backend write if state is unchanged."""
        resolved_band = band if isinstance(band, EnforcementBand) else EnforcementBand(str(band))
        normalized_patterns = tuple(sorted(set(str(p) for p in barred_patterns)))
        ts_ms = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)

        current = self.backend.get_policy(vm_id)
        if (
            current is not None
            and current.band == resolved_band
            and current.barred_patterns == normalized_patterns
        ):
            return PolicyTransition(
                vm_id=vm_id,
                prev_band=current.band,
                new_band=resolved_band,
                prev_barred_patterns=current.barred_patterns,
                new_barred_patterns=normalized_patterns,
                changed=False,
                commands=(),
                timestamp_ms=ts_ms,
            )

        entry = _build_policy_entry(vm_id, resolved_band, normalized_patterns, ts_ms)
        commands = self.backend.apply_policy(entry)
        transition = PolicyTransition(
            vm_id=vm_id,
            prev_band=current.band if current is not None else None,
            new_band=resolved_band,
            prev_barred_patterns=current.barred_patterns if current is not None else (),
            new_barred_patterns=normalized_patterns,
            changed=True,
            commands=commands,
            timestamp_ms=ts_ms,
        )
        self.audit_log.append(transition)
        return transition

    def apply_verdict(self, window: dict[str, Any]) -> PolicyTransition:
        """Apply the realtime_verdict embedded in a scored TelemetryWindow."""
        verdict = window.get("realtime_verdict")
        if not verdict:
            raise ValueError("TelemetryWindow is missing realtime_verdict")
        vm_id = str(window["envelope"]["vm_id"])
        ts_ms = int(window["envelope"]["window_start_ms"])
        return self.apply(
            vm_id=vm_id,
            band=verdict["enforcement_band"],
            barred_patterns=verdict.get("barred_patterns", ()),
            timestamp_ms=ts_ms,
        )

    def current_policy(self, vm_id: str) -> PolicyEntry | None:
        return self.backend.get_policy(vm_id)
