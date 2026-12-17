"""Sandbox DNS-to-IP correlator, bounded per-VM LRU cache, and ASN reputation classifier.

Maintains a bounded LRU mapping ``(vm_id, resolved_ip) -> ResolvedEntry(expires_ns, asn_tier)``
mirroring ``bpf/reo_common.h``'s ``vm_dns_resolved_ip_map``, parses wire-format DNS responses,
tracks tunneling/NXDOMAIN counters, and emits strictly numeric ``dns_reputation`` summaries
with zero raw domain or IP strings.
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import socket
import struct
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable

from reo.dns_proxy.entropy import TunnelingMetrics, analyze_domain_tunneling
from reo.dns_proxy.wire import (
    QTYPE_A,
    QTYPE_AAAA,
    QTYPE_CNAME,
    DNSResponse,
    parse_dns_query,
    parse_dns_response,
)

DEFAULT_MAX_DNS_ENTRIES = 65_536       # Matches REO_MAX_DNS_IPS in bpf/reo_common.h
DEFAULT_MAX_ENTRIES_PER_VM = 4_096
DEFAULT_MAX_VMS = 65_536
DEFAULT_MAX_TTL_SECONDS = 3_600        # Cap attacker-supplied TTLs (1h default; configurable)
_U64_MAX = 0xFFFFFFFFFFFFFFFF


class ASNReputationTier(str, Enum):
    """Closed-enum destination ASN/domain reputation tiers."""

    TRUSTED_CDN_REGISTRY = "trusted_cdn_registry"
    NEUTRAL = "neutral"
    LOW_REP_BULLETPROOF = "low_rep_bulletproof"
    KNOWN_MINING_POOL = "known_mining_pool"


ASN_TIER_TO_ID: dict[ASNReputationTier, int] = {
    ASNReputationTier.TRUSTED_CDN_REGISTRY: 0,
    ASNReputationTier.NEUTRAL: 1,
    ASNReputationTier.LOW_REP_BULLETPROOF: 2,
    ASNReputationTier.KNOWN_MINING_POOL: 3,
}

_TIER_PRIORITY: dict[ASNReputationTier, int] = {
    ASNReputationTier.NEUTRAL: 0,
    ASNReputationTier.TRUSTED_CDN_REGISTRY: 1,
    ASNReputationTier.LOW_REP_BULLETPROOF: 2,
    ASNReputationTier.KNOWN_MINING_POOL: 3,
}

DEFAULT_TRUSTED_ASNS: frozenset[int] = frozenset({
    13335,   # Cloudflare (npm, PyPI, CDN)
    54113,   # Fastly (PyPI, GitHub assets, RubyGems)
    20940,   # Akamai
    16625,   # Akamai
    16509,   # Amazon AWS (ECR, S3, Bedrock, Docker Hub mirrors)
    14618,   # Amazon AWS
    15169,   # Google (GCP, GCR, Gemini API)
    396982,  # Google Cloud
    8075,    # Microsoft / Azure / GitHub / OpenAI
    36459,   # GitHub
    32934,   # Meta
    14061,   # DigitalOcean
    63949,   # Linode / Akamai Cloud
    398101,  # Anthropic / Cloud
})

DEFAULT_LOW_REP_ASNS: frozenset[int] = frozenset({
    49981,   # Bulletproof / high-abuse ASN
    44477,   # High-abuse hosting ASN
    202425,  # High-abuse hosting ASN
    9009,    # M247 (common VPN/proxy exit in abuse telemetry)
    60068,   # Datacamp / proxy exit
    212238,  # Datacamp / proxy exit
})

DEFAULT_MINING_POOL_ASNS: frozenset[int] = frozenset({
    41378,   # Known public mining pool ASN
    62904,   # Known public mining pool ASN
})

DEFAULT_TRUSTED_DOMAINS: frozenset[str] = frozenset({
    "pypi.org",
    "pythonhosted.org",
    "npmjs.org",
    "npmjs.com",
    "yarnpkg.com",
    "github.com",
    "githubusercontent.com",
    "githubassets.com",
    "ghcr.io",
    "docker.io",
    "docker.com",
    "cloudflare.com",
    "cloudflare-dns.com",
    "fastly.net",
    "akamai.net",
    "akamaiedge.net",
    "googleapis.com",
    "gstatic.com",
    "amazonaws.com",
    "azure.com",
    "microsoft.com",
    "openai.com",
    "anthropic.com",
    "huggingface.co",
    "crates.io",
    "rubygems.org",
    "golang.org",
    "debian.org",
    "ubuntu.com",
    "alpinelinux.org",
})

DEFAULT_MINING_POOL_DOMAINS: frozenset[str] = frozenset({
    "supportxmr.com",
    "minexmr.com",
    "nanopool.org",
    "f2pool.com",
    "ethermine.org",
    "2miners.com",
    "hashvault.pro",
    "moneroocean.stream",
    "herominers.com",
    "nicehash.com",
    "c3pool.com",
    "unmineable.com",
    "miningpoolhub.com",
    "antpool.com",
    "viabtc.com",
    "slushpool.com",
    "braiins.com",
    "xmrpool.eu",
    "minergate.com",
})

DEFAULT_LOW_REP_DOMAINS: frozenset[str] = frozenset({
    "bulletproof.invalid",
})


@dataclass(slots=True)
class ResolvedEntry:
    """Cached DNS resolution entry matching ``struct dns_ip_val`` in ``bpf/reo_common.h``."""

    expires_ns: int
    asn_tier: ASNReputationTier


@dataclass(frozen=True, slots=True)
class BPFMapUpdate:
    """Userspace-to-BPF map update payload for ``vm_dns_resolved_ip_map``."""

    map_name: str
    vm_id: str
    resolved_ip: str
    expires_ns: int
    asn_tier: ASNReputationTier
    asn_tier_id: int
    resolved_ips: tuple[str, ...]
    key_bytes: bytes
    val_bytes: bytes


@dataclass(frozen=True, slots=True)
class ConnectionCorrelation:
    """Result of checking a VM outbound connection against the DNS cache."""

    is_dns_preceded: bool
    asn_tier: ASNReputationTier


@dataclass(slots=True)
class _VMTelemetryStats:
    """Per-VM numeric counters for ``dns_reputation`` window summaries."""

    queries: int = 0
    nxdomain: int = 0
    high_entropy_labels: int = 0
    dns_preceded_conns: int = 0
    raw_ip_conns: int = 0
    trusted_asn_conns: int = 0
    low_rep_conns: int = 0
    mining_pool_hits: int = 0


def _vm_id_to_u32(vm_id: str | int) -> int:
    try:
        from reo.schema import vm_id_to_u32

        return vm_id_to_u32(vm_id)
    except ImportError:
        if isinstance(vm_id, int):
            val = vm_id & 0xFFFFFFFF
            return val if val != 0 else 1
        s = str(vm_id).strip()
        if s.isdigit():
            val = int(s) & 0xFFFFFFFF
            return val if val != 0 else 1
        digest = hashlib.sha256(s.encode("utf-8")).digest()
        val = int.from_bytes(digest[:4], "big")
        return val if val != 0 else 1


def _normalize_ip(ip: str) -> str:
    stripped = ip.strip()
    # Fast path for IPv4 dotted quads
    if ":" not in stripped:
        try:
            socket.inet_pton(socket.AF_INET, stripped)
            return stripped
        except OSError:
            pass
    try:
        return ipaddress.ip_address(stripped).compressed
    except ValueError:
        return stripped


def _pack_bpf_kv(
    vm_id: str,
    resolved_ip: str,
    expires_ns: int,
    asn_tier: ASNReputationTier,
) -> tuple[bytes, bytes]:
    """Pack C-ABI ``struct dns_ip_key`` (8B) and ``struct dns_ip_val`` (16B)."""
    vm_u32 = _vm_id_to_u32(vm_id)
    tier_id = ASN_TIER_TO_ID[asn_tier]
    safe_expires = min(_U64_MAX, max(0, int(expires_ns)))
    val_bytes = struct.pack("=QII", safe_expires, tier_id, 0)
    try:
        ip_net = socket.inet_pton(socket.AF_INET, resolved_ip)
        key_bytes = struct.pack("=I4s", vm_u32, ip_net)
    except OSError:
        # bpf/reo_common.h dns_ip_key is IPv4-only; leave key_bytes empty for IPv6.
        key_bytes = b""
    return key_bytes, val_bytes


def _domain_matches(host: str, suffix: str) -> bool:
    return host == suffix or host.endswith("." + suffix)


def _clamp01(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


class DNSIPCorrelator:
    """Bounded per-VM LRU DNS-to-IP correlator and destination ASN/domain classifier."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_DNS_ENTRIES,
        max_entries_per_vm: int = DEFAULT_MAX_ENTRIES_PER_VM,
        max_vms: int = DEFAULT_MAX_VMS,
        max_ttl_s: int = DEFAULT_MAX_TTL_SECONDS,
        trusted_asns: Iterable[int] = DEFAULT_TRUSTED_ASNS,
        low_rep_asns: Iterable[int] = DEFAULT_LOW_REP_ASNS,
        mining_pool_asns: Iterable[int] = DEFAULT_MINING_POOL_ASNS,
        trusted_domains: Iterable[str] = DEFAULT_TRUSTED_DOMAINS,
        low_rep_domains: Iterable[str] = DEFAULT_LOW_REP_DOMAINS,
        mining_pool_domains: Iterable[str] = DEFAULT_MINING_POOL_DOMAINS,
        ip_to_asn: dict[str, int] | None = None,
        ip_tier_overrides: dict[str, ASNReputationTier | str] | None = None,
        on_bpf_update: Callable[[BPFMapUpdate], None] | None = None,
    ) -> None:
        if max_entries <= 0:
            raise ValueError(f"max_entries must be > 0, got {max_entries}")
        if max_entries_per_vm <= 0:
            raise ValueError(f"max_entries_per_vm must be > 0, got {max_entries_per_vm}")
        if max_vms <= 0:
            raise ValueError(f"max_vms must be > 0, got {max_vms}")
        if max_ttl_s < 0:
            raise ValueError(f"max_ttl_s must be >= 0, got {max_ttl_s}")

        self.max_entries = int(max_entries)
        self.max_entries_per_vm = int(max_entries_per_vm)
        self.max_vms = int(max_vms)
        self.max_ttl_s = int(max_ttl_s)
        self._on_bpf_update = on_bpf_update

        # Per-VM bounded LRU maps: vm_id -> OrderedDict[normalized_ip, ResolvedEntry]
        self._vm_caches: dict[str, OrderedDict[str, ResolvedEntry]] = {}
        # Global LRU index for enforcing overall REO_MAX_DNS_IPS capacity
        self._global_lru: OrderedDict[tuple[str, str], None] = OrderedDict()
        # Bounded per-VM telemetry counters (prevents unbounded growth under VM churn)
        self._vm_stats: OrderedDict[str, _VMTelemetryStats] = OrderedDict()

        # Offline ASN & domain reputation tables
        self._asn_tiers: dict[int, ASNReputationTier] = {}
        for asn in trusted_asns:
            self._asn_tiers[int(asn)] = ASNReputationTier.TRUSTED_CDN_REGISTRY
        for asn in low_rep_asns:
            self._asn_tiers[int(asn)] = ASNReputationTier.LOW_REP_BULLETPROOF
        for asn in mining_pool_asns:
            self._asn_tiers[int(asn)] = ASNReputationTier.KNOWN_MINING_POOL

        self._trusted_domains: set[str] = {d.strip(".").lower() for d in trusted_domains if d.strip(".")}
        self._low_rep_domains: set[str] = {d.strip(".").lower() for d in low_rep_domains if d.strip(".")}
        self._mining_pool_domains: set[str] = {d.strip(".").lower() for d in mining_pool_domains if d.strip(".")}

        self._ip_to_asn: dict[str, int] = {}
        if ip_to_asn:
            for ip, asn in ip_to_asn.items():
                self._ip_to_asn[_normalize_ip(ip)] = int(asn)

        self._ip_tier_overrides: dict[str, ASNReputationTier] = {}
        if ip_tier_overrides:
            for ip, tier in ip_tier_overrides.items():
                self._ip_tier_overrides[_normalize_ip(ip)] = ASNReputationTier(tier)

    def register_asn(self, asn: int, tier: ASNReputationTier | str) -> None:
        """Register or override an ASN's closed-enum reputation tier."""
        self._asn_tiers[int(asn)] = ASNReputationTier(tier)

    def register_ip(
        self,
        ip: str,
        *,
        asn: int | None = None,
        tier: ASNReputationTier | str | None = None,
    ) -> None:
        """Register an IP-to-ASN mapping and/or explicit IP reputation tier."""
        norm_ip = _normalize_ip(ip)
        if asn is not None:
            self._ip_to_asn[norm_ip] = int(asn)
        if tier is not None:
            self._ip_tier_overrides[norm_ip] = ASNReputationTier(tier)

    def register_domain(self, domain: str, tier: ASNReputationTier | str) -> None:
        """Register a domain suffix into a reputation tier."""
        dom = domain.strip(".").lower()
        resolved_tier = ASNReputationTier(tier)
        self._trusted_domains.discard(dom)
        self._low_rep_domains.discard(dom)
        self._mining_pool_domains.discard(dom)
        if resolved_tier == ASNReputationTier.TRUSTED_CDN_REGISTRY:
            self._trusted_domains.add(dom)
        elif resolved_tier == ASNReputationTier.LOW_REP_BULLETPROOF:
            self._low_rep_domains.add(dom)
        elif resolved_tier == ASNReputationTier.KNOWN_MINING_POOL:
            self._mining_pool_domains.add(dom)

    def _classify_single_domain(self, name: str) -> ASNReputationTier:
        host = name.strip(".").lower()
        if not host:
            return ASNReputationTier.NEUTRAL
        if any(_domain_matches(host, d) for d in self._mining_pool_domains):
            return ASNReputationTier.KNOWN_MINING_POOL
        if any(_domain_matches(host, d) for d in self._low_rep_domains):
            return ASNReputationTier.LOW_REP_BULLETPROOF
        if any(_domain_matches(host, d) for d in self._trusted_domains):
            return ASNReputationTier.TRUSTED_CDN_REGISTRY
        return ASNReputationTier.NEUTRAL

    def _classify_domain_chain(self, qname: str, *cname_targets: str) -> ASNReputationTier:
        """Classify queried domain and CNAME chain without ever upgrading trust from CNAMEs."""
        tier = self._classify_single_domain(qname)
        for cname in cname_targets:
            c_tier = self._classify_single_domain(cname)
            # Only risk-escalating tiers (LOW_REP_BULLETPROOF / KNOWN_MINING_POOL) may
            # propagate from a CNAME; a CNAME can NEVER upgrade a NEUTRAL qname to TRUSTED.
            if c_tier in (
                ASNReputationTier.KNOWN_MINING_POOL,
                ASNReputationTier.LOW_REP_BULLETPROOF,
            ) and _TIER_PRIORITY[c_tier] > _TIER_PRIORITY[tier]:
                tier = c_tier
        return tier

    def _classify_ip_and_asn(
        self,
        norm_ip: str | None,
        dst_asn: int | None,
    ) -> ASNReputationTier:
        if norm_ip is not None and norm_ip in self._ip_tier_overrides:
            return self._ip_tier_overrides[norm_ip]
        asn = dst_asn
        if asn is None and norm_ip is not None:
            asn = self._ip_to_asn.get(norm_ip)
        if asn is not None:
            return self._asn_tiers.get(int(asn), ASNReputationTier.NEUTRAL)
        return ASNReputationTier.NEUTRAL

    def _combine_tiers(
        self,
        domain_tier: ASNReputationTier,
        ip_asn_tier: ASNReputationTier,
    ) -> ASNReputationTier:
        if _TIER_PRIORITY[ip_asn_tier] > _TIER_PRIORITY[domain_tier]:
            return ip_asn_tier
        return domain_tier

    def _get_stats(self, vm_id: str) -> _VMTelemetryStats:
        stats = self._vm_stats.get(vm_id)
        if stats is not None:
            self._vm_stats.move_to_end(vm_id)
            return stats
        while len(self._vm_stats) >= self.max_vms:
            self._vm_stats.popitem(last=False)
        stats = _VMTelemetryStats()
        self._vm_stats[vm_id] = stats
        return stats

    def _delete_cache_key(self, vm_id: str, norm_ip: str) -> None:
        vm_cache = self._vm_caches.get(vm_id)
        if vm_cache is not None:
            vm_cache.pop(norm_ip, None)
            if not vm_cache:
                del self._vm_caches[vm_id]
        self._global_lru.pop((vm_id, norm_ip), None)

    def _put_cache(
        self,
        vm_id: str,
        norm_ip: str,
        entry: ResolvedEntry,
        *,
        max_expires_ns: int | None = None,
    ) -> None:
        vm_cache = self._vm_caches.get(vm_id)
        if vm_cache is None:
            vm_cache = OrderedDict()
            self._vm_caches[vm_id] = vm_cache

        gkey = (vm_id, norm_ip)
        if norm_ip in vm_cache:
            vm_cache.move_to_end(norm_ip)
            existing = vm_cache[norm_ip]
            merged_exp = max(existing.expires_ns, entry.expires_ns)
            if max_expires_ns is not None and merged_exp > max_expires_ns:
                merged_exp = max_expires_ns
            existing.expires_ns = merged_exp
            if _TIER_PRIORITY[entry.asn_tier] > _TIER_PRIORITY[existing.asn_tier]:
                existing.asn_tier = entry.asn_tier
            self._global_lru.move_to_end(gkey)
            return

        # Enforce per-VM LRU cap first so one noisy VM cannot evict other VMs' caches.
        while len(vm_cache) >= self.max_entries_per_vm:
            evicted_ip, _ = vm_cache.popitem(last=False)
            self._global_lru.pop((vm_id, evicted_ip), None)

        # Enforce global REO_MAX_DNS_IPS cap across all VMs.
        while len(self._global_lru) >= self.max_entries:
            (old_vm, old_ip), _ = self._global_lru.popitem(last=False)
            old_cache = self._vm_caches.get(old_vm)
            if old_cache is not None:
                old_cache.pop(old_ip, None)
                if not old_cache:
                    del self._vm_caches[old_vm]

        vm_cache[norm_ip] = entry
        self._global_lru[gkey] = None

    def inspect_dns_query(self, raw_packet_bytes: bytes) -> TunnelingMetrics:
        """Parse a wire-format DNS query and return sanitized TunnelingMetrics."""
        query = parse_dns_query(raw_packet_bytes)
        return analyze_domain_tunneling(query.qname, query.qtype)

    def record_dns_response(
        self,
        vm_id: str,
        raw_packet_bytes: bytes,
        now_ns: int | None = None,
        *,
        dst_asn: int | None = None,
    ) -> BPFMapUpdate | None:
        """Parse a wire-format DNS response, update cache/counters, and emit BPFMapUpdate."""
        ts_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        resp: DNSResponse = parse_dns_response(raw_packet_bytes)
        metrics = analyze_domain_tunneling(resp.qname, resp.qtype)

        stats = self._get_stats(vm_id)
        stats.queries += 1
        if resp.is_nxdomain:
            stats.nxdomain += 1
        if metrics.is_high_entropy or metrics.is_tunneling_suspect:
            stats.high_entropy_labels += 1

        if resp.is_nxdomain:
            return None

        # Follow CNAME chain strictly from resp.qname to reject unsolicited answer injection.
        qname_norm = resp.qname.strip(".").lower()
        cname_edges: dict[str, list[str]] = {}
        for ans in resp.answers:
            if ans.rtype == QTYPE_CNAME and isinstance(ans.value, str):
                src = ans.name.strip(".").lower()
                dst = ans.value.strip(".").lower()
                if src and dst:
                    cname_edges.setdefault(src, []).append(dst)

        valid_names: set[str] = {qname_norm} if qname_norm else set()
        followed_cnames: list[str] = []
        queue: deque[str] = deque(valid_names)
        while queue:
            cur_name = queue.popleft()
            for target in cname_edges.get(cur_name, ()):
                if target not in valid_names:
                    valid_names.add(target)
                    followed_cnames.append(target)
                    queue.append(target)

        ip_answers = [
            ans
            for ans in resp.answers
            if ans.rtype in (QTYPE_A, QTYPE_AAAA)
            and isinstance(ans.value, str)
            and ans.name.strip(".").lower() in valid_names
        ]
        if not ip_answers:
            return None

        domain_tier = self._classify_domain_chain(qname_norm, *followed_cnames)
        max_expires_ns = min(_U64_MAX, ts_ns + self.max_ttl_s * 1_000_000_000)

        updates: list[BPFMapUpdate] = []
        resolved_ips: list[str] = []
        for ans in ip_answers:
            assert isinstance(ans.value, str)
            norm_ip = _normalize_ip(ans.value)
            resolved_ips.append(norm_ip)
            ip_asn_tier = self._classify_ip_and_asn(norm_ip, dst_asn)
            tier = self._combine_tiers(domain_tier, ip_asn_tier)
            clamped_ttl = min(max(0, int(ans.ttl)), self.max_ttl_s)
            expires_ns = min(_U64_MAX, ts_ns + clamped_ttl * 1_000_000_000, max_expires_ns)

            self._put_cache(
                vm_id,
                norm_ip,
                ResolvedEntry(expires_ns=expires_ns, asn_tier=tier),
                max_expires_ns=max_expires_ns,
            )
            key_bytes, val_bytes = _pack_bpf_kv(vm_id, norm_ip, expires_ns, tier)
            upd = BPFMapUpdate(
                map_name="vm_dns_resolved_ip_map",
                vm_id=vm_id,
                resolved_ip=norm_ip,
                expires_ns=expires_ns,
                asn_tier=tier,
                asn_tier_id=ASN_TIER_TO_ID[tier],
                resolved_ips=(norm_ip,),
                key_bytes=key_bytes,
                val_bytes=val_bytes,
            )
            updates.append(upd)

        if self._on_bpf_update is not None:
            for upd in updates:
                self._on_bpf_update(upd)

        # Prefer an IPv4 update as the primary returned BPFMapUpdate (matches IPv4 BPF key).
        primary = next((u for u in updates if u.key_bytes), updates[0])
        return BPFMapUpdate(
            map_name=primary.map_name,
            vm_id=primary.vm_id,
            resolved_ip=primary.resolved_ip,
            expires_ns=primary.expires_ns,
            asn_tier=primary.asn_tier,
            asn_tier_id=primary.asn_tier_id,
            resolved_ips=tuple(resolved_ips),
            key_bytes=primary.key_bytes,
            val_bytes=primary.val_bytes,
        )

    def check_connection(
        self,
        vm_id: str,
        dst_ip: str,
        now_ns: int | None = None,
        *,
        dst_asn: int | None = None,
    ) -> ConnectionCorrelation:
        """Correlate an outbound VM connection against the bounded DNS LRU cache."""
        ts_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        norm_ip = _normalize_ip(dst_ip)
        stats = self._get_stats(vm_id)

        vm_cache = self._vm_caches.get(vm_id)
        entry = vm_cache.get(norm_ip) if vm_cache is not None else None

        is_dns_preceded = False
        if entry is not None:
            if ts_ns <= entry.expires_ns:
                is_dns_preceded = True
                vm_cache.move_to_end(norm_ip)  # type: ignore[union-attr]
                self._global_lru.move_to_end((vm_id, norm_ip))
                tier = entry.asn_tier
                if dst_asn is not None:
                    tier = self._combine_tiers(tier, self._classify_ip_and_asn(norm_ip, dst_asn))
            else:
                self._delete_cache_key(vm_id, norm_ip)
                tier = self._classify_ip_and_asn(norm_ip, dst_asn)
        else:
            tier = self._classify_ip_and_asn(norm_ip, dst_asn)

        if is_dns_preceded:
            stats.dns_preceded_conns += 1
        else:
            stats.raw_ip_conns += 1

        if tier == ASNReputationTier.TRUSTED_CDN_REGISTRY:
            stats.trusted_asn_conns += 1
        elif tier == ASNReputationTier.LOW_REP_BULLETPROOF:
            stats.low_rep_conns += 1
        elif tier == ASNReputationTier.KNOWN_MINING_POOL:
            stats.mining_pool_hits += 1

        return ConnectionCorrelation(is_dns_preceded=is_dns_preceded, asn_tier=tier)

    def window_summary(
        self,
        vm_id: str,
        *,
        window_duration_s: float = 10.0,
        reset: bool = False,
    ) -> dict[str, int | float]:
        """Return strictly numeric ``dns_reputation`` metrics (zero raw domains or IPs)."""
        dur_s = float(window_duration_s)
        if not math.isfinite(dur_s) or dur_s < 1e-3:
            dur_s = 1e-3
        stats = self._vm_stats.get(vm_id)
        if stats is None:
            return {
                "dns_query_rate": 0.0,
                "dns_nxdomain_ratio": 0.0,
                "dns_high_entropy_label_count": 0,
                "dns_preceded_conn_ratio": 0.0,
                "raw_ip_conn_ratio": 0.0,
                "trusted_asn_cdn_ratio": 0.0,
                "dst_reputation_bad_ratio": 0.0,
                "dst_known_mining_pool_hits": 0,
            }

        queries = stats.queries
        query_rate = float(queries / dur_s)
        nxdomain_ratio = _clamp01(stats.nxdomain / queries) if queries > 0 else 0.0
        high_entropy_cnt = int(stats.high_entropy_labels)

        total_conns = stats.dns_preceded_conns + stats.raw_ip_conns
        if total_conns > 0:
            dns_prec_ratio = _clamp01(stats.dns_preceded_conns / total_conns)
            raw_ip_ratio = _clamp01(stats.raw_ip_conns / total_conns)
            trusted_ratio = _clamp01(stats.trusted_asn_conns / total_conns)
            bad_ratio = _clamp01((stats.low_rep_conns + stats.mining_pool_hits) / total_conns)
        else:
            dns_prec_ratio = 0.0
            raw_ip_ratio = 0.0
            trusted_ratio = 0.0
            bad_ratio = 0.0

        mining_hits = int(stats.mining_pool_hits)

        if reset:
            self.reset_vm_window(vm_id)

        return {
            "dns_query_rate": query_rate,
            "dns_nxdomain_ratio": nxdomain_ratio,
            "dns_high_entropy_label_count": high_entropy_cnt,
            "dns_preceded_conn_ratio": dns_prec_ratio,
            "raw_ip_conn_ratio": raw_ip_ratio,
            "trusted_asn_cdn_ratio": trusted_ratio,
            "dst_reputation_bad_ratio": bad_ratio,
            "dst_known_mining_pool_hits": mining_hits,
        }

    def reset_vm_window(self, vm_id: str) -> None:
        """Reset per-VM window counters without clearing the DNS TTL cache."""
        stats = self._vm_stats.get(vm_id)
        if stats is not None:
            stats.queries = 0
            stats.nxdomain = 0
            stats.high_entropy_labels = 0
            stats.dns_preceded_conns = 0
            stats.raw_ip_conns = 0
            stats.trusted_asn_conns = 0
            stats.low_rep_conns = 0
            stats.mining_pool_hits = 0

    def clear_vm(self, vm_id: str) -> None:
        """Evict all cached DNS entries and telemetry stats for ``vm_id``."""
        self._vm_stats.pop(vm_id, None)
        vm_cache = self._vm_caches.pop(vm_id, None)
        if vm_cache is not None:
            for norm_ip in vm_cache:
                self._global_lru.pop((vm_id, norm_ip), None)

    def evict_expired(self, now_ns: int | None = None) -> int:
        """Purge expired entries across all VM caches and return count evicted."""
        now_i = time.monotonic_ns() if now_ns is None else int(now_ns)
        expired: list[tuple[str, str]] = []
        for vm_id, vm_cache in self._vm_caches.items():
            for norm_ip, entry in vm_cache.items():
                if now_i > entry.expires_ns:
                    expired.append((vm_id, norm_ip))
        for vm_id, norm_ip in expired:
            self._delete_cache_key(vm_id, norm_ip)
        return len(expired)

    def cache_size(self, vm_id: str | None = None) -> int:
        """Return number of cached entries for ``vm_id``, or globally if ``vm_id`` is None."""
        if vm_id is None:
            return len(self._global_lru)
        vm_cache = self._vm_caches.get(vm_id)
        return len(vm_cache) if vm_cache is not None else 0

    def __len__(self) -> int:
        return len(self._global_lru)
