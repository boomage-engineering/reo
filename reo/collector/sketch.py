"""Tier 0 in-kernel eBPF sketch mirror, HyperLogLog, leaky bucket, DNS cache, and ASN reputation.

Mirrors the fixed-size O(1) per-packet structures defined in ARCHITECTURE.md (§3.1)
and bpf/reo_common.h / bpf/reo_sketch_math.h:
- Zero raw packet storage in VMSketch (all counters/histograms/HLLs update in O(1)).
- Wire-compatible 64-register 4-bit HyperLogLog packed into 32 bytes for (dst_ip, dst_port).
- Bounded LRU per-(vm_id, dst_ip) lazy-decay leaky bucket.
- Bounded LRU DNS-proxy TTL cache & per-VM stats for O(1) DNS-to-IP correlation.
- Destination ASN reputation table classifying ASNs into 4 closed tiers.
- Note: VMSketch computes egress-only Welford IAT to populate TelemetryWindow's
  egress_iat_* fields (whereas BPF tracks all-packet EWMA IAT in-kernel).
"""

from __future__ import annotations

import bisect
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Iterable


class ASNReputationTier(str, Enum):
    TRUSTED_CDN_REGISTRY = "trusted_cdn_registry"
    NEUTRAL = "neutral"
    LOW_REP_BULLETPROOF = "low_rep_bulletproof"
    KNOWN_MINING_POOL = "known_mining_pool"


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
    49981,   # Example bulletproof / high-abuse ASN
    44477,   # High-abuse hosting ASN
    202425,  # High-abuse hosting ASN
    9009,    # M247 (common VPN/proxy exit in abuse telemetry)
    60068,   # Datacamp / proxy exit
    212238,  # Datacamp / proxy exit
})

DEFAULT_MINING_POOL_ASNS: frozenset[int] = frozenset({
    41378,   # Known public mining pool ASN fixture
    62904,   # Known public mining pool ASN fixture
})


class ASNReputationTable:
    """Offline destination ASN reputation lookup table."""

    def __init__(
        self,
        *,
        trusted_asns: Iterable[int] = DEFAULT_TRUSTED_ASNS,
        low_rep_asns: Iterable[int] = DEFAULT_LOW_REP_ASNS,
        mining_pool_asns: Iterable[int] = DEFAULT_MINING_POOL_ASNS,
    ) -> None:
        self._table: dict[int, ASNReputationTier] = {}
        for asn in trusted_asns:
            self._table[int(asn)] = ASNReputationTier.TRUSTED_CDN_REGISTRY
        for asn in low_rep_asns:
            self._table[int(asn)] = ASNReputationTier.LOW_REP_BULLETPROOF
        for asn in mining_pool_asns:
            self._table[int(asn)] = ASNReputationTier.KNOWN_MINING_POOL

    def register(self, asn: int, tier: ASNReputationTier | str) -> None:
        self._table[int(asn)] = ASNReputationTier(tier)

    def classify(self, asn: int) -> ASNReputationTier:
        return self._table.get(int(asn), ASNReputationTier.NEUTRAL)

    def is_trusted(self, asn: int) -> bool:
        return self.classify(asn) == ASNReputationTier.TRUSTED_CDN_REGISTRY

    def is_bad(self, asn: int) -> bool:
        tier = self.classify(asn)
        return tier in (ASNReputationTier.LOW_REP_BULLETPROOF, ASNReputationTier.KNOWN_MINING_POOL)

    def is_mining_pool(self, asn: int) -> bool:
        return self.classify(asn) == ASNReputationTier.KNOWN_MINING_POOL


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


@lru_cache(maxsize=8192)
def _parse_ipv4_ints(ip: str) -> tuple[int, int, int]:
    """Parse IPv4 string to (host_u32, subnet24_u24, nbo_le_u32); falls back to FNV-1a."""
    parts = ip.split(".")
    if len(parts) == 4:
        try:
            a, b, c, d = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            if 0 <= a <= 255 and 0 <= b <= 255 and 0 <= c <= 255 and 0 <= d <= 255:
                ip_host = (a << 24) | (b << 16) | (c << 8) | d
                ip_nbo_le = (d << 24) | (c << 16) | (b << 8) | a
                return ip_host, ip_host >> 8, ip_nbo_le
        except ValueError:
            pass
    h = 2166136261
    for ch in ip.encode("utf-8", errors="ignore"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h, h >> 8, h


class HyperLogLog64:
    """64-register 4-bit HyperLogLog packed into 32 bytes (wire-identical to bpf/reo_sketch_math.h)."""

    NUM_REGISTERS = 64
    NUM_BYTES = 32
    ALPHA_64 = 0.7213 / (1.0 + 1.079 / 64.0)

    def __init__(self) -> None:
        self._buf = bytearray(self.NUM_BYTES)

    def reset(self) -> None:
        for i in range(self.NUM_BYTES):
            self._buf[i] = 0

    @property
    def raw_bytes(self) -> bytes:
        return bytes(self._buf)

    def get_register(self, idx: int) -> int:
        byte_val = self._buf[idx >> 1]
        return (byte_val >> 4) if (idx & 1) else (byte_val & 0x0F)

    def set_register(self, idx: int, val: int) -> None:
        val = 15 if val > 15 else (0 if val < 0 else val)
        b_idx = idx >> 1
        cur = self._buf[b_idx]
        if idx & 1:
            self._buf[b_idx] = (cur & 0x0F) | (val << 4)
        else:
            self._buf[b_idx] = (cur & 0xF0) | val

    def add_int(self, key: int) -> None:
        """Update HLL using exact BPF reo_hll_update bit extraction (idx = h & 63, trailing-zero rho)."""
        h = _splitmix64(key)
        idx = h & 63
        v = (h >> 6) & 0xFFFFFFFF
        if (v & 0x3FFF) == 0:
            rho = 15
        else:
            rho = 1
            if (v & 0x00FF) == 0:
                rho += 8
                v >>= 8
            if (v & 0x000F) == 0:
                rho += 4
                v >>= 4
            if (v & 0x0003) == 0:
                rho += 2
                v >>= 2
            if (v & 0x0001) == 0:
                rho += 1

        b_idx = idx >> 1
        cur_byte = self._buf[b_idx]
        if idx & 1:
            cur_reg = cur_byte >> 4
            if rho > cur_reg:
                self._buf[b_idx] = (cur_byte & 0x0F) | (rho << 4)
        else:
            cur_reg = cur_byte & 0x0F
            if rho > cur_reg:
                self._buf[b_idx] = (cur_byte & 0xF0) | rho

    def add_ip_port(self, ip: str, port: int) -> None:
        """Hash (__be32 dst_ip, __u16 dst_port) identically to BPF reo_hash_ip_port."""
        _, _, ip_nbo_le = _parse_ipv4_ints(ip)
        self.add_int(ip_nbo_le | ((port & 0xFFFF) << 32))

    def count(self) -> int:
        z = 0.0
        zeros = 0
        for b in self._buf:
            r0 = b & 0x0F
            r1 = b >> 4
            if r0 == 0:
                zeros += 1
            if r1 == 0:
                zeros += 1
            z += (2.0 ** (-r0)) + (2.0 ** (-r1))
        if z == 0.0:
            return 0
        raw_est = self.ALPHA_64 * (self.NUM_REGISTERS * self.NUM_REGISTERS) / z
        if raw_est <= 2.5 * self.NUM_REGISTERS:
            if zeros == self.NUM_REGISTERS:
                return 0
            if zeros > 0:
                return int(round(self.NUM_REGISTERS * math.log(self.NUM_REGISTERS / zeros)))
        return int(round(raw_est))


@dataclass
class _BucketEntry:
    tokens: float
    last_ts_ns: int


class LeakyBucketTracker:
    """Per-VM isolated bounded LRU (vm_id, dst_ip) lazy-decay leaky bucket.

    Enforces both per-VM cap (`max_entries_per_vm`, defaulting to `max_entries`)
    and global `max_entries` using fair-share largest-VM eviction so one noisy VM
    spraying IPs cannot evict a quiet neighbor VM's leaky-bucket entries.
    """

    def __init__(
        self,
        threshold: float = 256.0,
        decay_rate_per_sec: float = 64.0,
        max_entries: int = 4096,
        max_entries_per_vm: int | None = None,
        max_vms: int = 4096,
    ) -> None:
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        if decay_rate_per_sec < 0:
            raise ValueError("decay_rate_per_sec must be non-negative")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if max_vms <= 0:
            raise ValueError("max_vms must be positive")
        self.threshold = float(threshold)
        self.decay_rate_per_sec = float(decay_rate_per_sec)
        self.max_entries = int(max_entries)
        self.max_vms = int(max_vms)
        per_vm = self.max_entries if max_entries_per_vm is None else int(max_entries_per_vm)
        if per_vm <= 0:
            raise ValueError("max_entries_per_vm must be positive")
        self.max_entries_per_vm = per_vm
        self._vm_buckets: OrderedDict[str, OrderedDict[str, _BucketEntry]] = OrderedDict()
        self._total_entries: int = 0

    def _evict_from_largest_vm(self) -> None:
        largest_vm = max(self._vm_buckets, key=lambda vid: len(self._vm_buckets[vid]))
        lmap = self._vm_buckets[largest_vm]
        if lmap:
            lmap.popitem(last=False)
            self._total_entries -= 1
            if not lmap:
                del self._vm_buckets[largest_vm]

    def update(
        self,
        vm_id: str,
        dst_ip: str,
        now_ns: int,
        tokens: float = 1.0,
    ) -> tuple[float, bool]:
        """Apply lazy time decay, add tokens, and return (normalized_level, overflowed)."""
        vm_map = self._vm_buckets.get(vm_id)
        if vm_map is None:
            if len(self._vm_buckets) >= self.max_vms:
                _, evicted_map = self._vm_buckets.popitem(last=False)
                self._total_entries -= len(evicted_map)
            vm_map = OrderedDict()
            self._vm_buckets[vm_id] = vm_map
        else:
            self._vm_buckets.move_to_end(vm_id)

        entry = vm_map.get(dst_ip)
        if entry is None:
            new_tokens = float(tokens)
            if len(vm_map) >= self.max_entries_per_vm:
                vm_map.popitem(last=False)
                self._total_entries -= 1
            elif self._total_entries >= self.max_entries:
                self._evict_from_largest_vm()
                if vm_id not in self._vm_buckets:
                    vm_map = OrderedDict()
                    self._vm_buckets[vm_id] = vm_map
            vm_map[dst_ip] = _BucketEntry(tokens=min(new_tokens, self.threshold * 2.0), last_ts_ns=now_ns)
            self._total_entries += 1
        else:
            vm_map.move_to_end(dst_ip)
            elapsed_s = max(0.0, (now_ns - entry.last_ts_ns) * 1e-9)
            decayed = max(0.0, entry.tokens - elapsed_s * self.decay_rate_per_sec)
            new_tokens = decayed + float(tokens)
            entry.tokens = min(new_tokens, self.threshold * 2.0)
            if now_ns > entry.last_ts_ns:
                entry.last_ts_ns = now_ns

        overflow = new_tokens > self.threshold
        return new_tokens / self.threshold, overflow

    def peek_level(self, vm_id: str, dst_ip: str, now_ns: int) -> float:
        """Return lazy-decayed normalized level without modifying state."""
        vm_map = self._vm_buckets.get(vm_id)
        if vm_map is None:
            return 0.0
        entry = vm_map.get(dst_ip)
        if entry is None:
            return 0.0
        elapsed_s = max(0.0, (now_ns - entry.last_ts_ns) * 1e-9)
        decayed = max(0.0, entry.tokens - elapsed_s * self.decay_rate_per_sec)
        return decayed / self.threshold

    def clear_vm(self, vm_id: str) -> None:
        vm_map = self._vm_buckets.pop(vm_id, None)
        if vm_map is not None:
            self._total_entries -= len(vm_map)

    def __len__(self) -> int:
        return self._total_entries


@dataclass
class _DNSEntry:
    expires_ns: int


@dataclass
class _VM_DNSStats:
    queries: int = 0
    nxdomain: int = 0
    high_entropy_labels: int = 0


class DNSProxyCache:
    """Per-VM isolated bounded LRU DNS-proxy TTL cache and bounded per-VM DNS stats."""

    def __init__(
        self,
        max_entries: int = 8192,
        default_ttl_ns: int = 300_000_000_000,
        max_vms: int = 4096,
        max_entries_per_vm: int | None = None,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if max_vms <= 0:
            raise ValueError("max_vms must be positive")
        self.max_entries = int(max_entries)
        self.max_vms = int(max_vms)
        per_vm = self.max_entries if max_entries_per_vm is None else int(max_entries_per_vm)
        if per_vm <= 0:
            raise ValueError("max_entries_per_vm must be positive")
        self.max_entries_per_vm = per_vm
        self.default_ttl_ns = int(default_ttl_ns)
        self._vm_entries: OrderedDict[str, OrderedDict[str, _DNSEntry]] = OrderedDict()
        self._vm_stats: OrderedDict[str, _VM_DNSStats] = OrderedDict()
        self._total_entries: int = 0

    def _evict_from_largest_vm(self) -> None:
        if not self._vm_entries:
            return
        largest_vm = max(self._vm_entries, key=lambda vid: len(self._vm_entries[vid]))
        lmap = self._vm_entries[largest_vm]
        if lmap:
            lmap.popitem(last=False)
            self._total_entries -= 1
            if not lmap:
                del self._vm_entries[largest_vm]

    def record_resolution(
        self,
        vm_id: str,
        resolved_ip: str | None,
        now_ns: int,
        ttl_ns: int | None = None,
        *,
        nxdomain: bool = False,
        high_entropy_label: bool = False,
    ) -> None:
        """Record a DNS query/response from the sandbox DNS proxy."""
        stats = self._vm_stats.get(vm_id)
        if stats is None:
            if len(self._vm_stats) >= self.max_vms:
                evicted_vm, _ = self._vm_stats.popitem(last=False)
                evicted_entries = self._vm_entries.pop(evicted_vm, None)
                if evicted_entries is not None:
                    self._total_entries -= len(evicted_entries)
            stats = _VM_DNSStats()
            self._vm_stats[vm_id] = stats
        else:
            self._vm_stats.move_to_end(vm_id)

        stats.queries += 1
        if nxdomain:
            stats.nxdomain += 1
        if high_entropy_label:
            stats.high_entropy_labels += 1

        if resolved_ip and not nxdomain:
            ttl = self.default_ttl_ns if ttl_ns is None else int(ttl_ns)
            expires_ns = now_ns + max(0, ttl)
            vm_map = self._vm_entries.get(vm_id)
            if vm_map is None:
                vm_map = OrderedDict()
                self._vm_entries[vm_id] = vm_map
            else:
                self._vm_entries.move_to_end(vm_id)

            if resolved_ip in vm_map:
                vm_map.move_to_end(resolved_ip)
                vm_map[resolved_ip].expires_ns = max(vm_map[resolved_ip].expires_ns, expires_ns)
            else:
                if len(vm_map) >= self.max_entries_per_vm:
                    vm_map.popitem(last=False)
                    self._total_entries -= 1
                elif self._total_entries >= self.max_entries:
                    self._evict_from_largest_vm()
                    if vm_id not in self._vm_entries:
                        vm_map = OrderedDict()
                        self._vm_entries[vm_id] = vm_map
                vm_map[resolved_ip] = _DNSEntry(expires_ns=expires_ns)
                self._total_entries += 1

    def is_resolved(self, vm_id: str, dst_ip: str, now_ns: int) -> bool:
        """Check whether dst_ip was resolved by DNS for vm_id within TTL."""
        vm_map = self._vm_entries.get(vm_id)
        if vm_map is None:
            return False
        entry = vm_map.get(dst_ip)
        if entry is None:
            return False
        if now_ns > entry.expires_ns:
            del vm_map[dst_ip]
            self._total_entries -= 1
            return False
        vm_map.move_to_end(dst_ip)
        self._vm_entries.move_to_end(vm_id)
        return True

    def get_vm_stats(self, vm_id: str, *, reset: bool = False) -> tuple[int, int, int]:
        """Return (queries, nxdomain, high_entropy_labels) for vm_id."""
        stats = self._vm_stats.get(vm_id)
        if stats is None:
            return 0, 0, 0
        self._vm_stats.move_to_end(vm_id)
        out = (stats.queries, stats.nxdomain, stats.high_entropy_labels)
        if reset:
            stats.queries = 0
            stats.nxdomain = 0
            stats.high_entropy_labels = 0
        return out

    def clear_vm(self, vm_id: str) -> None:
        self._vm_stats.pop(vm_id, None)
        vm_map = self._vm_entries.pop(vm_id, None)
        if vm_map is not None:
            self._total_entries -= len(vm_map)

    def __len__(self) -> int:
        return self._total_entries


class _FixedBinHistogram:
    """O(1)-space histogram with fixed bin edges for quantile estimation without storing samples."""

    def __init__(self, edges: tuple[float, ...]) -> None:
        self._edges = edges
        self._n_bins = len(edges) - 1
        self._counts = [0] * self._n_bins
        self._total = 0

    def reset(self) -> None:
        for i in range(self._n_bins):
            self._counts[i] = 0
        self._total = 0

    def add(self, value: float) -> None:
        if value <= self._edges[0]:
            idx = 0
        elif value >= self._edges[-1]:
            idx = self._n_bins - 1
        else:
            idx = bisect.bisect_right(self._edges, value) - 1
            if idx >= self._n_bins:
                idx = self._n_bins - 1
        self._counts[idx] += 1
        self._total += 1

    @property
    def total(self) -> int:
        return self._total

    def quantile(self, q: float) -> float:
        if self._total == 0:
            return 0.0
        target = q * (self._total - 1) + 1.0
        cum = 0
        for i in range(self._n_bins):
            c = self._counts[i]
            if c == 0:
                continue
            prev = cum
            cum += c
            if cum >= target:
                frac = (target - prev) / c
                lo = self._edges[i]
                hi = self._edges[i + 1]
                return lo + frac * (hi - lo)
        return self._edges[-1]


_PKT_LEN_EDGES: tuple[float, ...] = (
    0.0, 40.0, 64.0, 80.0, 100.0, 128.0, 160.0, 200.0, 256.0, 320.0,
    400.0, 512.0, 640.0, 800.0, 1000.0, 1200.0, 1400.0, 1500.0, 2048.0,
    4096.0, 8192.0, 16384.0, 65536.0,
)

_IAT_MS_EDGES: tuple[float, ...] = (
    0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0,
    100.0, 150.0, 200.0, 300.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0,
    3500.0, 5000.0, 10000.0, 30000.0, 60000.0,
)

_TLS_CLUSTER_PRIORITY: dict[str, int] = {
    "none": 0,
    "known_benign": 1,
    "novel_outlier": 2,
    "known_malicious": 3,
}


@dataclass(slots=True)
class PacketEvent:
    """Single packet observation consumed in O(1) by VMSketch.ingest_packet."""

    vm_id: str
    timestamp_ns: int
    direction: str  # "egress" or "ingress"
    pkt_len: int
    dst_ip: str
    dst_port: int
    src_port: int = 0
    protocol: str = "tcp"
    dst_asn: int = 0
    is_syn: bool = False
    is_syn_ack: bool = False
    is_rst: bool = False
    is_icmp_unreach: bool = False
    is_new_flow: bool = False
    is_flow_close: bool = False
    is_tls: bool = False
    tls_cipher_suite: int = 0
    tls_ext_count: int = 0
    tls_self_signed: bool = False
    tls_app_rec_len: int = 0
    tls_cluster_state: str = "none"


class VMSketch:
    """Python mirror of Tier 0 in-kernel `vm_sketch` updated in O(1) per packet.

    Stores zero raw packets. Maintains fixed-memory exponentially decayed counters,
    Welford/EWMA egress flow stats, 64-register 4-bit HyperLogLogs, a bounded
    port-entropy table, and integrates with LeakyBucketTracker, DNSProxyCache, and
    ASNReputationTable.
    """

    SMALL_PKT_THRESHOLD = 100
    MAX_CAPPED_ASNS = 64

    def __init__(
        self,
        vm_id: str,
        *,
        leaky_bucket: LeakyBucketTracker | None = None,
        dns_cache: DNSProxyCache | None = None,
        asn_table: ASNReputationTable | None = None,
        ewma_half_life_s: float = 10.0,
    ) -> None:
        self.vm_id = vm_id
        self.leaky_bucket = leaky_bucket if leaky_bucket is not None else LeakyBucketTracker()
        self.dns_cache = dns_cache if dns_cache is not None else DNSProxyCache()
        self.asn_table = asn_table if asn_table is not None else ASNReputationTable()
        self.ewma_half_life_s = max(0.5, float(ewma_half_life_s))

        # Window + exponentially decayed counters
        self.egress_pkts: int = 0
        self.ingress_pkts: int = 0
        self.egress_bytes: int = 0
        self.ingress_bytes: int = 0
        self.small_egress_pkts: int = 0

        self.egress_pkts_ewma: float = 0.0
        self.ingress_pkts_ewma: float = 0.0
        self.egress_bytes_ewma: float = 0.0
        self.ingress_bytes_ewma: float = 0.0
        self.small_egress_pkts_ewma: float = 0.0
        self._last_ewma_ts_ns: int | None = None

        # Directional pkt_len and egress IAT streaming statistics (O(1) space)
        self._egress_len_hist = _FixedBinHistogram(_PKT_LEN_EDGES)
        self._ingress_len_hist = _FixedBinHistogram(_PKT_LEN_EDGES)
        self._egress_len_mean: float = 0.0
        self._egress_len_m2: float = 0.0

        self._last_egress_ts_ns: int | None = None
        self._iat_hist = _FixedBinHistogram(_IAT_MS_EDGES)
        self._iat_mean_ms: float = 0.0
        self._iat_m2_ms: float = 0.0
        self._iat_count: int = 0

        # Cardinality & fanout
        self.hll_dst_ip_port = HyperLogLog64()
        self.hll_dst_ips = HyperLogLog64()
        self.hll_dst_subnets = HyperLogLog64()
        self.hll_dst_ports = HyperLogLog64()
        self._port_bins = [0] * 64
        self._port_total: int = 0
        self._seen_asns: set[int] = set()

        # Handshake / failure / flow counters
        self.syn_cnt: int = 0
        self.syn_ack_cnt: int = 0
        self.rst_cnt: int = 0
        self.icmp_unreach_cnt: int = 0
        self.new_flow_cnt: int = 0
        self.active_tcp_udp_conns: int = 0
        self.dropped_pkts: int = 0

        # Leaky bucket & DNS-to-IP & ASN reputation
        self.max_dst_ip_bucket_level: float = 0.0
        self.leaky_bucket_overflows: int = 0
        self.dns_preceded_conns: int = 0
        self.raw_ip_conns: int = 0
        self.trusted_asn_hits: int = 0
        self.bad_asn_hits: int = 0
        self.mining_pool_hits: int = 0
        self._asn_classified_total: int = 0
        self._dns_preceded_pkts: int = 0
        self._raw_ip_pkts: int = 0
        self._trusted_asn_pkts: int = 0
        self._bad_asn_pkts: int = 0
        self._mining_pool_pkt_hits: int = 0
        self._asn_pkt_total: int = 0

        # TLS profile summaries
        self.tls_flow_count: int = 0
        self.tls_nonstandard_port_cnt: int = 0
        self.tls_cipher_suite_sum: float = 0.0
        self._tls_cipher_cnt: int = 0
        self.tls_ext_count_sum: float = 0.0
        self._tls_ext_cnt: int = 0
        self.tls_self_signed_cnt: int = 0
        self._tls_app_len_hist = _FixedBinHistogram(_PKT_LEN_EDGES)
        self.tls_upstream_records: int = 0
        self.tls_downstream_records: int = 0
        self.tls_cluster_state: str = "none"

        self.first_pkt_ns: int | None = None
        self.last_pkt_ns: int | None = None

    def _decay_ewma(self, now_ns: int) -> None:
        if self._last_ewma_ts_ns is None:
            self._last_ewma_ts_ns = now_ns
            return
        if now_ns <= self._last_ewma_ts_ns:
            return
        elapsed_s = (now_ns - self._last_ewma_ts_ns) * 1e-9
        factor = math.exp(-0.6931471805599453 * (elapsed_s / self.ewma_half_life_s))
        self.egress_pkts_ewma *= factor
        self.ingress_pkts_ewma *= factor
        self.egress_bytes_ewma *= factor
        self.ingress_bytes_ewma *= factor
        self.small_egress_pkts_ewma *= factor
        self._last_ewma_ts_ns = now_ns

    def ingest_packet(self, event: PacketEvent) -> None:
        """Update all sketch counters, HLLs, leaky bucket, and DNS/ASN signals in O(1)."""
        if event.vm_id != self.vm_id:
            raise ValueError(f"Packet vm_id={event.vm_id!r} does not match sketch vm_id={self.vm_id!r}")

        ts = event.timestamp_ns
        if self.first_pkt_ns is None or ts < self.first_pkt_ns:
            self.first_pkt_ns = ts
        if self.last_pkt_ns is None or ts > self.last_pkt_ns:
            self.last_pkt_ns = ts

        self._decay_ewma(ts)
        pkt_len = max(0, int(event.pkt_len))

        if event.is_icmp_unreach:
            self.icmp_unreach_cnt += 1

        if event.direction == "egress":
            self.egress_pkts += 1
            self.egress_bytes += pkt_len
            self.egress_pkts_ewma += 1.0
            self.egress_bytes_ewma += pkt_len
            if pkt_len < self.SMALL_PKT_THRESHOLD:
                self.small_egress_pkts += 1
                self.small_egress_pkts_ewma += 1.0

            self._egress_len_hist.add(float(pkt_len))
            delta = float(pkt_len) - self._egress_len_mean
            self._egress_len_mean += delta / self.egress_pkts
            self._egress_len_m2 += delta * (float(pkt_len) - self._egress_len_mean)

            if self._last_egress_ts_ns is not None and ts >= self._last_egress_ts_ns:
                iat_ms = (ts - self._last_egress_ts_ns) * 1e-6
                self._iat_hist.add(iat_ms)
                self._iat_count += 1
                d_iat = iat_ms - self._iat_mean_ms
                self._iat_mean_ms += d_iat / self._iat_count
                self._iat_m2_ms += d_iat * (iat_ms - self._iat_mean_ms)
            if self._last_egress_ts_ns is None or ts >= self._last_egress_ts_ns:
                self._last_egress_ts_ns = ts

            # Wire-compatible Cardinality HLL updates (O(1))
            _, subnet24, ip_nbo_le = _parse_ipv4_ints(event.dst_ip)
            port = event.dst_port & 0xFFFF
            self.hll_dst_ips.add_int(ip_nbo_le)
            self.hll_dst_subnets.add_int(subnet24)
            self.hll_dst_ports.add_int(port << 32)
            self.hll_dst_ip_port.add_int(ip_nbo_le | (port << 32))

            # Bounded O(1) port histogram for entropy
            self._port_bins[_splitmix64(port) & 63] += 1
            self._port_total += 1

            # Per-(vm_id, dst_ip) lazy-decay leaky bucket
            bucket_level, overflowed = self.leaky_bucket.update(self.vm_id, event.dst_ip, ts, 1.0)
            if bucket_level > self.max_dst_ip_bucket_level:
                self.max_dst_ip_bucket_level = bucket_level
            if overflowed:
                self.leaky_bucket_overflows += 1
                self.dropped_pkts += 1

            # DNS-to-IP correlation (skip port 53 resolver queries, matching BPF)
            is_dns_ok = False
            if port != 53:
                is_dns_ok = self.dns_cache.is_resolved(self.vm_id, event.dst_ip, ts)
                if is_dns_ok:
                    self._dns_preceded_pkts += 1
                else:
                    self._raw_ip_pkts += 1

            asn_tier: ASNReputationTier | None = None
            if event.dst_asn > 0:
                if len(self._seen_asns) < self.MAX_CAPPED_ASNS:
                    self._seen_asns.add(event.dst_asn)
                asn_tier = self.asn_table.classify(event.dst_asn)
                self._asn_pkt_total += 1
                if asn_tier == ASNReputationTier.TRUSTED_CDN_REGISTRY:
                    self._trusted_asn_pkts += 1
                elif asn_tier == ASNReputationTier.LOW_REP_BULLETPROOF:
                    self._bad_asn_pkts += 1
                elif asn_tier == ASNReputationTier.KNOWN_MINING_POOL:
                    self._bad_asn_pkts += 1
                    self._mining_pool_pkt_hits += 1

            is_new_conn = event.is_new_flow or (event.is_syn and not event.is_rst)
            if is_new_conn:
                self.new_flow_cnt += 1
                self.active_tcp_udp_conns += 1
                if port != 53:
                    if is_dns_ok:
                        self.dns_preceded_conns += 1
                    else:
                        self.raw_ip_conns += 1

                if asn_tier is not None:
                    self._asn_classified_total += 1
                    if asn_tier == ASNReputationTier.TRUSTED_CDN_REGISTRY:
                        self.trusted_asn_hits += 1
                    elif asn_tier == ASNReputationTier.LOW_REP_BULLETPROOF:
                        self.bad_asn_hits += 1
                    elif asn_tier == ASNReputationTier.KNOWN_MINING_POOL:
                        self.bad_asn_hits += 1
                        self.mining_pool_hits += 1

            if event.is_syn:
                self.syn_cnt += 1
            if event.is_syn_ack:
                self.syn_ack_cnt += 1
            if event.is_rst:
                self.rst_cnt += 1

            if event.is_tls:
                if event.is_new_flow:
                    self.tls_flow_count += 1
                    if event.dst_port not in (443, 8443):
                        self.tls_nonstandard_port_cnt += 1
                    if event.tls_cipher_suite > 0:
                        self.tls_cipher_suite_sum += float(event.tls_cipher_suite)
                        self._tls_cipher_cnt += 1
                    if event.tls_ext_count > 0:
                        self.tls_ext_count_sum += float(event.tls_ext_count)
                        self._tls_ext_cnt += 1
                    if event.tls_self_signed:
                        self.tls_self_signed_cnt += 1
                self.tls_upstream_records += 1
                if event.tls_app_rec_len > 0:
                    self._tls_app_len_hist.add(float(event.tls_app_rec_len))
                if _TLS_CLUSTER_PRIORITY.get(event.tls_cluster_state, 0) > _TLS_CLUSTER_PRIORITY.get(self.tls_cluster_state, 0):
                    self.tls_cluster_state = event.tls_cluster_state

        elif event.direction == "ingress":
            self.ingress_pkts += 1
            self.ingress_bytes += pkt_len
            self.ingress_pkts_ewma += 1.0
            self.ingress_bytes_ewma += pkt_len
            self._ingress_len_hist.add(float(pkt_len))

            if event.is_syn_ack:
                self.syn_ack_cnt += 1
            if event.is_rst:
                self.rst_cnt += 1
            if event.is_tls:
                self.tls_downstream_records += 1
        else:
            raise ValueError(f"Unsupported direction: {event.direction!r}")

        if event.is_flow_close and self.active_tcp_udp_conns > 0:
            self.active_tcp_udp_conns -= 1

    def reset_window(self) -> None:
        """Reset per-window counters while retaining EWMA state and active connection count."""
        self.egress_pkts = 0
        self.ingress_pkts = 0
        self.egress_bytes = 0
        self.ingress_bytes = 0
        self.small_egress_pkts = 0
        self._egress_len_hist.reset()
        self._ingress_len_hist.reset()
        self._egress_len_mean = 0.0
        self._egress_len_m2 = 0.0
        self._iat_hist.reset()
        self._iat_mean_ms = 0.0
        self._iat_m2_ms = 0.0
        self._iat_count = 0
        self._last_egress_ts_ns = None
        self.hll_dst_ip_port.reset()
        self.hll_dst_ips.reset()
        self.hll_dst_subnets.reset()
        self.hll_dst_ports.reset()
        for i in range(64):
            self._port_bins[i] = 0
        self._port_total = 0
        self._seen_asns.clear()
        self.syn_cnt = 0
        self.syn_ack_cnt = 0
        self.rst_cnt = 0
        self.icmp_unreach_cnt = 0
        self.new_flow_cnt = 0
        self.dropped_pkts = 0
        self.max_dst_ip_bucket_level = 0.0
        self.leaky_bucket_overflows = 0
        self.dns_preceded_conns = 0
        self.raw_ip_conns = 0
        self.trusted_asn_hits = 0
        self.bad_asn_hits = 0
        self.mining_pool_hits = 0
        self._asn_classified_total = 0
        self._dns_preceded_pkts = 0
        self._raw_ip_pkts = 0
        self._trusted_asn_pkts = 0
        self._bad_asn_pkts = 0
        self._mining_pool_pkt_hits = 0
        self._asn_pkt_total = 0
        self.tls_flow_count = 0
        self.tls_nonstandard_port_cnt = 0
        self.tls_cipher_suite_sum = 0.0
        self._tls_cipher_cnt = 0
        self.tls_ext_count_sum = 0.0
        self._tls_ext_cnt = 0
        self.tls_self_signed_cnt = 0
        self._tls_app_len_hist.reset()
        self.tls_upstream_records = 0
        self.tls_downstream_records = 0
        self.tls_cluster_state = "none"
        self.first_pkt_ns = None
        self.last_pkt_ns = None

    def dst_port_entropy(self) -> float:
        """Compute Shannon entropy (bits) over the O(1) bounded port histogram."""
        total = self._port_total
        if total <= 1:
            return 0.0
        entropy = 0.0
        inv_total = 1.0 / total
        for c in self._port_bins:
            if c > 0:
                p = c * inv_total
                entropy -= p * math.log2(p)
        return entropy

    def egress_pkt_len_std(self) -> float:
        if self.egress_pkts < 2:
            return 0.0
        return math.sqrt(max(0.0, self._egress_len_m2 / (self.egress_pkts - 1)))

    def egress_iat_cv(self) -> float:
        if self._iat_count < 2 or self._iat_mean_ms <= 1e-9:
            return 0.0
        std_ms = math.sqrt(max(0.0, self._iat_m2_ms / (self._iat_count - 1)))
        return std_ms / self._iat_mean_ms

    def periodicity_score(self) -> float:
        """Crypto-Aegis periodicity score in [0, 1]; high when egress IAT CV is tight."""
        if self._iat_count < 3 or self._iat_mean_ms <= 1e-9:
            return 0.0
        cv = self.egress_iat_cv()
        sample_conf = min(1.0, self._iat_count / 8.0)
        raw = 1.0 / (1.0 + (cv / 0.35) ** 2)
        return max(0.0, min(1.0, raw * sample_conf))


def now_ns() -> int:
    return time.time_ns()
