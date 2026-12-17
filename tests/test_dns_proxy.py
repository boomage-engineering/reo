"""Comprehensive tests for reo.dns_proxy (wire parser, entropy analyzer, DNS-IP correlator)."""

from __future__ import annotations

import dataclasses
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from reo.auditor.sanitizer import AntiJPDHSanitizer, assert_zero_raw_guest_strings
from reo.dns_proxy import (
    DNS_MAX_ANCOUNT,
    DNS_MAX_PACKET_LEN,
    DNS_MAX_QDCOUNT,
    QTYPE_A,
    QTYPE_AAAA,
    QTYPE_CNAME,
    QTYPE_NULL,
    QTYPE_TXT,
    RCODE_NOERROR,
    RCODE_NXDOMAIN,
    ASNReputationTier,
    BPFMapUpdate,
    ConnectionCorrelation,
    DNSIPCorrelator,
    DNSWireError,
    TunnelingMetrics,
    analyze_domain_tunneling,
    build_dns_query,
    build_dns_response,
    consonant_ratio,
    digit_ratio,
    encode_name,
    parse_dns_query,
    parse_dns_response,
    shannon_entropy,
)
from reo.dns_proxy.correlator import _clamp01
from reo.schema import TELEMETRY_WINDOW_SCHEMA, validate_window, vm_id_to_u32


# ---------------------------------------------------------------------------
# 1. Pure stdlib dependency isolation
# ---------------------------------------------------------------------------

def test_dns_proxy_uses_pure_stdlib_only() -> None:
    """Verify reo.dns_proxy imports cleanly with zero third-party packages."""
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; import reo.dns_proxy; "
        "bad = [m for m in ('numpy','scipy','sklearn','lightgbm','jsonschema') if m in sys.modules]; "
        "assert not bad, f'Unexpected external deps loaded: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. RFC 1035 wire parser & builder tests
# ---------------------------------------------------------------------------

def test_wire_query_roundtrip_supported_qtypes() -> None:
    for qtype in (QTYPE_A, QTYPE_AAAA, QTYPE_TXT, QTYPE_CNAME, QTYPE_NULL):
        pkt = build_dns_query("api.github.com", qtype=qtype, txid=0xCAFE, rd=True)
        q = parse_dns_query(pkt)
        assert q.txid == 0xCAFE
        assert q.rd is True
        assert q.qname == "api.github.com"
        assert q.qtype == qtype
        assert len(q.questions) == 1


def test_wire_response_a_aaaa_cname_txt_null_and_nxdomain() -> None:
    # A record with compression pointer
    pkt_a = build_dns_response(
        "pypi.org",
        QTYPE_A,
        ["151.101.0.223", "151.101.64.223"],
        txid=0x1111,
        ttl=120,
        compress=True,
    )
    resp_a = parse_dns_response(pkt_a)
    assert resp_a.txid == 0x1111
    assert resp_a.rcode == RCODE_NOERROR
    assert not resp_a.is_nxdomain
    assert resp_a.qname == "pypi.org"
    assert resp_a.a_records == ("151.101.0.223", "151.101.64.223")
    assert resp_a.min_ttl == 120

    # AAAA record
    pkt_aaaa = build_dns_response(
        "registry.npmjs.org",
        QTYPE_AAAA,
        ["2606:4700:0000:0000:0000:0000:6810:1a22"],
        ttl=300,
    )
    resp_aaaa = parse_dns_response(pkt_aaaa)
    assert resp_aaaa.aaaa_records == ("2606:4700::6810:1a22",)
    assert resp_aaaa.ip_records == ("2606:4700::6810:1a22",)

    # CNAME + A chain in one response
    pkt_chain = build_dns_response(
        "api.github.com",
        QTYPE_A,
        [
            ("api.github.com", QTYPE_CNAME, 60, "lb.github.akadns.net"),
            ("lb.github.akadns.net", QTYPE_A, 30, "140.82.113.6"),
        ],
    )
    resp_chain = parse_dns_response(pkt_chain)
    assert resp_chain.cname_records == ("lb.github.akadns.net",)
    assert resp_chain.a_records == ("140.82.113.6",)
    assert resp_chain.min_ttl == 30

    # TXT record (including multi-string)
    pkt_txt = build_dns_response(
        "payload.evil.com",
        QTYPE_TXT,
        [("chunk1", "chunk2")],
        ttl=10,
    )
    resp_txt = parse_dns_response(pkt_txt)
    assert resp_txt.txt_records == (("chunk1", "chunk2"),)

    # NULL record
    pkt_null = build_dns_response("tun.evil.com", QTYPE_NULL, [b"\x01\x02\xde\xad\xbe\xef"], ttl=5)
    resp_null = parse_dns_response(pkt_null)
    assert resp_null.answers[0].rtype == QTYPE_NULL
    assert resp_null.answers[0].rdata == b"\x01\x02\xde\xad\xbe\xef"

    # NXDOMAIN
    pkt_nx = build_dns_response("missing.evil.com", QTYPE_A, None, rcode=RCODE_NXDOMAIN)
    resp_nx = parse_dns_response(pkt_nx)
    assert resp_nx.is_nxdomain
    assert resp_nx.rcode == RCODE_NXDOMAIN
    assert resp_nx.answers == ()


def test_wire_multi_hop_compression_pointers() -> None:
    """Valid multi-hop compression pointer (answer -> CNAME suffix -> QNAME suffix)."""
    header = struct.pack("!HHHHHH", 0x2222, 0x8180, 1, 1, 0, 0)
    # Offset 12: 3api6github3com0
    qname = encode_name("api.github.com")
    qsec = qname + struct.pack("!HH", QTYPE_A, 1)
    # Offset of "github.com" inside qname is 12 + 4 = 16 (0xC010)
    # Build answer name: "v2" + pointer to offset 16 ("github.com")
    ans_name = b"\x02v2\xc0\x10"
    ans_rr = ans_name + struct.pack("!HHIH", QTYPE_A, 1, 45, 4) + b"\x01\x02\x03\x04"
    pkt = header + qsec + ans_rr

    resp = parse_dns_response(pkt)
    assert resp.qname == "api.github.com"
    assert resp.answers[0].name == "v2.github.com"
    assert resp.a_records == ("1.2.3.4",)


def test_wire_pointer_loop_and_bounds_dos_protection() -> None:
    """Reject self-loops, 2-node cycles, header pointers, OOB pointers, and truncated packets."""
    # 1. Self-loop pointer at offset 12 (0xC00C)
    hdr_q = struct.pack("!HHHHHH", 0x0001, 0x0100, 1, 0, 0, 0)
    self_loop_q = hdr_q + b"\xc0\x0c" + struct.pack("!HH", QTYPE_A, 1)
    with pytest.raises(DNSWireError, match="loop"):
        parse_dns_query(self_loop_q)

    # 2. Mutual 2-node pointer cycle (offset 12 -> offset 16 -> offset 12)
    two_node_cycle = (
        struct.pack("!HHHHHH", 0x0002, 0x0100, 1, 0, 0, 0)
        + b"\xc0\x10"  # offset 12 -> 16
        + b"\x00\x01"  # filler (offset 14..15)
        + b"\xc0\x0c"  # offset 16 -> 12
        + struct.pack("!HH", QTYPE_A, 1)
    )
    with pytest.raises(DNSWireError, match="loop"):
        parse_dns_query(two_node_cycle)

    # 3. Pointer into 12-byte header (offset 0)
    hdr_ptr = hdr_q + b"\xc0\x00" + struct.pack("!HH", QTYPE_A, 1)
    with pytest.raises(DNSWireError, match="bounds"):
        parse_dns_query(hdr_ptr)

    # 4. Out-of-bounds pointer past EOF
    oob_ptr = hdr_q + b"\xc3\xff" + struct.pack("!HH", QTYPE_A, 1)
    with pytest.raises(DNSWireError, match="bounds"):
        parse_dns_query(oob_ptr)

    # 5. Truncated pointer (single 0xC0 byte)
    trunc_ptr = hdr_q + b"\x01a\xc0"
    with pytest.raises(DNSWireError):
        parse_dns_query(trunc_ptr)

    # 6. Invalid reserved label bits (0x40 / 0x80)
    bad_tag = hdr_q + b"\x41a\x00" + struct.pack("!HH", QTYPE_A, 1)
    with pytest.raises(DNSWireError, match="tag"):
        parse_dns_query(bad_tag)

    # 7. Bogus ANCOUNT=65535 DoS attempt on tiny packet
    bogus_ancount = struct.pack("!HHHHHH", 0x0003, 0x8180, 1, 65535, 0, 0) + encode_name("a.com") + struct.pack("!HH", 1, 1)
    with pytest.raises(DNSWireError):
        parse_dns_response(bogus_ancount)

    # 8. Wrong QR bit & truncated header
    with pytest.raises(DNSWireError):
        parse_dns_query(b"\x00\x01\x02")
    with pytest.raises(DNSWireError):
        parse_dns_query(build_dns_response("pypi.org", QTYPE_A, ["1.2.3.4"]))
    with pytest.raises(DNSWireError):
        parse_dns_response(build_dns_query("pypi.org", QTYPE_A))

    # 9. Invalid A RDLENGTH (!= 4) and AAAA RDLENGTH (!= 16)
    bad_a = (
        struct.pack("!HHHHHH", 0x0004, 0x8180, 1, 1, 0, 0)
        + encode_name("a.com")
        + struct.pack("!HH", QTYPE_A, 1)
        + b"\xc0\x0c"
        + struct.pack("!HHIH", QTYPE_A, 1, 60, 2)
        + b"\x01\x02"
    )
    with pytest.raises(DNSWireError, match="RDLENGTH"):
        parse_dns_response(bad_a)

    # 10. Pointer loop inside CNAME RDATA
    cname_loop = (
        struct.pack("!HHHHHH", 0x0005, 0x8180, 1, 1, 0, 0)
        + encode_name("a.com")
        + struct.pack("!HH", QTYPE_CNAME, 1)
        + b"\xc0\x0c"
        + struct.pack("!HHIH", QTYPE_CNAME, 1, 60, 2)
        + b"\xc0\x1d"  # points to itself inside CNAME RDATA (offset 12 + 7 + 4 + 2 + 10 = 35? Use 0xC00C? Wait: test self-pointer at exact CNAME RDATA offset)
    )
    # Offset of CNAME RDATA: 12 + len(encode_name("a.com"))=7 + 4 + 2 + 10 = 35 (0x23)
    cname_loop = cname_loop[:-2] + b"\xc0\x23"
    with pytest.raises(DNSWireError, match="loop"):
        parse_dns_response(cname_loop)


def test_wire_amplification_caps() -> None:
    """Reject oversized DNS packets (>4096B) and excessive QDCOUNT (>16) / ANCOUNT (>64)."""
    # 1. Oversized packet > 4096 bytes
    oversized = build_dns_query("pypi.org", QTYPE_A) + b"\x00" * (DNS_MAX_PACKET_LEN + 1)
    with pytest.raises(DNSWireError, match="exceeds maximum"):
        parse_dns_query(oversized)
    oversized_resp = build_dns_response("pypi.org", QTYPE_A, ["1.2.3.4"]) + b"\x00" * (DNS_MAX_PACKET_LEN + 1)
    with pytest.raises(DNSWireError, match="exceeds maximum"):
        parse_dns_response(oversized_resp)

    # 2. qdcount > 16
    q_item = encode_name("a.com") + struct.pack("!HH", QTYPE_A, 1)
    qd_too_many = struct.pack("!HHHHHH", 0x0010, 0x0100, DNS_MAX_QDCOUNT + 1, 0, 0, 0) + q_item * (DNS_MAX_QDCOUNT + 1)
    with pytest.raises(DNSWireError, match="QDCOUNT"):
        parse_dns_query(qd_too_many)

    # 3. ancount > 64
    rr_item = b"\xc0\x0c" + struct.pack("!HHIH", QTYPE_A, 1, 60, 4) + b"\x01\x02\x03\x04"
    an_too_many = (
        struct.pack("!HHHHHH", 0x0011, 0x8180, 1, DNS_MAX_ANCOUNT + 1, 0, 0)
        + q_item
        + rr_item * (DNS_MAX_ANCOUNT + 1)
    )
    with pytest.raises(DNSWireError, match="ANCOUNT"):
        parse_dns_response(an_too_many)


# ---------------------------------------------------------------------------
# 3. Entropy & DNS tunneling analyzer tests
# ---------------------------------------------------------------------------

def test_entropy_distinguishes_legitimate_vs_tunneling_and_dga() -> None:
    legitimate = [
        ("pypi.org", QTYPE_A),
        ("registry.npmjs.org", QTYPE_A),
        ("api.github.com", QTYPE_A),
        ("artifacts-cdn.githubusercontent.com", QTYPE_A),
        ("production.cloudflare.docker.com", QTYPE_AAAA),
        ("s3.us-east-1.amazonaws.com", QTYPE_A),
        ("api.openai.com", QTYPE_A),
    ]
    for domain, qtype in legitimate:
        m = analyze_domain_tunneling(domain, qtype)
        assert isinstance(m, TunnelingMetrics)
        assert m.is_high_entropy is False, f"False positive on {domain}: {m}"
        assert m.is_tunneling_qtype is False
        assert m.is_tunneling_suspect is False

    # Short legitimate TXT (SPF/DMARC) should set is_tunneling_qtype but not is_high_entropy
    dmarc = analyze_domain_tunneling("_dmarc.github.com", QTYPE_TXT)
    assert dmarc.is_tunneling_qtype is True
    assert dmarc.is_high_entropy is False
    assert dmarc.is_tunneling_suspect is False

    malicious_tunnels = [
        # iodine-like base32/base64 subdomain
        ("k3x9m2p7q4v8z1w6n5b0c2f4h7j9l1r3t5y8a2d6e0g3i5k7m9p.t.evil.com", QTYPE_TXT),
        # dnscat2-like hex subdomain
        ("deadbeef0123456789abcdef89abcdef0123456789abcdef.c2.evil.com", QTYPE_A),
        # dnscat2 hex-encoded ASCII payload
        ("746573742d646e73636174322d7061796c6f6164.c2.evil.com", QTYPE_TXT),
        # DGA SLD
        ("qx7k9m2p4v8z1w6n.com", QTYPE_A),
        # Consonant-only DGA
        ("bcdfghjklmnpqrstvwxz.evil.com", QTYPE_A),
        # NULL tunneling query
        ("a1b2c3d4e5f60718293a.tun.evil.com", QTYPE_NULL),
        # VULN-029: 7-char label splitting tunneling bypass
        ("a1b2c3d.e4f5g6h.i7j8k9l.m0n1o2p.q3r4s5t.evil.com", QTYPE_A),
        ("a1b2c3d.e4f5g6h.i7j8k9l.m0n1o2p.q3r4s5t.evil.com", QTYPE_TXT),
    ]
    for domain, qtype in malicious_tunnels:
        m = analyze_domain_tunneling(domain, qtype)
        assert m.is_high_entropy is True, f"Missed high-entropy tunnel {domain}: {m}"
        assert m.is_tunneling_suspect is True

    # Ensure no raw string fields exist in TunnelingMetrics
    for field_val in dataclasses.asdict(analyze_domain_tunneling("k3x9m2p7q4v8z1w6n5b0c2f4.evil.com", QTYPE_TXT)).values():
        assert isinstance(field_val, (int, float, bool))

    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert consonant_ratio("bcdf") == 1.0
    assert digit_ratio("1234abcd") == 0.5


# ---------------------------------------------------------------------------
# 4. DNSIPCorrelator, TTL, LRU eviction, BPFMapUpdate & zero leakage tests
# ---------------------------------------------------------------------------

def test_correlator_dns_preceded_vs_raw_ip_and_asn_tiers() -> None:
    emitted: list[BPFMapUpdate] = []
    correlator = DNSIPCorrelator(
        ip_to_asn={"198.51.100.77": 49981},  # low_rep_bulletproof ASN
        on_bpf_update=emitted.append,
    )
    t0 = 1_000_000_000_000

    # 1. Legitimate trusted CDN/registry resolution
    pypi_pkt = build_dns_response("pypi.org", QTYPE_A, ["151.101.0.223"], ttl=60)
    upd = correlator.record_dns_response("vm-0001", pypi_pkt, t0)
    assert upd is not None
    assert upd.map_name == "vm_dns_resolved_ip_map"
    assert upd.asn_tier == ASNReputationTier.TRUSTED_CDN_REGISTRY
    assert len(upd.key_bytes) == 8
    assert len(upd.val_bytes) == 16
    assert len(emitted) == 1

    # Check DNS-preceded connection for vm-0001
    corr1 = correlator.check_connection("vm-0001", "151.101.0.223", t0 + 5_000_000_000)
    assert corr1 == ConnectionCorrelation(
        is_dns_preceded=True,
        asn_tier=ASNReputationTier.TRUSTED_CDN_REGISTRY,
    )

    # Check per-VM isolation: vm-0002 connecting to same IP without resolving it -> raw IP!
    corr2 = correlator.check_connection("vm-0002", "151.101.0.223", t0 + 5_000_000_000)
    assert corr2.is_dns_preceded is False

    # 2. Mining pool DNS resolution
    pool_pkt = build_dns_response("pool.supportxmr.com", QTYPE_A, ["203.0.113.55"], ttl=60)
    upd_pool = correlator.record_dns_response("vm-0001", pool_pkt, t0)
    assert upd_pool is not None
    assert upd_pool.asn_tier == ASNReputationTier.KNOWN_MINING_POOL
    corr_pool = correlator.check_connection("vm-0001", "203.0.113.55", t0 + 1_000_000_000)
    assert corr_pool.is_dns_preceded is True
    assert corr_pool.asn_tier == ASNReputationTier.KNOWN_MINING_POOL

    # 3. Direct-to-IP connection to bulletproof ASN (no prior DNS)
    corr_raw = correlator.check_connection("vm-0001", "198.51.100.77", t0 + 2_000_000_000)
    assert corr_raw.is_dns_preceded is False
    assert corr_raw.asn_tier == ASNReputationTier.LOW_REP_BULLETPROOF

    summary = correlator.window_summary("vm-0001", window_duration_s=10.0)
    assert summary["dns_query_rate"] == pytest.approx(0.2)
    assert summary["dns_nxdomain_ratio"] == pytest.approx(0.0)
    assert summary["dns_high_entropy_label_count"] == 0
    assert summary["dns_preceded_conn_ratio"] == pytest.approx(2.0 / 3.0)
    assert summary["raw_ip_conn_ratio"] == pytest.approx(1.0 / 3.0)
    assert summary["trusted_asn_cdn_ratio"] == pytest.approx(1.0 / 3.0)
    assert summary["dst_reputation_bad_ratio"] == pytest.approx(2.0 / 3.0)
    assert summary["dst_known_mining_pool_hits"] == 1


def test_correlator_ttl_expiration() -> None:
    correlator = DNSIPCorrelator()
    t0 = 10_000_000_000_000
    pkt = build_dns_response("api.github.com", QTYPE_A, ["140.82.113.6"], ttl=30)
    correlator.record_dns_response("vm-ttl", pkt, t0)

    # Just before and at exact expiration boundary (30s)
    assert correlator.check_connection("vm-ttl", "140.82.113.6", t0 + 29_999_000_000).is_dns_preceded is True
    assert correlator.check_connection("vm-ttl", "140.82.113.6", t0 + 30_000_000_000).is_dns_preceded is True
    assert correlator.cache_size("vm-ttl") == 1

    # 1ns after expiration -> miss and entry purged
    expired = correlator.check_connection("vm-ttl", "140.82.113.6", t0 + 30_000_000_001)
    assert expired.is_dns_preceded is False
    assert correlator.cache_size("vm-ttl") == 0

    # Huge spoofed TTL (0xFFFFFFFF = ~136 years) is clamped to max_ttl_s (default 3600s)
    spoofed_pkt = build_dns_response("api.github.com", QTYPE_A, ["140.82.113.7"], ttl=0xFFFFFFFF)
    upd = correlator.record_dns_response("vm-ttl", spoofed_pkt, t0)
    assert upd is not None
    assert upd.expires_ns == t0 + 3_600 * 1_000_000_000
    assert correlator.check_connection("vm-ttl", "140.82.113.7", t0 + 3_600 * 1_000_000_000).is_dns_preceded is True
    assert correlator.check_connection("vm-ttl", "140.82.113.7", t0 + 3_600 * 1_000_000_000 + 1).is_dns_preceded is False

    # u64 saturation guard: huge now_ns + ttl must not raise struct.error
    near_u64_max = (1 << 64) - 10
    upd_sat = correlator.record_dns_response("vm-ttl", spoofed_pkt, near_u64_max)
    assert upd_sat is not None
    assert upd_sat.expires_ns == 0xFFFFFFFFFFFFFFFF
    (packed_exp,) = struct.unpack("=Q", upd_sat.val_bytes[:8])
    assert packed_exp == 0xFFFFFFFFFFFFFFFF


def test_correlator_bounded_lru_eviction_and_isolation() -> None:
    correlator = DNSIPCorrelator(max_entries=5, max_entries_per_vm=3)
    t0 = 1_000_000_000

    # Insert 3 entries for vm-a: .1, .2, .3
    for i in (1, 2, 3):
        pkt = build_dns_response("pypi.org", QTYPE_A, [f"10.0.0.{i}"], ttl=300)
        correlator.record_dns_response("vm-a", pkt, t0 + i)

    # Touch .1 so .2 becomes the LRU entry for vm-a
    assert correlator.check_connection("vm-a", "10.0.0.1", t0 + 10).is_dns_preceded is True

    # Insert .4 -> should evict .2 (LRU), keeping .1, .3, .4
    pkt4 = build_dns_response("pypi.org", QTYPE_A, ["10.0.0.4"], ttl=300)
    correlator.record_dns_response("vm-a", pkt4, t0 + 20)

    assert correlator.cache_size("vm-a") == 3
    assert correlator.check_connection("vm-a", "10.0.0.2", t0 + 30).is_dns_preceded is False
    assert correlator.check_connection("vm-a", "10.0.0.1", t0 + 31).is_dns_preceded is True
    assert correlator.check_connection("vm-a", "10.0.0.3", t0 + 32).is_dns_preceded is True
    assert correlator.check_connection("vm-a", "10.0.0.4", t0 + 33).is_dns_preceded is True

    # Flood vm-b with 10 entries -> bounded by max_entries_per_vm=3 and global max_entries=5
    for i in range(10):
        pkt_b = build_dns_response("registry.npmjs.org", QTYPE_A, [f"172.16.0.{i}"], ttl=300)
        correlator.record_dns_response("vm-b", pkt_b, t0 + 100 + i)

    assert correlator.cache_size("vm-b") <= 3
    assert len(correlator) <= 5


def test_correlator_nxdomain_tunneling_and_zero_raw_domain_leakage() -> None:
    correlator = DNSIPCorrelator()
    t0 = 5_000_000_000_000

    tunnel_domain = "k3x9m2p7q4v8z1w6n5b0c2f4h7j9l1r3t5y8a2d6e0g3i5k7m9p.c2.secret-domain.invalid"
    # 2 NXDOMAIN tunneling queries, 1 TXT tunneling response (no IP), 1 resolved A tunneling response
    nx_pkt = build_dns_response(tunnel_domain, QTYPE_A, None, rcode=RCODE_NXDOMAIN)
    assert correlator.record_dns_response("vm-tun", nx_pkt, t0) is None
    assert correlator.record_dns_response("vm-tun", nx_pkt, t0 + 1_000_000) is None

    txt_pkt = build_dns_response(tunnel_domain, QTYPE_TXT, ["payload-response"], ttl=10)
    assert correlator.record_dns_response("vm-tun", txt_pkt, t0 + 2_000_000) is None

    a_pkt = build_dns_response("a1b2c3d4e5f60718293a4b5c6d7e8f90.tun.secret-domain.invalid", QTYPE_A, ["192.0.2.99"], ttl=60)
    upd = correlator.record_dns_response("vm-tun", a_pkt, t0 + 3_000_000)
    assert upd is not None

    summary = correlator.window_summary("vm-tun", window_duration_s=10.0)
    expected_keys = set(TELEMETRY_WINDOW_SCHEMA["properties"]["dns_reputation"]["required"])
    assert set(summary.keys()) == expected_keys
    assert summary["dns_query_rate"] == pytest.approx(0.4)
    assert summary["dns_nxdomain_ratio"] == pytest.approx(0.5)
    assert summary["dns_high_entropy_label_count"] == 4

    # Strictly zero strings or raw domains anywhere in window_summary() or BPFMapUpdate
    for k, v in summary.items():
        assert isinstance(v, (int, float)) and not isinstance(v, bool), f"Non-numeric field {k}={v!r}"
    assert "secret-domain" not in repr(summary)
    assert "secret-domain" not in repr(upd)

    # Validate inside a full TelemetryWindow + AntiJPDHSanitizer
    window = {
        "schema_version": "0.1.0",
        "envelope": {
            "vm_id": "vm-tun-01",
            "host_id": "host-01",
            "window_start_ms": 1000,
            "window_duration_ms": 10000,
            "capture_mode": "ebpf_sketch_poll",
        },
        "directional_flow": {
            "egress_pkts": 10,
            "ingress_pkts": 10,
            "egress_bytes": 1200,
            "ingress_bytes": 1400,
            "egress_pkt_len_median": 120.0,
            "egress_pkt_len_p90": 180.0,
            "egress_pkt_len_std": 20.0,
            "ingress_pkt_len_median": 140.0,
            "egress_iat_ms_median": 50.0,
            "egress_iat_ms_p10": 10.0,
            "egress_iat_ms_p90": 120.0,
            "egress_iat_cv": 0.4,
            "small_pkt_ratio_egress": 0.2,
            "bytes_out_in_ratio": 0.85,
            "pkts_out_in_ratio": 1.0,
            "periodicity_score": 0.7,
        },
        "fanout_scan": {
            "unique_dst_ips": 1,
            "unique_dst_subnets_24": 1,
            "unique_dst_asns": 1,
            "unique_dst_ports": 1,
            "unique_dst_ip_port_pairs": 1,
            "dst_port_entropy": 0.0,
            "syn_ack_ratio": 1.0,
            "rst_ratio": 0.0,
            "icmp_unreachable_ratio": 0.0,
            "failed_conn_ratio": 0.0,
            "new_flows_per_sec": 0.5,
            "active_tcp_udp_conns": 1,
            "max_dst_ip_bucket_level": 0.1,
            "leaky_bucket_overflows": 0,
        },
        "tls_profile": {
            "tls_flow_count": 0,
            "tls_nonstandard_port_ratio": 0.0,
            "tls_cipher_suite_mean": 0.0,
            "tls_ext_count_mean": 0.0,
            "tls_self_signed_ratio": 0.0,
            "tls_app_rec_len_median": 0.0,
            "tls_upstream_downstream_rec_ratio": 0.0,
            "tls_hdbscan_cluster_state": "none",
        },
        "dns_reputation": summary,
        "host_context": {
            "cgroup_cpu_util_mean": 0.15,
            "cgroup_mem_ratio": 0.25,
            "cpu_to_egress_kbps_ratio": 1.2,
            "interactive_io_ratio": 0.1,
            "active_long_lived_conns": 1,
        },
    }
    validate_window(window)
    sanitized = AntiJPDHSanitizer().sanitize(window)
    assert_zero_raw_guest_strings(sanitized)


def test_correlator_vm_id_to_u32_parity_and_monotonic_default() -> None:
    """Verify vm_dns_resolved_ip_map key uses reo.schema.vm_id_to_u32 and monotonic_ns default."""
    correlator = DNSIPCorrelator()
    pkt = build_dns_response("pypi.org", QTYPE_A, ["151.101.0.223"], ttl=60)

    for vm_id in ("0", "42", "vm-1001", "sandbox-alpha"):
        before_ns = time.monotonic_ns()
        upd = correlator.record_dns_response(vm_id, pkt)
        after_ns = time.monotonic_ns()
        assert upd is not None
        (packed_vm_u32,) = struct.unpack("=I", upd.key_bytes[:4])
        assert packed_vm_u32 == vm_id_to_u32(vm_id)
        assert before_ns + 60_000_000_000 <= upd.expires_ns <= after_ns + 60_000_000_000
        corr = correlator.check_connection(vm_id, "151.101.0.223")
        assert corr.is_dns_preceded is True
        assert corr.asn_tier == ASNReputationTier.TRUSTED_CDN_REGISTRY


def test_correlator_cname_forgery_and_unsolicited_answer_rejection() -> None:
    """VULN-027: Reject unsolicited A records and prevent CNAME upgrades to TRUSTED."""
    correlator = DNSIPCorrelator()
    t0 = 2_000_000_000_000

    # 1. CNAME reputation forgery: evil.com -> CNAME pypi.org -> A 198.51.100.200 (neutral IP)
    forged_pkt = build_dns_response(
        "evil.com",
        QTYPE_A,
        [
            ("evil.com", QTYPE_CNAME, 60, "pypi.org"),
            ("pypi.org", QTYPE_A, 60, "198.51.100.200"),
        ],
    )
    upd = correlator.record_dns_response("vm-forge", forged_pkt, t0)
    assert upd is not None
    assert upd.asn_tier == ASNReputationTier.NEUTRAL
    corr = correlator.check_connection("vm-forge", "198.51.100.200", t0 + 1_000_000)
    assert corr.is_dns_preceded is True
    assert corr.asn_tier == ASNReputationTier.NEUTRAL

    # 2. CNAME risk propagation: evil.com -> CNAME pool.supportxmr.com -> A 198.51.100.202
    risky_cname_pkt = build_dns_response(
        "evil.com",
        QTYPE_A,
        [
            ("evil.com", QTYPE_CNAME, 60, "pool.supportxmr.com"),
            ("pool.supportxmr.com", QTYPE_A, 60, "198.51.100.202"),
        ],
    )
    upd_risky = correlator.record_dns_response("vm-forge", risky_cname_pkt, t0)
    assert upd_risky is not None
    assert upd_risky.asn_tier == ASNReputationTier.KNOWN_MINING_POOL

    # 3. Unsolicited A record injection: query evil.com, answer is for unrelated pypi.org
    unsolicited_pkt = build_dns_response(
        "evil.com",
        QTYPE_A,
        [
            ("pypi.org", QTYPE_A, 60, "198.51.100.201"),
        ],
    )
    assert correlator.record_dns_response("vm-forge", unsolicited_pkt, t0) is None
    assert correlator.check_connection("vm-forge", "198.51.100.201", t0 + 1_000_000).is_dns_preceded is False


def test_correlator_vm_stats_bounded_lru_clear_vm_and_nan_clamp() -> None:
    """VULN-036: Bound _vm_stats with LRU, support clear_vm(), and reject NaN/Inf in _clamp01."""
    assert _clamp01(float("nan")) == 0.0
    assert _clamp01(float("inf")) == 0.0
    assert _clamp01(float("-inf")) == 0.0
    assert _clamp01(0.42) == pytest.approx(0.42)

    correlator = DNSIPCorrelator(max_vms=3)
    t0 = 1_000_000_000
    pkt = build_dns_response("pypi.org", QTYPE_A, ["151.101.0.223"], ttl=60)

    for vm_id in ("vm-1", "vm-2", "vm-3"):
        correlator.record_dns_response(vm_id, pkt, t0)

    # Touch vm-1 so vm-2 becomes LRU
    correlator.check_connection("vm-1", "151.101.0.223", t0 + 1_000)
    # Adding vm-4 evicts vm-2's stats, keeping _vm_stats bounded at max_vms=3
    correlator.record_dns_response("vm-4", pkt, t0 + 2_000)
    assert len(correlator._vm_stats) == 3
    assert "vm-2" not in correlator._vm_stats
    assert "vm-1" in correlator._vm_stats

    # window_summary with NaN duration stays finite
    summary_nan = correlator.window_summary("vm-1", window_duration_s=float("nan"))
    assert summary_nan["dns_query_rate"] > 0.0

    # clear_vm() purges both stats and cached DNS entries for that VM only
    correlator.clear_vm("vm-1")
    assert "vm-1" not in correlator._vm_stats
    assert correlator.cache_size("vm-1") == 0
    assert correlator.cache_size("vm-3") == 1
