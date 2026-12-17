"""RFC 1035 wire-format DNS packet parser and builder (pure Python stdlib).

Supports A (1), CNAME (5), NULL (10), TXT (16), AAAA (28), RCODEs including
NXDOMAIN (3), and DNS label compression pointers with strict bounds checking
and pointer-loop DoS protection.
"""

from __future__ import annotations

import ipaddress
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Sequence

DNS_HEADER_LEN = 12
DNS_MAX_LABEL_LEN = 63
DNS_MAX_NAME_LEN = 255
DNS_MAX_POINTER_JUMPS = 32
DNS_MAX_PACKET_LEN = 4096
DNS_MAX_QDCOUNT = 16
DNS_MAX_ANCOUNT = 64

QCLASS_IN = 1


class DNSRecordType(IntEnum):
    """Supported DNS RR / QTYPE codes."""

    A = 1
    CNAME = 5
    NULL = 10
    TXT = 16
    AAAA = 28


QTYPE_A = int(DNSRecordType.A)
QTYPE_CNAME = int(DNSRecordType.CNAME)
QTYPE_NULL = int(DNSRecordType.NULL)
QTYPE_TXT = int(DNSRecordType.TXT)
QTYPE_AAAA = int(DNSRecordType.AAAA)


class DNSRCode(IntEnum):
    """RFC 1035 DNS response codes."""

    NOERROR = 0
    FORMERR = 1
    SERVFAIL = 2
    NXDOMAIN = 3
    NOTIMP = 4
    REFUSED = 5


RCODE_NOERROR = int(DNSRCode.NOERROR)
RCODE_FORMERR = int(DNSRCode.FORMERR)
RCODE_SERVFAIL = int(DNSRCode.SERVFAIL)
RCODE_NXDOMAIN = int(DNSRCode.NXDOMAIN)
RCODE_NOTIMP = int(DNSRCode.NOTIMP)
RCODE_REFUSED = int(DNSRCode.REFUSED)


class DNSWireError(ValueError):
    """Raised on malformed, truncated, out-of-bounds, or cyclic DNS packets."""


@dataclass(frozen=True, slots=True)
class DNSQuestion:
    """Decoded RFC 1035 Question section entry."""

    qname: str
    qtype: int
    qclass: int = QCLASS_IN


@dataclass(frozen=True, slots=True)
class DNSAnswer:
    """Decoded RFC 1035 Resource Record entry."""

    name: str
    rtype: int
    rclass: int
    ttl: int
    rdata: bytes
    value: str | tuple[str, ...] | bytes | None = None

    @property
    def ip(self) -> str | None:
        """Return IP string when this record is A or AAAA, else None."""
        if self.rtype in (QTYPE_A, QTYPE_AAAA) and isinstance(self.value, str):
            return self.value
        return None

    @property
    def cname(self) -> str | None:
        """Return target domain when this record is CNAME, else None."""
        if self.rtype == QTYPE_CNAME and isinstance(self.value, str):
            return self.value
        return None

    @property
    def txt_strings(self) -> tuple[str, ...]:
        """Return decoded TXT character-strings when rtype is TXT."""
        if self.rtype == QTYPE_TXT and isinstance(self.value, tuple):
            return self.value
        return ()


@dataclass(frozen=True, slots=True)
class DNSQuery:
    """Decoded RFC 1035 DNS query packet."""

    txid: int
    flags: int
    opcode: int
    rd: bool
    questions: tuple[DNSQuestion, ...]

    @property
    def qname(self) -> str:
        return self.questions[0].qname if self.questions else ""

    @property
    def qtype(self) -> int:
        return self.questions[0].qtype if self.questions else 0


@dataclass(frozen=True, slots=True)
class DNSResponse:
    """Decoded RFC 1035 DNS response packet."""

    txid: int
    flags: int
    rcode: int
    questions: tuple[DNSQuestion, ...]
    answers: tuple[DNSAnswer, ...]
    authority_count: int = 0
    additional_count: int = 0
    aa: bool = False
    tc: bool = False
    rd: bool = False
    ra: bool = False

    @property
    def qname(self) -> str:
        return self.questions[0].qname if self.questions else ""

    @property
    def qtype(self) -> int:
        return self.questions[0].qtype if self.questions else 0

    @property
    def is_nxdomain(self) -> bool:
        return self.rcode == RCODE_NXDOMAIN

    @property
    def a_records(self) -> tuple[str, ...]:
        return tuple(
            ans.value
            for ans in self.answers
            if ans.rtype == QTYPE_A and isinstance(ans.value, str)
        )

    @property
    def aaaa_records(self) -> tuple[str, ...]:
        return tuple(
            ans.value
            for ans in self.answers
            if ans.rtype == QTYPE_AAAA and isinstance(ans.value, str)
        )

    @property
    def ip_records(self) -> tuple[str, ...]:
        return tuple(
            ans.value
            for ans in self.answers
            if ans.rtype in (QTYPE_A, QTYPE_AAAA) and isinstance(ans.value, str)
        )

    @property
    def cname_records(self) -> tuple[str, ...]:
        return tuple(
            ans.value
            for ans in self.answers
            if ans.rtype == QTYPE_CNAME and isinstance(ans.value, str)
        )

    @property
    def txt_records(self) -> tuple[tuple[str, ...], ...]:
        return tuple(
            ans.value
            for ans in self.answers
            if ans.rtype == QTYPE_TXT and isinstance(ans.value, tuple)
        )

    @property
    def min_ttl(self) -> int:
        if not self.answers:
            return 0
        return min(ans.ttl for ans in self.answers)


def _decode_name(
    packet: bytes,
    offset: int,
    *,
    max_jumps: int = DNS_MAX_POINTER_JUMPS,
    max_wire_len: int = DNS_MAX_NAME_LEN,
) -> tuple[str, int]:
    """Decode an RFC 1035 domain name with compression pointers and strict loop/bounds guards."""
    pkt_len = len(packet)
    if offset < 0 or offset >= pkt_len:
        raise DNSWireError(f"Domain name offset {offset} out of bounds (packet len={pkt_len})")

    labels: list[str] = []
    visited: set[int] = set()
    cur = offset
    next_offset: int | None = None
    jumps = 0
    wire_len = 0

    while True:
        if cur < 0 or cur >= pkt_len:
            raise DNSWireError(f"DNS name offset {cur} out of bounds (packet len={pkt_len})")
        if cur in visited:
            raise DNSWireError(f"DNS compression pointer loop detected at offset {cur}")
        visited.add(cur)

        length = packet[cur]
        tag = length & 0xC0

        if tag == 0xC0:
            # Compression pointer: 2 bytes, 14-bit offset into packet.
            if cur + 1 >= pkt_len:
                raise DNSWireError("Truncated DNS compression pointer")
            ptr = ((length & 0x3F) << 8) | packet[cur + 1]
            if ptr < DNS_HEADER_LEN or ptr >= pkt_len:
                raise DNSWireError(
                    f"DNS compression pointer target {ptr} out of valid body bounds [{DNS_HEADER_LEN}, {pkt_len})"
                )
            if ptr in visited:
                raise DNSWireError(f"DNS compression pointer loop detected targeting {ptr}")
            jumps += 1
            if jumps > max_jumps:
                raise DNSWireError(f"Exceeded maximum DNS compression pointer jumps ({max_jumps})")
            if next_offset is None:
                next_offset = cur + 2
            cur = ptr
            continue

        if tag != 0x00:
            # Bits 01 and 10 are reserved/invalid in standard RFC 1035 labels.
            raise DNSWireError(f"Invalid DNS label tag bits: 0x{length:02x} at offset {cur}")

        if length == 0:
            wire_len += 1
            if wire_len > max_wire_len:
                raise DNSWireError(f"DNS wire name exceeds {max_wire_len} bytes")
            if next_offset is None:
                next_offset = cur + 1
            break

        # Standard label (1..63 bytes)
        wire_len += 1 + length
        if wire_len >= max_wire_len:
            raise DNSWireError(f"DNS wire name exceeds {max_wire_len} bytes")
        end = cur + 1 + length
        if end > pkt_len:
            raise DNSWireError(f"Truncated DNS label at offset {cur} (need {end}, have {pkt_len})")

        raw_label = packet[cur + 1 : end]
        labels.append(raw_label.decode("utf-8", errors="replace"))
        cur = end

    assert next_offset is not None
    return ".".join(labels), next_offset


def _decode_rdata(
    packet: bytes,
    rdata_offset: int,
    rdlength: int,
    rtype: int,
) -> tuple[bytes, str | tuple[str, ...] | bytes | None]:
    """Decode RDATA for supported record types with exact length validation."""
    rdata_end = rdata_offset + rdlength
    if rdata_end > len(packet):
        raise DNSWireError(
            f"Truncated RDATA (need {rdata_end}, have {len(packet)})"
        )
    rdata = packet[rdata_offset:rdata_end]

    if rtype == QTYPE_A:
        if rdlength != 4:
            raise DNSWireError(f"Invalid A record RDLENGTH={rdlength} (expected 4)")
        return rdata, str(ipaddress.IPv4Address(rdata))

    if rtype == QTYPE_AAAA:
        if rdlength != 16:
            raise DNSWireError(f"Invalid AAAA record RDLENGTH={rdlength} (expected 16)")
        return rdata, ipaddress.IPv6Address(rdata).compressed

    if rtype == QTYPE_CNAME:
        if rdlength == 0:
            raise DNSWireError("Empty CNAME RDATA")
        cname, end_off = _decode_name(packet, rdata_offset)
        if end_off != rdata_end:
            raise DNSWireError(
                f"CNAME RDATA length mismatch (consumed {end_off - rdata_offset}, rdlength={rdlength})"
            )
        return rdata, cname

    if rtype == QTYPE_TXT:
        pos = rdata_offset
        chunks: list[str] = []
        while pos < rdata_end:
            slen = packet[pos]
            pos += 1
            if pos + slen > rdata_end:
                raise DNSWireError("Truncated TXT character-string within RDATA")
            chunks.append(packet[pos : pos + slen].decode("utf-8", errors="replace"))
            pos += slen
        return rdata, tuple(chunks)

    if rtype == QTYPE_NULL:
        return rdata, rdata

    return rdata, rdata


def _parse_header(packet: bytes) -> tuple[int, int, int, int, int, int]:
    if not isinstance(packet, (bytes, bytearray, memoryview)):
        raise TypeError("packet must be bytes-like")
    if len(packet) > DNS_MAX_PACKET_LEN:
        raise DNSWireError(
            f"DNS packet size {len(packet)} exceeds maximum {DNS_MAX_PACKET_LEN} bytes"
        )
    if len(packet) < DNS_HEADER_LEN:
        raise DNSWireError(f"Packet too short for DNS header: {len(packet)} < {DNS_HEADER_LEN}")
    txid, flags, qdcount, ancount, nscount, arcount = struct.unpack("!HHHHHH", packet[:DNS_HEADER_LEN])
    if qdcount > DNS_MAX_QDCOUNT:
        raise DNSWireError(f"DNS QDCOUNT {qdcount} exceeds maximum {DNS_MAX_QDCOUNT}")
    if ancount > DNS_MAX_ANCOUNT:
        raise DNSWireError(f"DNS ANCOUNT {ancount} exceeds maximum {DNS_MAX_ANCOUNT}")
    return txid, flags, qdcount, ancount, nscount, arcount


def _parse_questions(packet: bytes, offset: int, qdcount: int) -> tuple[tuple[DNSQuestion, ...], int]:
    pkt_len = len(packet)
    questions: list[DNSQuestion] = []
    cur = offset
    for _ in range(qdcount):
        if cur >= pkt_len:
            raise DNSWireError("Truncated DNS question section")
        qname, cur = _decode_name(packet, cur)
        if cur + 4 > pkt_len:
            raise DNSWireError("Truncated DNS question QTYPE/QCLASS")
        qtype, qclass = struct.unpack("!HH", packet[cur : cur + 4])
        cur += 4
        questions.append(DNSQuestion(qname=qname, qtype=qtype, qclass=qclass))
    return tuple(questions), cur


def parse_dns_query(packet: bytes) -> DNSQuery:
    """Parse an RFC 1035 wire-format DNS query packet."""
    raw = bytes(packet)
    txid, flags, qdcount, ancount, nscount, arcount = _parse_header(raw)
    if (flags >> 15) & 1 != 0:
        raise DNSWireError("Expected DNS query (QR=0), got response (QR=1)")
    if qdcount == 0:
        raise DNSWireError("DNS query must have QDCOUNT >= 1")
    # Sanity bound against bogus header counts on truncated payloads
    if len(raw) < DNS_HEADER_LEN + qdcount * 5:
        raise DNSWireError("Packet too short for declared QDCOUNT")

    questions, _ = _parse_questions(raw, DNS_HEADER_LEN, qdcount)
    opcode = (flags >> 11) & 0x0F
    rd = bool((flags >> 8) & 1)
    return DNSQuery(
        txid=txid,
        flags=flags,
        opcode=opcode,
        rd=rd,
        questions=questions,
    )


def parse_dns_response(packet: bytes) -> DNSResponse:
    """Parse an RFC 1035 wire-format DNS response packet."""
    raw = bytes(packet)
    txid, flags, qdcount, ancount, nscount, arcount = _parse_header(raw)
    if (flags >> 15) & 1 != 1:
        raise DNSWireError("Expected DNS response (QR=1), got query (QR=0)")

    pkt_len = len(raw)
    if pkt_len < DNS_HEADER_LEN + qdcount * 5 + ancount * 11:
        raise DNSWireError("Packet too short for declared QDCOUNT/ANCOUNT")

    questions, cur = _parse_questions(raw, DNS_HEADER_LEN, qdcount)

    answers: list[DNSAnswer] = []
    for _ in range(ancount):
        if cur >= pkt_len:
            raise DNSWireError("Truncated DNS answer section")
        name, cur = _decode_name(raw, cur)
        if cur + 10 > pkt_len:
            raise DNSWireError("Truncated DNS answer fixed RR header")
        rtype, rclass, ttl, rdlength = struct.unpack("!HHIH", raw[cur : cur + 10])
        cur += 10
        rdata, decoded_val = _decode_rdata(raw, cur, rdlength, rtype)
        cur += rdlength
        answers.append(
            DNSAnswer(
                name=name,
                rtype=rtype,
                rclass=rclass,
                ttl=ttl,
                rdata=rdata,
                value=decoded_val,
            )
        )

    aa = bool((flags >> 10) & 1)
    tc = bool((flags >> 9) & 1)
    rd = bool((flags >> 8) & 1)
    ra = bool((flags >> 7) & 1)
    rcode = flags & 0x0F

    return DNSResponse(
        txid=txid,
        flags=flags,
        rcode=rcode,
        questions=questions,
        answers=tuple(answers),
        authority_count=nscount,
        additional_count=arcount,
        aa=aa,
        tc=tc,
        rd=rd,
        ra=ra,
    )


def encode_name(name: str) -> bytes:
    """Encode a domain name into RFC 1035 uncompressed length-prefixed labels."""
    stripped = name.strip(".")
    if not stripped:
        return b"\x00"
    out = bytearray()
    for label in stripped.split("."):
        encoded = label.encode("utf-8")
        if len(encoded) == 0 or len(encoded) > DNS_MAX_LABEL_LEN:
            raise DNSWireError(f"Invalid label length {len(encoded)} in {name!r}")
        out.append(len(encoded))
        out.extend(encoded)
    out.append(0)
    if len(out) > DNS_MAX_NAME_LEN:
        raise DNSWireError(f"Encoded wire name exceeds {DNS_MAX_NAME_LEN} bytes")
    return bytes(out)


def build_dns_query(
    qname: str,
    qtype: int = QTYPE_A,
    *,
    txid: int = 0x1234,
    rd: bool = True,
    qclass: int = QCLASS_IN,
) -> bytes:
    """Build an RFC 1035 wire-format DNS query packet."""
    flags = 0x0100 if rd else 0x0000
    header = struct.pack("!HHHHHH", txid & 0xFFFF, flags, 1, 0, 0, 0)
    question = encode_name(qname) + struct.pack("!HH", qtype & 0xFFFF, qclass & 0xFFFF)
    return header + question


def _encode_txt_rdata(value: str | bytes | Sequence[str | bytes]) -> bytes:
    if isinstance(value, (str, bytes)):
        items: list[str | bytes] = [value]
    else:
        items = list(value)
    out = bytearray()
    for item in items:
        raw = item.encode("utf-8") if isinstance(item, str) else bytes(item)
        # Split into <=255 byte RFC 1035 character-strings if needed
        if len(raw) == 0:
            out.append(0)
        else:
            for idx in range(0, len(raw), 255):
                chunk = raw[idx : idx + 255]
                out.append(len(chunk))
                out.extend(chunk)
    return bytes(out)


def _encode_rdata(rtype: int, value: Any) -> bytes:
    if rtype == QTYPE_A:
        if isinstance(value, bytes) and len(value) == 4:
            return value
        return ipaddress.IPv4Address(str(value)).packed
    if rtype == QTYPE_AAAA:
        if isinstance(value, bytes) and len(value) == 16:
            return value
        return ipaddress.IPv6Address(str(value)).packed
    if rtype == QTYPE_CNAME:
        return encode_name(str(value))
    if rtype == QTYPE_TXT:
        return _encode_txt_rdata(value)
    if rtype == QTYPE_NULL:
        return value.encode("utf-8") if isinstance(value, str) else bytes(value)
    return value.encode("utf-8") if isinstance(value, str) else bytes(value)


def build_dns_response(
    qname: str,
    qtype: int = QTYPE_A,
    answers: Sequence[Any] | None = None,
    *,
    txid: int = 0x1234,
    rcode: int = RCODE_NOERROR,
    ttl: int = 60,
    compress: bool = True,
    rd: bool = True,
    ra: bool = True,
    aa: bool = False,
    qclass: int = QCLASS_IN,
) -> bytes:
    """Build an RFC 1035 wire-format DNS response packet for testing and simulation.

    Each element in ``answers`` may be:
    - A plain value (IP string, CNAME string, TXT string/tuple, or bytes for NULL)
      using the question's ``qname``, ``qtype``, and ``ttl``.
    - A ``DNSAnswer`` instance.
    - A 4-tuple ``(name, rtype, ttl, value)`` or 3-tuple ``(rtype, ttl, value)``.
    """
    ans_list = list(answers) if answers is not None else []
    flags = 0x8000  # QR = 1
    if aa:
        flags |= 0x0400
    if rd:
        flags |= 0x0100
    if ra:
        flags |= 0x0080
    flags |= rcode & 0x0F

    header = struct.pack("!HHHHHH", txid & 0xFFFF, flags, 1, len(ans_list), 0, 0)
    question = encode_name(qname) + struct.pack("!HH", qtype & 0xFFFF, qclass & 0xFFFF)

    body = bytearray(header)
    body.extend(question)

    qname_norm = qname.strip(".")
    for item in ans_list:
        if isinstance(item, DNSAnswer):
            rr_name = item.name
            rr_type = item.rtype
            rr_class = item.rclass
            rr_ttl = item.ttl
            rdata = item.rdata
        elif isinstance(item, tuple) and len(item) == 4:
            rr_name, rr_type, rr_ttl, val = item
            rr_class = qclass
            rdata = _encode_rdata(int(rr_type), val)
        elif isinstance(item, tuple) and len(item) == 3:
            rr_type, rr_ttl, val = item
            rr_name = qname_norm
            rr_class = qclass
            rdata = _encode_rdata(int(rr_type), val)
        else:
            rr_name = qname_norm
            rr_type = qtype
            rr_class = qclass
            rr_ttl = ttl
            rdata = _encode_rdata(qtype, item)

        if compress and rr_name.strip(".").lower() == qname_norm.lower():
            # Question QNAME always starts immediately after the 12-byte header (0x0C).
            body.extend(b"\xc0\x0c")
        else:
            body.extend(encode_name(rr_name))

        body.extend(
            struct.pack(
                "!HHIH",
                int(rr_type) & 0xFFFF,
                int(rr_class) & 0xFFFF,
                int(rr_ttl) & 0xFFFFFFFF,
                len(rdata) & 0xFFFF,
            )
        )
        body.extend(rdata)

    return bytes(body)
