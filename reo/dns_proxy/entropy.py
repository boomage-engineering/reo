"""Subdomain Shannon entropy and DNS tunneling detector (pure Python stdlib).

Computes label-level Shannon entropy, consonant ratio, digit ratio, label lengths,
and TXT/NULL tunneling indicators while ensuring zero raw domain strings are ever
stored or emitted in downstream telemetry structs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from reo.dns_proxy.wire import QTYPE_NULL, QTYPE_TXT

_VOWELS: frozenset[str] = frozenset("aeiouAEIOU")
_TUNNELING_QTYPES: frozenset[int] = frozenset({QTYPE_NULL, QTYPE_TXT})


@dataclass(frozen=True, slots=True)
class TunnelingMetrics:
    """Sanitized numeric/boolean DNS tunneling telemetry (zero raw domain strings)."""

    max_label_entropy: float
    mean_label_entropy: float
    subdomain_entropy: float
    max_label_length: int
    total_subdomain_length: int
    subdomain_depth: int
    total_qname_length: int
    consonant_ratio: float
    digit_ratio: float
    is_high_entropy: bool
    is_tunneling_qtype: bool
    is_tunneling_suspect: bool


def shannon_entropy(label: str) -> float:
    """Compute Shannon entropy H(label) in bits per character."""
    n = len(label)
    if n <= 1:
        return 0.0
    counts: dict[str, int] = {}
    for ch in label:
        counts[ch] = counts.get(ch, 0) + 1
    inv_n = 1.0 / n
    entropy = 0.0
    for cnt in counts.values():
        p = cnt * inv_n
        entropy -= p * math.log2(p)
    return float(entropy)


def consonant_ratio(label: str) -> float:
    """Fraction of ASCII consonant characters in ``label``."""
    n = len(label)
    if n == 0:
        return 0.0
    consonants = sum(1 for ch in label if ch.isascii() and ch.isalpha() and ch not in _VOWELS)
    return float(consonants / n)


def digit_ratio(label: str) -> float:
    """Fraction of ASCII digit characters in ``label``."""
    n = len(label)
    if n == 0:
        return 0.0
    digits = sum(1 for ch in label if ch.isascii() and ch.isdigit())
    return float(digits / n)


def analyze_domain_tunneling(qname: str, qtype: int = 1) -> TunnelingMetrics:
    """Analyze a queried domain name and QTYPE for DGA / DNS tunneling indicators.

    Inspects non-TLD labels (subdomains + second-level domain) so both DGA domains
    (e.g., ``qx7k9m2p4v8z1w6n.com``) and subdomain tunnels (e.g., ``<base32>.evil.com``)
    are detected without false-triggering on legitimate CDNs/registries.

    Returns ``TunnelingMetrics`` containing strictly numeric counts and boolean flags.
    """
    cleaned = qname.strip().strip(".")
    labels = [lbl for lbl in cleaned.split(".") if lbl]
    total_len = len(cleaned)
    subdomain_depth = max(0, len(labels) - 2)
    is_tunneling_qtype = int(qtype) in _TUNNELING_QTYPES

    # Exclude only the final TLD label when multiple labels exist.
    inspected = labels[:-1] if len(labels) > 1 else labels

    if not inspected:
        return TunnelingMetrics(
            max_label_entropy=0.0,
            mean_label_entropy=0.0,
            subdomain_entropy=0.0,
            max_label_length=0,
            total_subdomain_length=0,
            subdomain_depth=subdomain_depth,
            total_qname_length=total_len,
            consonant_ratio=0.0,
            digit_ratio=0.0,
            is_high_entropy=False,
            is_tunneling_qtype=is_tunneling_qtype,
            is_tunneling_suspect=(int(qtype) == QTYPE_NULL),
        )

    entropies = [shannon_entropy(lbl) for lbl in inspected]
    lengths = [len(lbl) for lbl in inspected]
    cons_ratios = [consonant_ratio(lbl) for lbl in inspected]
    dig_ratios = [digit_ratio(lbl) for lbl in inspected]

    max_entropy = max(entropies)
    mean_entropy = sum(entropies) / len(entropies)
    max_len = max(lengths)
    max_cons = max(cons_ratios)
    max_dig = max(dig_ratios)

    # Aggregate subdomain check (labels excluding eTLD+1) to defeat short-label splitting.
    subdomain_labels = labels[:-2] if len(labels) > 2 else []
    concat_sub = "".join(subdomain_labels)
    total_sub_len = len(concat_sub)
    sub_entropy = shannon_entropy(concat_sub)
    sub_cons = consonant_ratio(concat_sub)
    sub_dig = digit_ratio(concat_sub)

    # Evaluate per-label high-entropy / encoding-payload triggers so one benign label
    # cannot mask an encoded subdomain label (or vice versa).
    is_high_entropy = False
    for lbl_ent, lbl_len, lbl_cons, lbl_dig in zip(entropies, lengths, cons_ratios, dig_ratios):
        if lbl_ent >= 3.85 and lbl_len >= 8:
            is_high_entropy = True
            break
        if lbl_ent >= 3.55 and lbl_len >= 12 and (lbl_dig >= 0.25 or lbl_cons >= 0.72):
            is_high_entropy = True
            break
        if lbl_len >= 24 and lbl_ent >= 3.20 and (lbl_dig >= 0.35 or lbl_cons >= 0.72):
            is_high_entropy = True
            break
        if lbl_len >= 36 and lbl_ent >= 3.50:
            is_high_entropy = True
            break

    # Aggregate subdomain triggers against 7-char or short-label payload splitting.
    if not is_high_entropy and total_sub_len > 0:
        if total_sub_len >= 32 and sub_entropy >= 3.40:
            is_high_entropy = True
        elif subdomain_depth >= 5 and total_sub_len >= 20 and sub_entropy >= 3.20:
            is_high_entropy = True
        elif total_sub_len >= 24 and sub_entropy >= 3.20 and (sub_dig >= 0.30 or sub_cons >= 0.72):
            is_high_entropy = True

    is_tunneling_suspect = bool(
        is_high_entropy
        or int(qtype) == QTYPE_NULL
        or (is_tunneling_qtype and (max_len >= 16 or total_sub_len >= 16 or max_entropy >= 3.20))
    )

    return TunnelingMetrics(
        max_label_entropy=float(max_entropy),
        mean_label_entropy=float(mean_entropy),
        subdomain_entropy=float(sub_entropy),
        max_label_length=int(max_len),
        total_subdomain_length=int(total_sub_len),
        subdomain_depth=int(subdomain_depth),
        total_qname_length=int(total_len),
        consonant_ratio=float(max(max_cons, sub_cons)),
        digit_ratio=float(max(max_dig, sub_dig)),
        is_high_entropy=is_high_entropy,
        is_tunneling_qtype=is_tunneling_qtype,
        is_tunneling_suspect=is_tunneling_suspect,
    )
