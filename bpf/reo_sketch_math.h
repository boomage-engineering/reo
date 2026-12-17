/* SPDX-License-Identifier: Apache-2.0 */
#ifndef REO_SKETCH_MATH_H
#define REO_SKETCH_MATH_H

/*
 * Shared pure-C inline sketch math and 4-band policy helpers.
 * Included by both eBPF kernel programs (reo_xdp.bpf.c / reo_tc_egress.bpf.c)
 * and host C unit tests (test_sketch_math.c).
 *
 * Design invariants:
 * - Zero dynamic allocation, zero floating point, zero external libcalls.
 * - Strictly bounded loops (<= 32 iterations) for BPF verifier safety.
 * - Minimal stack footprint (operates in-place on map value pointers).
 */

#include <linux/if_ether.h>
#include <linux/in.h>
#include <linux/ip.h>
#include <linux/tcp.h>
#include <linux/udp.h>

#include "reo_common.h"

#define REO_INLINE static inline __attribute__((always_inline))

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define reo_htons(x) ((__u16)__builtin_bswap16((__u16)(x)))
#define reo_ntohs(x) ((__u16)__builtin_bswap16((__u16)(x)))
#else
#define reo_htons(x) ((__u16)(x))
#define reo_ntohs(x) ((__u16)(x))
#endif

#ifndef ETH_P_8021AD
#define ETH_P_8021AD 0x88A8
#endif

#ifndef ETH_P_ARP
#define ETH_P_ARP 0x0806
#endif

#ifndef REO_ICMP_DEST_UNREACH
#define REO_ICMP_DEST_UNREACH 3U
#endif

/* Minimal ICMP header avoids <linux/icmp.h> -> <sys/socket.h> glibc stub dependency under -target bpf. */
struct reo_icmphdr {
    __u8    type;
    __u8    code;
    __sum16 checksum;
    __u32   un;
};

struct reo_vlan_hdr {
    __be16 h_vlan_TCI;
    __be16 h_vlan_encapsulated_proto;
};

enum reo_parse_status {
    REO_PARSE_OK_IP4        = 0,
    REO_PARSE_ARP           = 1,
    REO_PARSE_NON_IP4       = 2, /* IPv6, QinQ double-VLAN, unknown ethertype */
    REO_PARSE_MALFORMED     = 3, /* truncated eth/vlan/ip/l4 or bad ihl */
    REO_PARSE_FRAGMENT      = 4  /* non-initial IPv4 fragment (frag_off & 0x1FFF != 0) */
};

struct reo_parsed_pkt {
    __be32 src_ip;
    __be32 dst_ip;
    __u16  src_port;
    __u16  dst_port;
    __u8   proto;
    __u8   tcp_flags;
    __u8   is_new_syn;
    __u8   is_icmp_unreach;
};

/* Maximum IAT clamped to 10s (10,000,000 us) so (diff * diff) never overflows __u64. */
#define REO_IAT_MAX_US       10000000ULL
/* EWMA decay tick = 2^28 ns (~268.435 ms). With 3/4 decay/tick, steady-state EWMA ~ bytes/sec. */
#define REO_DECAY_TICK_SHIFT 28
#define REO_MAX_DECAY_TICKS  20U

/*
 * Linear Counting lookup table for m=64 HLL registers:
 * round(64 * ln(64 / V)) for V in [0..64], used when raw E <= 2.5*m and V > 0.
 */
static const __u16 reo_hll_lc64_table[65] = {
    266, 266, 222, 196, 177, 163, 151, 142,
    133, 126, 119, 113, 107, 102,  97,  93,
     89,  85,  81,  78,  74,  71,  68,  65,
     63,  60,  58,  55,  53,  50,  48,  46,
     44,  42,  40,  39,  37,  35,  33,  32,
     30,  28,  27,  25,  24,  22,  21,  20,
     18,  17,  16,  14,  13,  12,  11,  10,
      9,   7,   6,   5,   4,   3,   2,   1,
      0
};

/* SplitMix64 hash over (dst_ip, dst_port) -> uniform 64-bit hash. */
REO_INLINE __u64
reo_hash_ip_port(__be32 dst_ip, __u16 dst_port)
{
    __u64 x = ((__u64)dst_ip) | (((__u64)dst_port) << 32);
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return x;
}

/*
 * Update 64 x 4-bit HLL registers packed in 32 bytes with (dst_ip, dst_port).
 * Zero loops, zero libcalls (avoiding __clzdi2).
 */
REO_INLINE void
reo_hll_update(__u8 hll[REO_HLL_REG_BYTES], __be32 dst_ip, __u16 dst_port)
{
    __u64 h = reo_hash_ip_port(dst_ip, dst_port);
    __u32 reg_idx = (__u32)(h & 63ULL);
    __u32 byte_idx = (reg_idx >> 1) & 31U;
    __u32 v = (__u32)(h >> 6);
    __u8 rho = 1;

    if ((v & 0x3FFFU) == 0U) {
        rho = 15;
    } else {
        if ((v & 0x00FFU) == 0U) { rho += 8; v >>= 8; }
        if ((v & 0x000FU) == 0U) { rho += 4; v >>= 4; }
        if ((v & 0x0003U) == 0U) { rho += 2; v >>= 2; }
        if ((v & 0x0001U) == 0U) { rho += 1; }
    }

    __u8 packed = hll[byte_idx];
    if (reg_idx & 1U) {
        __u8 cur = (packed >> 4) & 0x0FU;
        if (rho > cur) {
            hll[byte_idx] = (packed & 0x0FU) | ((__u8)(rho << 4));
        }
    } else {
        __u8 cur = packed & 0x0FU;
        if (rho > cur) {
            hll[byte_idx] = (packed & 0xF0U) | (rho & 0x0FU);
        }
    }
}

/*
 * Fixed-point HyperLogLog cardinality estimate for 64 x 4-bit registers.
 * Uses Q20 reciprocal sum and Linear Counting for small cardinalities.
 */
REO_INLINE __u32
reo_hll_estimate(const __u8 hll[REO_HLL_REG_BYTES])
{
    __u64 sum_inv = 0;
    __u32 zeros = 0;

    for (__u32 i = 0; i < REO_HLL_REG_BYTES; i++) {
        __u8 packed = hll[i];
        __u8 lo = packed & 0x0FU;
        __u8 hi = (packed >> 4) & 0x0FU;

        if (lo == 0U)
            zeros++;
        sum_inv += (1ULL << 20) >> lo;

        if (hi == 0U)
            zeros++;
        sum_inv += (1ULL << 20) >> hi;
    }

    if (sum_inv == 0ULL)
        return 0U;

    /* alpha_64 * 64^2 = 0.70933 * 4096 = 2905.4 -> 2905 */
    __u64 est = (2905ULL * (1ULL << 20) + (sum_inv >> 1)) / sum_inv;

    /* Small-range Linear Counting correction when est <= 2.5 * 64 = 160 */
    if (est <= 160ULL && zeros > 0U && zeros <= 64U) {
        return (__u32)reo_hll_lc64_table[zeros];
    }

    return (__u32)est;
}

/* Decay a fixed-point EWMA value by (3/4)^ticks with bounded loop. */
REO_INLINE __u64
reo_ewma_decay_val(__u64 val, __u32 ticks)
{
    if (val == 0ULL || ticks == 0U)
        return val;
    if (ticks >= REO_MAX_DECAY_TICKS)
        return 0ULL;

    for (__u32 i = 0; i < REO_MAX_DECAY_TICKS; i++) {
        if (i < ticks)
            val -= (val >> 2);
    }
    return val;
}

/* Update running IAT mean and variance (microseconds, EWMA alpha = 1/8). */
REO_INLINE void
reo_iat_update(struct vm_sketch *s, __u64 elapsed_ns)
{
    __u64 iat_us = elapsed_ns / 1000ULL;
    if (iat_us > REO_IAT_MAX_US)
        iat_us = REO_IAT_MAX_US;

    if (s->iat_mean_us_ewma == 0ULL && s->iat_var_us_ewma == 0ULL) {
        s->iat_mean_us_ewma = iat_us;
        s->iat_var_us_ewma = 0ULL;
        return;
    }

    __u64 prev_mean = s->iat_mean_us_ewma;
    __u64 diff = (iat_us >= prev_mean) ? (iat_us - prev_mean) : (prev_mean - iat_us);
    __u64 sq_diff = diff * diff;

    s->iat_mean_us_ewma = (prev_mean * 7ULL + iat_us + 4ULL) >> 3;
    s->iat_var_us_ewma = (s->iat_var_us_ewma * 7ULL + sq_diff + 4ULL) >> 3;
}

/*
 * Compute elapsed decay ticks (2^28 ns each) and advance *last_decay_ns_ptr.
 * Shared by both per-CPU sketch EWMA decay and global vm_enforce_state decay.
 * Returns clamped tick count in [0, REO_MAX_DECAY_TICKS].
 */
REO_INLINE __u32
reo_advance_decay_ticks(__u64 *last_decay_ns_ptr, __u64 now_ns)
{
    __u64 last = *last_decay_ns_ptr;
    if (last == 0ULL) {
        *last_decay_ns_ptr = now_ns;
        return 0U;
    }
    if (now_ns <= last)
        return 0U;

    __u64 elapsed_ns = now_ns - last;
    __u64 ticks64 = elapsed_ns >> REO_DECAY_TICK_SHIFT;
    if (ticks64 == 0ULL)
        return 0U;

    __u32 ticks = (ticks64 >= (__u64)REO_MAX_DECAY_TICKS)
                      ? REO_MAX_DECAY_TICKS
                      : (__u32)ticks64;

    if (ticks >= REO_MAX_DECAY_TICKS)
        *last_decay_ns_ptr = now_ns;
    else
        *last_decay_ns_ptr = last + (ticks64 << REO_DECAY_TICK_SHIFT);

    return ticks;
}

/*
 * Advance EWMA decay clock cleanly by tick boundaries using last_decay_ns.
 * Works accurately even under > 3.7 pps continuous packet streams.
 */
REO_INLINE void
reo_sketch_maybe_decay(struct vm_sketch *s, __u64 now_ns)
{
    __u32 ticks = reo_advance_decay_ticks(&s->last_decay_ns, now_ns);
    if (ticks == 0U)
        return;

    s->egress_bytes_ewma = reo_ewma_decay_val(s->egress_bytes_ewma, ticks);
    s->ingress_bytes_ewma = reo_ewma_decay_val(s->ingress_bytes_ewma, ticks);
    s->egress_pkts_ewma = reo_ewma_decay_val(s->egress_pkts_ewma, ticks);
    s->ingress_pkts_ewma = reo_ewma_decay_val(s->ingress_pkts_ewma, ticks);
    s->small_egress_pkts_ewma =
        reo_ewma_decay_val(s->small_egress_pkts_ewma, ticks);
}

/* Decay global cross-CPU enforcement state (passed_bytes_ewma & udp_dst_ewma). */
REO_INLINE void
reo_enforce_maybe_decay(struct vm_enforce_state *enf, __u64 now_ns)
{
    if (!enf)
        return;
    __u32 ticks = reo_advance_decay_ticks(&enf->last_decay_ns, now_ns);
    if (ticks == 0U)
        return;

    enf->passed_bytes_ewma = reo_ewma_decay_val(enf->passed_bytes_ewma, ticks);
    enf->udp_dst_ewma =
        (__u32)reo_ewma_decay_val((__u64)enf->udp_dst_ewma, ticks);
}

/*
 * O(1) per-packet update of struct vm_sketch (in-place on map value).
 * NOTE: active_tcp_udp_conns increment for new flows happens ONLY after
 * policy passes (via reo_sketch_confirm_egress_pass) to avoid drop leaks.
 */
REO_INLINE void
reo_sketch_record_pkt(struct vm_sketch *s,
                      __u64 now_ns,
                      __u32 pkt_len,
                      __be32 dst_ip,
                      __u16 dst_port,
                      __u8 proto,
                      __u8 tcp_flags,
                      __u8 is_egress,
                      __u8 is_dns_preceded,
                      __u8 is_icmp_unreach)
{
    if (s->last_pkt_ns != 0ULL && now_ns > s->last_pkt_ns)
        reo_iat_update(s, now_ns - s->last_pkt_ns);

    if (now_ns >= s->last_pkt_ns)
        s->last_pkt_ns = now_ns;

    reo_sketch_maybe_decay(s, now_ns);

    if (is_icmp_unreach)
        s->icmp_unreach_cnt += 1U;

    if (is_egress) {
        s->egress_bytes_ewma += ((__u64)pkt_len) << REO_EWMA_FP_SHIFT;
        s->egress_pkts_ewma += (1ULL << REO_EWMA_FP_SHIFT);
        if (pkt_len < 100U)
            s->small_egress_pkts_ewma += (1ULL << REO_EWMA_FP_SHIFT);

        reo_hll_update(s->hll_dst_ip_port, dst_ip, dst_port);

        if (proto == 6U) {
            /*
             * Ignore spoofed SYN|FIN (0x03) or SYN|RST (0x06) combinations.
             * Pure SYN: (tcp_flags & 0x17U) == 0x02U (SYN=1, ACK/RST/FIN=0).
             */
            if ((tcp_flags & 0x17U) == 0x02U) {
                s->syn_cnt += 1U;
                if (dst_port != 53U) {
                    if (is_dns_preceded)
                        s->dns_preceded_conns += 1U;
                    else
                        s->raw_ip_conns += 1U;
                }
            } else if ((tcp_flags & 0x12U) == 0x12U) {
                s->syn_ack_cnt += 1U;
            }
            if ((tcp_flags & 0x06U) == 0x04U) {
                s->rst_cnt += 1U;
                if (s->active_tcp_udp_conns > 0U)
                    s->active_tcp_udp_conns -= 1U;
            } else if ((tcp_flags & 0x03U) == 0x01U) {
                if (s->active_tcp_udp_conns > 0U)
                    s->active_tcp_udp_conns -= 1U;
            }
        } else if (proto == 17U) {
            if (dst_port != 53U) {
                if (is_dns_preceded)
                    s->dns_preceded_conns += 1U;
                else
                    s->raw_ip_conns += 1U;
            }
        }
    } else {
        s->ingress_bytes_ewma += ((__u64)pkt_len) << REO_EWMA_FP_SHIFT;
        s->ingress_pkts_ewma += (1ULL << REO_EWMA_FP_SHIFT);
        if (proto == 6U) {
            if ((tcp_flags & 0x12U) == 0x12U)
                s->syn_ack_cnt += 1U;
            if ((tcp_flags & 0x06U) == 0x04U) {
                s->rst_cnt += 1U;
                if (s->active_tcp_udp_conns > 0U)
                    s->active_tcp_udp_conns -= 1U;
            } else if ((tcp_flags & 0x03U) == 0x01U) {
                if (s->active_tcp_udp_conns > 0U)
                    s->active_tcp_udp_conns -= 1U;
            }
        }
    }
}

/* Increment active_tcp_udp_conns in per-CPU sketch only after policy passes. */
REO_INLINE void
reo_sketch_confirm_egress_pass(struct vm_sketch *s, __u8 is_new_flow)
{
    if (s && is_new_flow)
        s->active_tcp_udp_conns += 1U;
}

/*
 * Charge global cross-CPU enforcement state ONLY after REO_ACT_PASS so dropped
 * packets/retransmits cannot cause self-throttle lockout (VULN-034, VULN-035).
 */
REO_INLINE void
reo_enforce_confirm_pass(struct vm_enforce_state *enf,
                         __u32 pkt_len,
                         __u8 is_new_tcp_syn,
                         __u8 is_new_udp_dst)
{
    if (!enf)
        return;

    __sync_fetch_and_add(&enf->passed_bytes_ewma,
                         ((__u64)pkt_len) << REO_EWMA_FP_SHIFT);
    if (is_new_tcp_syn)
        __sync_fetch_and_add(&enf->active_tcp_conns, 1U);
    if (is_new_udp_dst && enf->udp_dst_ewma < 0x40000000U)
        __sync_fetch_and_add(&enf->udp_dst_ewma, 1U << REO_EWMA_FP_SHIFT);
}

/*
 * Guarded atomic decrement of global active_tcp_conns on valid FIN/RST
 * (ignoring spoofed SYN|FIN and SYN|RST) called from both egress and ingress.
 */
REO_INLINE void
reo_enforce_on_tcp_close(struct vm_enforce_state *enf, __u8 tcp_flags)
{
    if (!enf)
        return;

    if ((tcp_flags & 0x06U) == 0x04U || (tcp_flags & 0x03U) == 0x01U) {
        if (enf->active_tcp_conns > 0U &&
            enf->active_tcp_conns < 0x80000000U) {
            __sync_fetch_and_add(&enf->active_tcp_conns, (__u32)-1);
            if (enf->active_tcp_conns >= 0x80000000U)
                __sync_fetch_and_add(&enf->active_tcp_conns, 1U);
        }
    }
}

/*
 * Lazy time-decayed per-(vm_id, dst_ip) leaky bucket update.
 * Preserves sub-token fractional decay time under steady traffic and saturates
 * tokens at 2 * threshold to avoid __u32 wrap or runaway post-burst lockouts.
 * Returns 1 on overflow (tokens > threshold), 0 otherwise.
 */
REO_INLINE __u8
reo_leaky_bucket_update(struct leaky_bucket_val *b,
                        __u64 now_ns,
                        __u32 threshold,
                        __u32 decay_per_sec)
{
    if (threshold == 0U)
        threshold = REO_DEFAULT_BUCKET_THRESHOLD;
    if (decay_per_sec == 0U)
        decay_per_sec = REO_DEFAULT_BUCKET_DECAY_PER_SEC;

    if (b->last_ts_ns == 0ULL || now_ns <= b->last_ts_ns) {
        b->last_ts_ns = now_ns;
    } else if (b->tokens == 0U) {
        b->last_ts_ns = now_ns;
    } else {
        __u64 elapsed_ns = now_ns - b->last_ts_ns;
        __u64 elapsed_sec = elapsed_ns / 1000000000ULL;
        __u64 rem_ns = elapsed_ns % 1000000000ULL;

        if (elapsed_sec >= 3600ULL ||
            (elapsed_sec * (__u64)decay_per_sec) >= (__u64)b->tokens) {
            b->tokens = 0U;
            b->last_ts_ns = now_ns;
        } else {
            __u64 decayed = elapsed_sec * (__u64)decay_per_sec +
                            (rem_ns * (__u64)decay_per_sec) / 1000000000ULL;
            if (decayed > 0ULL) {
                if (decayed >= (__u64)b->tokens) {
                    b->tokens = 0U;
                    b->last_ts_ns = now_ns;
                } else {
                    b->tokens -= (__u32)decayed;
                    __u64 consumed_ns =
                        (decayed * 1000000000ULL) / (__u64)decay_per_sec;
                    b->last_ts_ns += consumed_ns;
                    if (b->last_ts_ns > now_ns)
                        b->last_ts_ns = now_ns;
                }
            }
        }
    }

    __u32 sat_cap = (threshold <= 0x7FFFFFFFU) ? (threshold * 2U) : 0xFFFFFFFFU;
    if (b->tokens < sat_cap)
        b->tokens += 1U;

    return (b->tokens > threshold) ? 1U : 0U;
}

REO_INLINE __u8
reo_is_proxy_dns(const struct vm_policy *pol,
                 __u8 proto,
                 __be32 dst_ip,
                 __u16 dst_port)
{
    if ((proto != 17U && proto != 6U) || dst_port != 53U)
        return 0U;
    if (!pol || pol->dns_proxy_ip == 0U)
        return 0U;
    return (dst_ip == pol->dns_proxy_ip) ? 1U : 0U;
}

REO_INLINE __u8
reo_is_allowed_web_proto_port(__u8 proto, __u16 dst_port)
{
    if (proto == 6U && (dst_port == 80U || dst_port == 443U))
        return 1U;
    if (proto == 17U && dst_port == 443U)
        return 1U;
    return 0U;
}

REO_INLINE __u8
reo_throttle_exceeded(const struct vm_policy *pol,
                      const struct vm_enforce_state *enf)
{
    if (!pol || pol->throttle_bps_limit == 0ULL || !enf)
        return 0U;
    /* passed_bytes_ewma is Q8 bytes/sec of PASSED traffic -> >> 5 converts to bits/sec. */
    __u64 approx_bps = enf->passed_bytes_ewma >> (REO_EWMA_FP_SHIFT - 3);
    return (approx_bps > pol->throttle_bps_limit) ? 1U : 0U;
}

/*
 * Shared 4-band graduated enforcement evaluator used identically by
 * reo_xdp.bpf.c, reo_tc_egress.bpf.c, and host unit tests.
 * Reads global cross-CPU vm_enforce_state (not per-CPU vm_sketch).
 */
REO_INLINE enum reo_action
reo_eval_egress_policy(const struct vm_policy *pol,
                       const struct vm_enforce_state *enf,
                       __u8 proto,
                       __be32 dst_ip,
                       __u16 dst_port,
                       __u8 is_new_flow,
                       __u8 is_dns_preceded,
                       __u8 is_allowlisted,
                       __u8 is_blocklisted,
                       __u8 bucket_overflow,
                       __u32 *out_reason)
{
    __u32 band = pol ? pol->band : (__u32)FULL_EGRESS;

    if (band == (__u32)CUT_AND_ESCALATE) {
        if (out_reason)
            *out_reason = REO_DROP_CUT_AND_ESCALATE;
        return REO_ACT_DROP;
    }

    if (is_blocklisted) {
        if (out_reason)
            *out_reason = REO_DROP_BLOCKLIST_HIT;
        return REO_ACT_DROP;
    }

    if (bucket_overflow) {
        if (out_reason)
            *out_reason = REO_DROP_LEAKY_BUCKET;
        return REO_ACT_DROP;
    }

    if (pol && pol->max_tcp_udp_conns > 0U && is_new_flow && enf) {
        __u32 active_tcp = (enf->active_tcp_conns < 0x80000000U)
                               ? enf->active_tcp_conns
                               : 0U;
        __u32 active_udp = enf->udp_dst_ewma >> REO_EWMA_FP_SHIFT;
        if (active_tcp + active_udp >= pol->max_tcp_udp_conns) {
            if (out_reason)
                *out_reason = REO_DROP_CONN_CAP;
            return REO_ACT_DROP;
        }
    }

    if (band == (__u32)FULL_EGRESS) {
        if (out_reason)
            *out_reason = REO_DROP_NONE;
        return REO_ACT_PASS;
    }

    if (band == (__u32)THROTTLE_WEB_ONLY) {
        __u8 is_dns = reo_is_proxy_dns(pol, proto, dst_ip, dst_port);
        if (!is_dns) {
            if (!reo_is_allowed_web_proto_port(proto, dst_port)) {
                if (out_reason)
                    *out_reason = REO_DROP_NON_WEB_PORT;
                return REO_ACT_DROP;
            }
            if (!is_dns_preceded) {
                if (out_reason)
                    *out_reason = REO_DROP_RAW_IP_BAND2;
                return REO_ACT_DROP;
            }
        }
        /* Enforce throttle_bps_limit (bits/sec) on all Band 1 traffic (including DNS). */
        if (reo_throttle_exceeded(pol, enf)) {
            if (out_reason)
                *out_reason = REO_DROP_THROTTLE_BPS;
            return REO_ACT_DROP;
        }
        if (out_reason)
            *out_reason = REO_DROP_NONE;
        return REO_ACT_PASS;
    }

    if (band == (__u32)CURATED_ALLOWLIST) {
        if (!reo_is_proxy_dns(pol, proto, dst_ip, dst_port)) {
            if (!is_allowlisted) {
                if (out_reason)
                    *out_reason = REO_DROP_NOT_ALLOWLISTED;
                return REO_ACT_DROP;
            }
            if (proto != 6U || dst_port != 443U) {
                if (out_reason)
                    *out_reason = REO_DROP_NON_WEB_PORT;
                return REO_ACT_DROP;
            }
            if (!is_dns_preceded) {
                if (out_reason)
                    *out_reason = REO_DROP_RAW_IP_BAND2;
                return REO_ACT_DROP;
            }
        }
        if (reo_throttle_exceeded(pol, enf)) {
            if (out_reason)
                *out_reason = REO_DROP_THROTTLE_BPS;
            return REO_ACT_DROP;
        }
        if (out_reason)
            *out_reason = REO_DROP_NONE;
        return REO_ACT_PASS;
    }

    if (out_reason)
        *out_reason = REO_DROP_CUT_AND_ESCALATE;
    return REO_ACT_DROP;
}

/*
 * Pure-C L2/L3/L4 packet parser with strict verifier bounds checks.
 * Handles optional single 802.1Q/802.1AD VLAN tag, identifies ARP, flags QinQ
 * and non-IPv4 as REO_PARSE_NON_IP4, and prevents L4 mis-parsing on IPv4 fragments.
 */
REO_INLINE enum reo_parse_status
reo_parse_pkt(const void *data, const void *data_end, struct reo_parsed_pkt *out)
{
    out->src_ip = 0U;
    out->dst_ip = 0U;
    out->src_port = 0U;
    out->dst_port = 0U;
    out->proto = 0U;
    out->tcp_flags = 0U;
    out->is_new_syn = 0U;
    out->is_icmp_unreach = 0U;

    const struct ethhdr *eth = (const struct ethhdr *)data;
    if ((const void *)(eth + 1) > data_end)
        return REO_PARSE_MALFORMED;

    __u16 h_proto = eth->h_proto;
    const void *l3 = (const void *)(eth + 1);

    if (h_proto == reo_htons(ETH_P_8021Q) ||
        h_proto == reo_htons(ETH_P_8021AD)) {
        const struct reo_vlan_hdr *vh = (const struct reo_vlan_hdr *)l3;
        if ((const void *)(vh + 1) > data_end)
            return REO_PARSE_MALFORMED;
        h_proto = vh->h_vlan_encapsulated_proto;
        l3 = (const void *)(vh + 1);
    }

    if (h_proto == reo_htons(ETH_P_ARP))
        return REO_PARSE_ARP;

    if (h_proto != reo_htons(ETH_P_IP))
        return REO_PARSE_NON_IP4;

    const struct iphdr *iph = (const struct iphdr *)l3;
    if ((const void *)(iph + 1) > data_end)
        return REO_PARSE_MALFORMED;

    __u32 ihl_len = (__u32)iph->ihl * 4U;
    if (ihl_len < sizeof(*iph) || ihl_len > 60U)
        return REO_PARSE_MALFORMED;

    const void *l4 = (const void *)((const __u8 *)iph + ihl_len);
    if (l4 > data_end)
        return REO_PARSE_MALFORMED;

    out->src_ip = iph->saddr;
    out->dst_ip = iph->daddr;
    out->proto = iph->protocol;

    if ((iph->frag_off & reo_htons(0x1FFFU)) != 0U)
        return REO_PARSE_FRAGMENT;

    if (out->proto == IPPROTO_TCP) {
        const struct tcphdr *tcph = (const struct tcphdr *)l4;
        if ((const void *)(tcph + 1) > data_end)
            return REO_PARSE_MALFORMED;
        out->src_port = reo_ntohs(tcph->source);
        out->dst_port = reo_ntohs(tcph->dest);
        out->tcp_flags = ((const __u8 *)tcph)[13];
        out->is_new_syn = ((out->tcp_flags & 0x17U) == 0x02U) ? 1U : 0U;
    } else if (out->proto == IPPROTO_UDP) {
        const struct udphdr *udph = (const struct udphdr *)l4;
        if ((const void *)(udph + 1) > data_end)
            return REO_PARSE_MALFORMED;
        out->src_port = reo_ntohs(udph->source);
        out->dst_port = reo_ntohs(udph->dest);
    } else if (out->proto == IPPROTO_ICMP) {
        const struct reo_icmphdr *icmph = (const struct reo_icmphdr *)l4;
        if ((const void *)(icmph + 1) > data_end)
            return REO_PARSE_MALFORMED;
        if (icmph->type == REO_ICMP_DEST_UNREACH)
            out->is_icmp_unreach = 1U;
    }

    return REO_PARSE_OK_IP4;
}

#endif /* REO_SKETCH_MATH_H */
