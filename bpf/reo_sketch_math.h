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

#include "reo_common.h"

#define REO_INLINE static inline __attribute__((always_inline))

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
reo_hash_ip_port(__u32 dst_ip, __u16 dst_port)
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
reo_hll_update(__u8 hll[REO_HLL_REG_BYTES], __u32 dst_ip, __u16 dst_port)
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
 * O(1) per-packet update of struct vm_sketch (in-place on map value).
 */
REO_INLINE void
reo_sketch_record_pkt(struct vm_sketch *s,
                      __u64 now_ns,
                      __u32 pkt_len,
                      __u32 dst_ip,
                      __u16 dst_port,
                      __u8 proto,
                      __u8 tcp_flags,
                      __u8 is_egress,
                      __u8 is_dns_preceded,
                      __u8 is_icmp_unreach)
{
    if (s->last_pkt_ns != 0ULL && now_ns > s->last_pkt_ns) {
        __u64 elapsed_ns = now_ns - s->last_pkt_ns;
        __u32 ticks = (__u32)(elapsed_ns >> REO_DECAY_TICK_SHIFT);
        if (ticks > 0U) {
            s->egress_bytes_ewma = reo_ewma_decay_val(s->egress_bytes_ewma, ticks);
            s->ingress_bytes_ewma = reo_ewma_decay_val(s->ingress_bytes_ewma, ticks);
            s->egress_pkts_ewma = reo_ewma_decay_val(s->egress_pkts_ewma, ticks);
            s->ingress_pkts_ewma = reo_ewma_decay_val(s->ingress_pkts_ewma, ticks);
            s->small_egress_pkts_ewma = reo_ewma_decay_val(s->small_egress_pkts_ewma, ticks);
        }
        reo_iat_update(s, elapsed_ns);
    }

    if (now_ns >= s->last_pkt_ns)
        s->last_pkt_ns = now_ns;

    if (is_egress) {
        s->egress_bytes_ewma += ((__u64)pkt_len) << REO_EWMA_FP_SHIFT;
        s->egress_pkts_ewma += (1ULL << REO_EWMA_FP_SHIFT);
        if (pkt_len < 100U)
            s->small_egress_pkts_ewma += (1ULL << REO_EWMA_FP_SHIFT);

        reo_hll_update(s->hll_dst_ip_port, dst_ip, dst_port);

        if (proto == 6U) {
            /* TCP: SYN=0x02, ACK=0x10, RST=0x04, FIN=0x01 */
            if ((tcp_flags & 0x12U) == 0x02U) {
                s->syn_cnt += 1U;
                s->active_tcp_udp_conns += 1U;
                if (dst_port != 53U) {
                    if (is_dns_preceded)
                        s->dns_preceded_conns += 1U;
                    else
                        s->raw_ip_conns += 1U;
                }
            } else if ((tcp_flags & 0x12U) == 0x12U) {
                s->syn_ack_cnt += 1U;
            }
            if (tcp_flags & 0x04U)
                s->rst_cnt += 1U;
            if ((tcp_flags & 0x05U) != 0U && s->active_tcp_udp_conns > 0U)
                s->active_tcp_udp_conns -= 1U;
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
            if (tcp_flags & 0x04U)
                s->rst_cnt += 1U;
        }
        if (is_icmp_unreach)
            s->icmp_unreach_cnt += 1U;
    }
}

/*
 * Lazy time-decayed per-(vm_id, dst_ip) leaky bucket update.
 * Preserves sub-token fractional decay time under steady traffic.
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
                    __u64 consumed_ns = (decayed * 1000000000ULL) / (__u64)decay_per_sec;
                    b->last_ts_ns += consumed_ns;
                    if (b->last_ts_ns > now_ns)
                        b->last_ts_ns = now_ns;
                }
            }
        }
    }

    b->tokens += 1U;
    return (b->tokens > threshold) ? 1U : 0U;
}

/*
 * Shared 4-band graduated enforcement evaluator used identically by
 * reo_xdp.bpf.c, reo_tc_egress.bpf.c, and host unit tests.
 */
REO_INLINE enum reo_action
reo_eval_egress_policy(const struct vm_policy *pol,
                       const struct vm_sketch *sketch,
                       __u8 proto,
                       __u16 dst_port,
                       __u8 is_new_syn,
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

    if (pol && pol->max_tcp_udp_conns > 0U && is_new_syn && sketch &&
        sketch->active_tcp_udp_conns > pol->max_tcp_udp_conns) {
        if (out_reason)
            *out_reason = REO_DROP_CONN_CAP;
        return REO_ACT_DROP;
    }

    if (band == (__u32)FULL_EGRESS) {
        if (out_reason)
            *out_reason = REO_DROP_NONE;
        return REO_ACT_PASS;
    }

    if (band == (__u32)THROTTLE_WEB_ONLY) {
        /* Always permit DNS (port 53 TCP/UDP) for legitimate resolution. */
        if ((proto == 17U || proto == 6U) && dst_port == 53U) {
            if (out_reason)
                *out_reason = REO_DROP_NONE;
            return REO_ACT_PASS;
        }
        /* Drop non-80/443 TCP/UDP and non-TCP/UDP protocols. */
        if ((proto != 6U && proto != 17U) || (dst_port != 80U && dst_port != 443U)) {
            if (out_reason)
                *out_reason = REO_DROP_NON_WEB_PORT;
            return REO_ACT_DROP;
        }
        /* Drop direct-to-IP connections (must be preceded by DNS). */
        if (!is_dns_preceded) {
            if (out_reason)
                *out_reason = REO_DROP_RAW_IP_BAND2;
            return REO_ACT_DROP;
        }
        /* Bandwidth throttle check using Q8 steady-state EWMA (~bytes/sec). */
        if (pol && pol->throttle_bps_limit > 0ULL && sketch) {
            __u64 approx_bps = sketch->egress_bytes_ewma >> REO_EWMA_FP_SHIFT;
            if (approx_bps > pol->throttle_bps_limit) {
                if (out_reason)
                    *out_reason = REO_DROP_THROTTLE_BPS;
                return REO_ACT_DROP;
            }
        }
        if (out_reason)
            *out_reason = REO_DROP_NONE;
        return REO_ACT_PASS;
    }

    if (band == (__u32)CURATED_ALLOWLIST) {
        if (((proto == 17U || proto == 6U) && dst_port == 53U) || is_allowlisted) {
            if (out_reason)
                *out_reason = REO_DROP_NONE;
            return REO_ACT_PASS;
        }
        if (out_reason)
            *out_reason = REO_DROP_NOT_ALLOWLISTED;
        return REO_ACT_DROP;
    }

    if (out_reason)
        *out_reason = REO_DROP_CUT_AND_ESCALATE;
    return REO_ACT_DROP;
}

#endif /* REO_SKETCH_MATH_H */
