/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Host C unit tests for Tier 0 eBPF struct ABI, HyperLogLog cardinality,
 * lazy time-decayed leaky bucket, EWMA IAT variance, and 4-band policy logic.
 */

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "reo_common.h"
#include "reo_sketch_math.h"

#define ASSERT_TRUE(cond)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "ASSERTION FAILED at %s:%d: %s\n",                \
                    __FILE__, __LINE__, #cond);                               \
            assert(cond);                                                     \
        }                                                                     \
    } while (0)

static void test_struct_layout_and_abi(void)
{
    ASSERT_TRUE(sizeof(struct vm_sketch) == 136);
    ASSERT_TRUE(sizeof(struct vm_sketch) % 8 == 0);

    ASSERT_TRUE(offsetof(struct vm_sketch, egress_bytes_ewma) == 0);
    ASSERT_TRUE(offsetof(struct vm_sketch, ingress_bytes_ewma) == 8);
    ASSERT_TRUE(offsetof(struct vm_sketch, egress_pkts_ewma) == 16);
    ASSERT_TRUE(offsetof(struct vm_sketch, ingress_pkts_ewma) == 24);
    ASSERT_TRUE(offsetof(struct vm_sketch, small_egress_pkts_ewma) == 32);
    ASSERT_TRUE(offsetof(struct vm_sketch, last_pkt_ns) == 40);
    ASSERT_TRUE(offsetof(struct vm_sketch, iat_mean_us_ewma) == 48);
    ASSERT_TRUE(offsetof(struct vm_sketch, iat_var_us_ewma) == 56);
    ASSERT_TRUE(offsetof(struct vm_sketch, syn_cnt) == 64);
    ASSERT_TRUE(offsetof(struct vm_sketch, dropped_pkts) == 100);
    ASSERT_TRUE(offsetof(struct vm_sketch, hll_dst_ip_port) == 104);

    ASSERT_TRUE(sizeof(struct leaky_bucket_key) == 8);
    ASSERT_TRUE(sizeof(struct leaky_bucket_val) == 16);
    ASSERT_TRUE(sizeof(struct dns_ip_key) == 8);
    ASSERT_TRUE(sizeof(struct dns_ip_val) == 16);
    ASSERT_TRUE(sizeof(struct vm_policy) == 24);
    ASSERT_TRUE(sizeof(struct allowlist_ip_key) == 4);
    ASSERT_TRUE(sizeof(struct reo_drop_event) == 24);

    ASSERT_TRUE(FULL_EGRESS == 0);
    ASSERT_TRUE(THROTTLE_WEB_ONLY == 1);
    ASSERT_TRUE(CURATED_ALLOWLIST == 2);
    ASSERT_TRUE(CUT_AND_ESCALATE == 3);

    printf("[PASS] test_struct_layout_and_abi (vm_sketch=%zuB)\n",
           sizeof(struct vm_sketch));
}

static void test_hll_cardinality_accuracy(void)
{
    __u8 hll[REO_HLL_REG_BYTES];
    memset(hll, 0, sizeof(hll));

    ASSERT_TRUE(reo_hll_estimate(hll) == 0U);

    /* Single pair repeated 50 times -> ~1 */
    for (int r = 0; r < 50; r++)
        reo_hll_update(hll, 0x0A000001U, 443U);
    __u32 est1 = reo_hll_estimate(hll);
    ASSERT_TRUE(est1 >= 1U && est1 <= 2U);

    /* 25 distinct (ip, port) pairs repeated */
    memset(hll, 0, sizeof(hll));
    for (int r = 0; r < 5; r++) {
        for (__u32 i = 0; i < 25; i++) {
            reo_hll_update(hll, 0x0A010000U + i, (__u16)(8000U + (i % 7U)));
        }
    }
    __u32 est25 = reo_hll_estimate(hll);
    ASSERT_TRUE(est25 >= 17U && est25 <= 35U);

    /* 200 distinct (ip, port) pairs */
    memset(hll, 0, sizeof(hll));
    for (__u32 i = 0; i < 200; i++) {
        reo_hll_update(hll, 0xAC100000U + (i / 10U), (__u16)(1000U + i));
    }
    __u32 est200 = reo_hll_estimate(hll);
    ASSERT_TRUE(est200 >= 140U && est200 <= 265U);

    /* 1500 distinct (ip, port) pairs */
    memset(hll, 0, sizeof(hll));
    for (__u32 i = 0; i < 1500; i++) {
        reo_hll_update(hll, 0xC0A80000U + (i / 25U), (__u16)(1024U + i));
    }
    __u32 est1500 = reo_hll_estimate(hll);
    ASSERT_TRUE(est1500 >= 1050U && est1500 <= 1950U);

    printf("[PASS] test_hll_cardinality_accuracy "
           "(est1=%u, est25=%u, est200=%u, est1500=%u)\n",
           est1, est25, est200, est1500);
}

static void test_leaky_bucket_overflow_and_decay(void)
{
    struct leaky_bucket_val b = {0};
    const __u32 threshold = 10U;
    const __u32 decay_per_sec = 20U; /* 1 token decays every 50 ms */
    __u64 t = 1000000000ULL;

    /* Burst of 10 packets within 1 ms -> no overflow */
    for (int i = 0; i < 10; i++) {
        __u8 ov = reo_leaky_bucket_update(&b, t + (__u64)i * 100000ULL,
                                          threshold, decay_per_sec);
        ASSERT_TRUE(ov == 0U);
    }
    ASSERT_TRUE(b.tokens == 10U);

    /* 11th packet triggers overflow */
    __u8 ov11 = reo_leaky_bucket_update(&b, t + 1000000ULL,
                                        threshold, decay_per_sec);
    ASSERT_TRUE(ov11 == 1U);
    ASSERT_TRUE(b.tokens == 11U);

    /* Advance 500 ms -> 10 tokens decay (11 -> 1), then +1 -> 2, no overflow */
    t += 500000000ULL;
    __u8 ov_after = reo_leaky_bucket_update(&b, t, threshold, decay_per_sec);
    ASSERT_TRUE(ov_after == 0U);
    ASSERT_TRUE(b.tokens == 2U);

    /*
     * Steady-rate traffic at exactly decay_per_sec (1 packet every 50 ms):
     * sub-token timestamp preservation prevents false bucket build-up.
     */
    memset(&b, 0, sizeof(b));
    t = 5000000000ULL;
    for (int i = 0; i < 200; i++) {
        __u8 ov = reo_leaky_bucket_update(&b, t, threshold, decay_per_sec);
        ASSERT_TRUE(ov == 0U);
        t += 50000000ULL; /* 50 ms */
    }
    ASSERT_TRUE(b.tokens <= 2U);

    /* Long idle reset (5 s) clears all tokens */
    t += 5000000000ULL;
    __u8 ov_idle = reo_leaky_bucket_update(&b, t, threshold, decay_per_sec);
    ASSERT_TRUE(ov_idle == 0U);
    ASSERT_TRUE(b.tokens == 1U);

    printf("[PASS] test_leaky_bucket_overflow_and_decay\n");
}

static void test_ewma_iat_variance_and_decay(void)
{
    struct vm_sketch stratum = {0};
    struct vm_sketch bursty_dev = {0};

    /* 1. Periodic Stratum cryptojacking cadence: ~500 ms +/- 2 ms, small pkts (<100B) */
    __u64 t = 1000000000ULL;
    for (int i = 0; i < 100; i++) {
        __s64 jitter_ns = ((i % 2 == 0) ? 2000000LL : -2000000LL);
        __u64 step_ns = (__u64)(500000000LL + jitter_ns);
        t += step_ns;
        reo_sketch_record_pkt(&stratum, t, 84U, 0x2D370102U, 3333U,
                              6U, (i == 0) ? 0x02U : 0x18U, 1U, 0U, 0U);
    }

    /* 2. Bursty dev workload: 7 fast 500 us pkts then 250 ms pause, 1200B pkts */
    t = 1000000000ULL;
    for (int i = 0; i < 100; i++) {
        __u64 step_ns = (i % 8 == 0) ? 250000000ULL : 500000ULL;
        t += step_ns;
        reo_sketch_record_pkt(&bursty_dev, t, 1200U, 0x8C527904U, 443U,
                              6U, (i == 0) ? 0x02U : 0x18U, 1U, 1U, 0U);
    }

    ASSERT_TRUE(stratum.iat_mean_us_ewma >= 480000ULL &&
                stratum.iat_mean_us_ewma <= 520000ULL);
    ASSERT_TRUE(stratum.iat_var_us_ewma < 10000000ULL); /* std < ~3.1 ms */
    ASSERT_TRUE(stratum.small_egress_pkts_ewma > 0ULL);
    ASSERT_TRUE(stratum.raw_ip_conns == 1U);

    ASSERT_TRUE(bursty_dev.iat_var_us_ewma > stratum.iat_var_us_ewma * 100ULL);
    ASSERT_TRUE(bursty_dev.small_egress_pkts_ewma == 0ULL);
    ASSERT_TRUE(bursty_dev.dns_preceded_conns == 1U);

    /* Idle decay over 10 seconds decays EWMA counters to 0 */
    t += 10000000000ULL;
    reo_sketch_record_pkt(&bursty_dev, t, 100U, 0x8C527904U, 443U,
                          6U, 0x10U, 0U, 1U, 0U);
    ASSERT_TRUE(bursty_dev.egress_bytes_ewma == 0ULL);
    ASSERT_TRUE(bursty_dev.ingress_bytes_ewma == (100ULL << REO_EWMA_FP_SHIFT));

    printf("[PASS] test_ewma_iat_variance_and_decay "
           "(stratum_var=%llu vs dev_var=%llu)\n",
           (unsigned long long)stratum.iat_var_us_ewma,
           (unsigned long long)bursty_dev.iat_var_us_ewma);
}

static void test_four_band_policy_transitions(void)
{
    struct vm_sketch sk = {0};
    struct vm_policy pol = {
        .band = FULL_EGRESS,
        .max_tcp_udp_conns = 50U,
        .bucket_threshold = 200U,
        .bucket_decay_per_sec = 50U,
        .throttle_bps_limit = 100000ULL, /* 100 KB/s */
    };
    __u32 reason = 0U;

    /* Band 0: FULL_EGRESS */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 3333U, 1U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reason == REO_DROP_NONE);

    /* Safety fuses in FULL_EGRESS: blocklist, leaky bucket, conn cap */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 443U, 0U, 1U, 1U, 1U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_BLOCKLIST_HIT);

    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 443U, 0U, 1U, 1U, 0U, 1U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_LEAKY_BUCKET);

    sk.active_tcp_udp_conns = 51U;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 443U, 1U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_CONN_CAP);
    sk.active_tcp_udp_conns = 10U;

    /* Band 1: THROTTLE_WEB_ONLY */
    pol.band = THROTTLE_WEB_ONLY;
    /* DNS 53 allowed */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 17U, 53U, 0U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    /* 443 + 80 DNS-preceded allowed */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 443U, 1U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 80U, 1U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    /* Raw IP to 443 dropped */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 443U, 1U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_RAW_IP_BAND2);
    /* Non-80/443 port dropped */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 3333U, 1U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_NON_WEB_PORT);
    /* Bandwidth throttle check */
    sk.egress_bytes_ewma = 200000ULL << REO_EWMA_FP_SHIFT;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 443U, 0U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_THROTTLE_BPS);
    sk.egress_bytes_ewma = 0ULL;

    /* Band 2: CURATED_ALLOWLIST */
    pol.band = CURATED_ALLOWLIST;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 17U, 53U, 0U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 443U, 1U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 6U, 443U, 1U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_NOT_ALLOWLISTED);

    /* Band 3: CUT_AND_ESCALATE */
    pol.band = CUT_AND_ESCALATE;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &sk, 17U, 53U, 0U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_CUT_AND_ESCALATE);

    printf("[PASS] test_four_band_policy_transitions\n");
}

int main(void)
{
    test_struct_layout_and_abi();
    test_hll_cardinality_accuracy();
    test_leaky_bucket_overflow_and_decay();
    test_ewma_iat_variance_and_decay();
    test_four_band_policy_transitions();
    printf("ALL BPF SKETCH MATH TESTS PASSED.\n");
    return 0;
}
