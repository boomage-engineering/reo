/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Host C unit tests for Tier 0 eBPF struct ABI, HyperLogLog cardinality,
 * lazy time-decayed leaky bucket, EWMA IAT & steady-state high-PPS decay,
 * ingress/ICMP/connection lifecycle, 4-band security policy, and L2/L3/L4 parsing.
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
    ASSERT_TRUE(sizeof(struct vm_sketch) == 152);
    ASSERT_TRUE(sizeof(struct vm_sketch) % 8 == 0);

    ASSERT_TRUE(offsetof(struct vm_sketch, egress_bytes_ewma) == 0);
    ASSERT_TRUE(offsetof(struct vm_sketch, ingress_bytes_ewma) == 8);
    ASSERT_TRUE(offsetof(struct vm_sketch, egress_pkts_ewma) == 16);
    ASSERT_TRUE(offsetof(struct vm_sketch, ingress_pkts_ewma) == 24);
    ASSERT_TRUE(offsetof(struct vm_sketch, small_egress_pkts_ewma) == 32);
    ASSERT_TRUE(offsetof(struct vm_sketch, last_pkt_ns) == 40);
    ASSERT_TRUE(offsetof(struct vm_sketch, last_decay_ns) == 48);
    ASSERT_TRUE(offsetof(struct vm_sketch, iat_mean_us_ewma) == 56);
    ASSERT_TRUE(offsetof(struct vm_sketch, iat_var_us_ewma) == 64);
    ASSERT_TRUE(offsetof(struct vm_sketch, last_drop_event_ns) == 72);
    ASSERT_TRUE(offsetof(struct vm_sketch, syn_cnt) == 80);
    ASSERT_TRUE(offsetof(struct vm_sketch, syn_ack_cnt) == 84);
    ASSERT_TRUE(offsetof(struct vm_sketch, rst_cnt) == 88);
    ASSERT_TRUE(offsetof(struct vm_sketch, icmp_unreach_cnt) == 92);
    ASSERT_TRUE(offsetof(struct vm_sketch, raw_ip_conns) == 96);
    ASSERT_TRUE(offsetof(struct vm_sketch, dns_preceded_conns) == 100);
    ASSERT_TRUE(offsetof(struct vm_sketch, leaky_bucket_overflows) == 104);
    ASSERT_TRUE(offsetof(struct vm_sketch, max_bucket_level) == 108);
    ASSERT_TRUE(offsetof(struct vm_sketch, active_tcp_udp_conns) == 112);
    ASSERT_TRUE(offsetof(struct vm_sketch, dropped_pkts) == 116);
    ASSERT_TRUE(offsetof(struct vm_sketch, hll_dst_ip_port) == 120);

    ASSERT_TRUE(sizeof(struct leaky_bucket_key) == 8);
    ASSERT_TRUE(sizeof(struct leaky_bucket_val) == 16);
    ASSERT_TRUE(sizeof(struct dns_ip_key) == 8);
    ASSERT_TRUE(sizeof(struct dns_ip_val) == 16);
    ASSERT_TRUE(sizeof(struct vm_policy) == 32);
    ASSERT_TRUE(offsetof(struct vm_policy, dns_proxy_ip) == 24);
    ASSERT_TRUE(sizeof(struct vm_enforce_state) == 24);
    ASSERT_TRUE(sizeof(struct vm_enforce_state) % 8 == 0);
    ASSERT_TRUE(offsetof(struct vm_enforce_state, passed_bytes_ewma) == 0);
    ASSERT_TRUE(offsetof(struct vm_enforce_state, last_decay_ns) == 8);
    ASSERT_TRUE(offsetof(struct vm_enforce_state, active_tcp_conns) == 16);
    ASSERT_TRUE(offsetof(struct vm_enforce_state, udp_dst_ewma) == 20);
    ASSERT_TRUE(sizeof(struct allowlist_ip_key) == 4);
    ASSERT_TRUE(sizeof(struct reo_drop_event) == 24);

    ASSERT_TRUE(FULL_EGRESS == 0);
    ASSERT_TRUE(THROTTLE_WEB_ONLY == 1);
    ASSERT_TRUE(CURATED_ALLOWLIST == 2);
    ASSERT_TRUE(CUT_AND_ESCALATE == 3);

    printf("[PASS] test_struct_layout_and_abi (vm_sketch=%zuB, vm_policy=%zuB, vm_enforce_state=%zuB)\n",
           sizeof(struct vm_sketch), sizeof(struct vm_policy),
           sizeof(struct vm_enforce_state));
}

static void test_hll_cardinality_accuracy(void)
{
    __u8 hll[REO_HLL_REG_BYTES];
    memset(hll, 0, sizeof(hll));

    ASSERT_TRUE(reo_hll_estimate(hll) == 0U);

    for (int r = 0; r < 50; r++)
        reo_hll_update(hll, 0x0A000001U, 443U);
    __u32 est1 = reo_hll_estimate(hll);
    ASSERT_TRUE(est1 >= 1U && est1 <= 2U);

    memset(hll, 0, sizeof(hll));
    for (int r = 0; r < 5; r++) {
        for (__u32 i = 0; i < 25; i++) {
            reo_hll_update(hll, 0x0A010000U + i, (__u16)(8000U + (i % 7U)));
        }
    }
    __u32 est25 = reo_hll_estimate(hll);
    ASSERT_TRUE(est25 >= 17U && est25 <= 35U);

    memset(hll, 0, sizeof(hll));
    for (__u32 i = 0; i < 200; i++) {
        reo_hll_update(hll, 0xAC100000U + (i / 10U), (__u16)(1000U + i));
    }
    __u32 est200 = reo_hll_estimate(hll);
    ASSERT_TRUE(est200 >= 140U && est200 <= 265U);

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

    for (int i = 0; i < 10; i++) {
        __u8 ov = reo_leaky_bucket_update(&b, t + (__u64)i * 100000ULL,
                                          threshold, decay_per_sec);
        ASSERT_TRUE(ov == 0U);
    }
    ASSERT_TRUE(b.tokens == 10U);

    __u8 ov11 = reo_leaky_bucket_update(&b, t + 1000000ULL,
                                        threshold, decay_per_sec);
    ASSERT_TRUE(ov11 == 1U);
    ASSERT_TRUE(b.tokens == 11U);

    /* Saturation cap at 2 * threshold */
    for (int i = 0; i < 50; i++) {
        __u8 ov = reo_leaky_bucket_update(&b, t + 1000000ULL + (__u64)i * 1000ULL,
                                          threshold, decay_per_sec);
        ASSERT_TRUE(ov == 1U);
    }
    ASSERT_TRUE(b.tokens == threshold * 2U);

    /* Backward timestamp is handled safely without underflow */
    __u8 ov_back = reo_leaky_bucket_update(&b, t - 5000000ULL,
                                           threshold, decay_per_sec);
    ASSERT_TRUE(ov_back == 1U);
    ASSERT_TRUE(b.tokens == threshold * 2U);

    /* Advance 1.0 s -> all 20 tokens decay */
    t += 1000000000ULL;
    __u8 ov_after = reo_leaky_bucket_update(&b, t, threshold, decay_per_sec);
    ASSERT_TRUE(ov_after == 0U);
    ASSERT_TRUE(b.tokens == 1U);

    /* Steady-rate traffic at exactly decay_per_sec (1 packet every 50 ms) */
    memset(&b, 0, sizeof(b));
    t = 5000000000ULL;
    for (int i = 0; i < 200; i++) {
        __u8 ov = reo_leaky_bucket_update(&b, t, threshold, decay_per_sec);
        ASSERT_TRUE(ov == 0U);
        t += 50000000ULL;
    }
    ASSERT_TRUE(b.tokens <= 2U);

    /* Default 0 parameters fall back to REO_DEFAULT_BUCKET_* */
    memset(&b, 0, sizeof(b));
    for (__u32 i = 0; i < REO_DEFAULT_BUCKET_THRESHOLD; i++) {
        ASSERT_TRUE(reo_leaky_bucket_update(&b, 9000000000ULL, 0U, 0U) == 0U);
    }
    ASSERT_TRUE(reo_leaky_bucket_update(&b, 9000000000ULL, 0U, 0U) == 1U);

    printf("[PASS] test_leaky_bucket_overflow_and_decay\n");
}

static void test_ewma_steady_state_high_pps(void)
{
    /*
     * Continuous >3.7 pps stream: 100 pps (10 ms interval), 1000 B/pkt = 100,000 B/s.
     * Over 5 seconds (500 packets), total raw bytes = 500,000 B.
     * With last_decay_ns fixed, steady-state EWMA >> 8 converges near ~107,374 B/s,
     * NOT 500,000.
     */
    struct vm_sketch s = {0};
    __u64 t = 1000000000ULL;
    for (int i = 0; i < 500; i++) {
        t += 10000000ULL; /* 10 ms = 100 pps */
        reo_sketch_record_pkt(&s, t, 1000U, 0x08080808U, 443U,
                              6U, (i == 0) ? 0x02U : 0x10U, 1U, 1U, 0U);
    }

    __u64 approx_bps = s.egress_bytes_ewma >> REO_EWMA_FP_SHIFT;
    __u64 approx_pps = s.egress_pkts_ewma >> REO_EWMA_FP_SHIFT;
    ASSERT_TRUE(approx_bps >= 85000ULL && approx_bps <= 130000ULL);
    ASSERT_TRUE(approx_pps >= 85ULL && approx_pps <= 130ULL);

    printf("[PASS] test_ewma_steady_state_high_pps (100pps/100KBps -> est=%llu B/s, %llu pps)\n",
           (unsigned long long)approx_bps, (unsigned long long)approx_pps);
}

static void test_ewma_iat_variance_and_decay(void)
{
    struct vm_sketch stratum = {0};
    struct vm_sketch bursty_dev = {0};

    __u64 t = 1000000000ULL;
    for (int i = 0; i < 100; i++) {
        __s64 jitter_ns = ((i % 2 == 0) ? 2000000LL : -2000000LL);
        __u64 step_ns = (__u64)(500000000LL + jitter_ns);
        t += step_ns;
        reo_sketch_record_pkt(&stratum, t, 84U, 0x2D370102U, 3333U,
                              6U, (i == 0) ? 0x02U : 0x18U, 1U, 0U, 0U);
    }

    t = 1000000000ULL;
    for (int i = 0; i < 100; i++) {
        __u64 step_ns = (i % 8 == 0) ? 250000000ULL : 500000ULL;
        t += step_ns;
        reo_sketch_record_pkt(&bursty_dev, t, 1200U, 0x8C527904U, 443U,
                              6U, (i == 0) ? 0x02U : 0x18U, 1U, 1U, 0U);
    }

    ASSERT_TRUE(stratum.iat_mean_us_ewma >= 480000ULL &&
                stratum.iat_mean_us_ewma <= 520000ULL);
    ASSERT_TRUE(stratum.iat_var_us_ewma < 10000000ULL);
    ASSERT_TRUE(stratum.small_egress_pkts_ewma > 0ULL);
    ASSERT_TRUE(stratum.raw_ip_conns == 1U);

    ASSERT_TRUE(bursty_dev.iat_var_us_ewma > stratum.iat_var_us_ewma * 100ULL);
    ASSERT_TRUE(bursty_dev.small_egress_pkts_ewma == 0ULL);
    ASSERT_TRUE(bursty_dev.dns_preceded_conns == 1U);

    /* Idle decay over 10 seconds clears old egress EWMA */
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

static void test_ingress_icmp_and_conn_lifecycle(void)
{
    struct vm_sketch s = {0};
    __u64 t = 1000000000ULL;

    /* Valid outbound SYN passed -> increments active_tcp_udp_conns */
    reo_sketch_record_pkt(&s, t, 64U, 0x01010101U, 443U, 6U, 0x02U, 1U, 1U, 0U);
    reo_sketch_confirm_egress_pass(&s, 1U);
    ASSERT_TRUE(s.syn_cnt == 1U);
    ASSERT_TRUE(s.active_tcp_udp_conns == 1U);

    /* Dropped SYN -> confirm NOT called -> no active_tcp_udp_conns leak */
    t += 1000000ULL;
    reo_sketch_record_pkt(&s, t, 64U, 0x02020202U, 22U, 6U, 0x02U, 1U, 0U, 0U);
    ASSERT_TRUE(s.active_tcp_udp_conns == 1U);

    /* Spoofed SYN|FIN (0x03) and SYN|RST (0x06) must NOT corrupt active conns */
    t += 1000000ULL;
    reo_sketch_record_pkt(&s, t, 64U, 0x01010101U, 443U, 6U, 0x03U, 1U, 1U, 0U);
    reo_sketch_record_pkt(&s, t + 1000ULL, 64U, 0x01010101U, 443U, 6U, 0x06U, 1U, 1U, 0U);
    ASSERT_TRUE(s.active_tcp_udp_conns == 1U);

    /* Ingress SYN-ACK, ICMP Destination Unreachable, and RST */
    t += 2000000ULL;
    reo_sketch_record_pkt(&s, t, 64U, 0x01010101U, 443U, 6U, 0x12U, 0U, 0U, 0U);
    reo_sketch_record_pkt(&s, t + 1000ULL, 72U, 0x03030303U, 0U, 1U, 0U, 0U, 0U, 1U);
    reo_sketch_record_pkt(&s, t + 2000ULL, 60U, 0x01010101U, 443U, 6U, 0x04U, 0U, 0U, 0U);

    ASSERT_TRUE(s.ingress_pkts_ewma == (3ULL << REO_EWMA_FP_SHIFT));
    ASSERT_TRUE(s.ingress_bytes_ewma == ((64ULL + 72ULL + 60ULL) << REO_EWMA_FP_SHIFT));
    ASSERT_TRUE(s.syn_ack_cnt == 1U);
    ASSERT_TRUE(s.icmp_unreach_cnt == 1U);
    ASSERT_TRUE(s.rst_cnt == 1U);
    ASSERT_TRUE(s.active_tcp_udp_conns == 0U);

    /* Extra RST when active_tcp_udp_conns == 0 must not underflow */
    reo_sketch_record_pkt(&s, t + 3000ULL, 60U, 0x01010101U, 443U, 6U, 0x04U, 0U, 0U, 0U);
    ASSERT_TRUE(s.active_tcp_udp_conns == 0U);

    printf("[PASS] test_ingress_icmp_and_conn_lifecycle\n");
}

static void test_four_band_policy_and_security_fixes(void)
{
    const __be32 dns_proxy = 0x0100000AU; /* 10.0.0.1 in network order */
    const __be32 evil_dns  = 0x08080808U;
    const __be32 web_ip    = 0x8C527904U;

    struct vm_enforce_state enf = {0};
    struct vm_policy pol = {
        .band = FULL_EGRESS,
        .max_tcp_udp_conns = 50U,
        .bucket_threshold = 200U,
        .bucket_decay_per_sec = 50U,
        .throttle_bps_limit = 800000ULL, /* 800 Kbps = 100 KB/s */
        .dns_proxy_ip = dns_proxy,
        ._pad = 0U,
    };
    __u32 reason = 0U;

    /* NULL policy defaults to FULL_EGRESS; invalid band fails closed */
    ASSERT_TRUE(reo_eval_egress_policy(NULL, &enf, 6U, web_ip, 443U, 1U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    pol.band = 99U;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 1U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_CUT_AND_ESCALATE);

    /* Band 0: FULL_EGRESS + safety fuses */
    pol.band = FULL_EGRESS;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 3333U, 1U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    /* Blocklist overrides allowlist */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 0U, 1U, 1U, 1U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_BLOCKLIST_HIT);

    enf.active_tcp_conns = 50U;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 1U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_CONN_CAP);
    enf.active_tcp_conns = 10U;

    /* Band 1: THROTTLE_WEB_ONLY */
    pol.band = THROTTLE_WEB_ONLY;
    /* Port 53 ONLY allowed to configured dns_proxy_ip */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, dns_proxy, 53U, 0U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, evil_dns, 53U, 0U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_NON_WEB_PORT);
    /* Port 53 dropped when dns_proxy_ip == 0 */
    pol.dns_proxy_ip = 0U;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, dns_proxy, 53U, 0U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    pol.dns_proxy_ip = dns_proxy;

    /* TCP 80/443 + UDP 443 (QUIC) DNS-preceded allowed; UDP/80 dropped */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 1U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 80U, 1U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, web_ip, 443U, 1U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, web_ip, 80U, 1U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_NON_WEB_PORT);

    /* Raw IP to 443 dropped */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 1U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_RAW_IP_BAND2);

    /* Throttle BPS (bits/sec) applies at 8x: 50 KB/s = 400 Kbps passes, 200 KB/s = 1.6 Mbps drops */
    enf.passed_bytes_ewma = 50000ULL << REO_EWMA_FP_SHIFT;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 0U, 1U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    enf.passed_bytes_ewma = 200000ULL << REO_EWMA_FP_SHIFT;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, dns_proxy, 53U, 0U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_THROTTLE_BPS);
    enf.passed_bytes_ewma = 0ULL;

    /* Band 2: CURATED_ALLOWLIST (TCP/443 + DNS-preceded + throttle_bps_limit + proxy DNS) */
    pol.band = CURATED_ALLOWLIST;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, dns_proxy, 53U, 0U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, evil_dns, 53U, 0U, 0U, 0U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 1U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_PASS);
    /* Allowlisted TCP/443 without DNS-preceded drops as raw IP */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 1U, 0U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_RAW_IP_BAND2);
    /* Allowlisted IP on non-443/non-TCP (e.g. TCP/80, UDP/443, TCP/22, ICMP) drops */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 80U, 1U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_NON_WEB_PORT);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, web_ip, 443U, 1U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_NON_WEB_PORT);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 1U, web_ip, 0U, 0U, 0U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    /* Band 2 throttle_bps_limit check */
    enf.passed_bytes_ewma = 200000ULL << REO_EWMA_FP_SHIFT;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 6U, web_ip, 443U, 0U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_THROTTLE_BPS);
    enf.passed_bytes_ewma = 0ULL;

    /* Band 3: CUT_AND_ESCALATE */
    pol.band = CUT_AND_ESCALATE;
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, dns_proxy, 53U, 0U, 1U, 1U, 0U, 0U,
                                       &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_CUT_AND_ESCALATE);

    printf("[PASS] test_four_band_policy_and_security_fixes\n");
}

static void test_packet_parser_fragments_and_non_ipv4(void)
{
    __u8 buf[128];
    struct reo_parsed_pkt pkt;

    /* 1. Valid Ethernet + IPv4 + TCP SYN to 443 */
    memset(buf, 0, sizeof(buf));
    struct ethhdr *eth = (struct ethhdr *)buf;
    eth->h_proto = reo_htons(ETH_P_IP);
    struct iphdr *iph = (struct iphdr *)(eth + 1);
    iph->version = 4;
    iph->ihl = 5;
    iph->protocol = IPPROTO_TCP;
    iph->daddr = 0x8C527904U;
    struct tcphdr *tcph = (struct tcphdr *)(iph + 1);
    tcph->dest = reo_htons(443U);
    ((__u8 *)tcph)[13] = 0x02U; /* SYN */

    ASSERT_TRUE(reo_parse_pkt(buf, buf + sizeof(*eth) + sizeof(*iph) + sizeof(*tcph),
                              &pkt) == REO_PARSE_OK_IP4);
    ASSERT_TRUE(pkt.dst_port == 443U);
    ASSERT_TRUE(pkt.is_new_syn == 1U);

    /* 2. Non-initial IPv4 fragment (frag_off != 0) must return REO_PARSE_FRAGMENT */
    iph->frag_off = reo_htons(0x0010U);
    ASSERT_TRUE(reo_parse_pkt(buf, buf + sizeof(*eth) + sizeof(*iph) + sizeof(*tcph),
                              &pkt) == REO_PARSE_FRAGMENT);
    ASSERT_TRUE(pkt.dst_port == 0U);
    ASSERT_TRUE(pkt.is_new_syn == 0U);
    iph->frag_off = 0U;

    /* 3. Truncated L4 TCP header -> REO_PARSE_MALFORMED */
    ASSERT_TRUE(reo_parse_pkt(buf, buf + sizeof(*eth) + sizeof(*iph) + 4,
                              &pkt) == REO_PARSE_MALFORMED);

    /* 4. IPv6 -> REO_PARSE_NON_IP4 */
    eth->h_proto = reo_htons(ETH_P_IPV6);
    ASSERT_TRUE(reo_parse_pkt(buf, buf + sizeof(buf), &pkt) == REO_PARSE_NON_IP4);

    /* 5. QinQ double VLAN -> REO_PARSE_NON_IP4 */
    eth->h_proto = reo_htons(ETH_P_8021AD);
    struct reo_vlan_hdr *vh = (struct reo_vlan_hdr *)(eth + 1);
    vh->h_vlan_encapsulated_proto = reo_htons(ETH_P_8021Q);
    ASSERT_TRUE(reo_parse_pkt(buf, buf + sizeof(buf), &pkt) == REO_PARSE_NON_IP4);

    /* 6. ARP -> REO_PARSE_ARP */
    eth->h_proto = reo_htons(ETH_P_ARP);
    ASSERT_TRUE(reo_parse_pkt(buf, buf + sizeof(*eth) + 28, &pkt) == REO_PARSE_ARP);

    printf("[PASS] test_packet_parser_fragments_and_non_ipv4\n");
}

static void test_global_enforce_no_self_throttle_and_udp_decay(void)
{
    const __be32 web_ip = 0x8C527904U;
    struct vm_sketch sk = {0};
    struct vm_enforce_state enf = {0};
    struct vm_policy pol = {
        .band = THROTTLE_WEB_ONLY,
        .max_tcp_udp_conns = 10U,
        .bucket_threshold = 256U,
        .bucket_decay_per_sec = 64U,
        .throttle_bps_limit = 800000ULL, /* 800 Kbps = 100 KB/s */
        .dns_proxy_ip = 0x0100000AU,
        ._pad = 0U,
    };
    __u32 reason = 0U;
    __u64 t = 1000000000ULL;
    reo_enforce_maybe_decay(&enf, t);

    /*
     * VULN-035 regression: 500 dropped packets (e.g. non-web port 3333) inflate
     * sk.egress_bytes_ewma, but MUST NOT inflate enf.passed_bytes_ewma.
     */
    for (int i = 0; i < 500; i++) {
        t += 1000000ULL; /* 1 ms apart = 1.2 MB/s of DROPPED attempts */
        reo_enforce_maybe_decay(&enf, t);
        reo_sketch_record_pkt(&sk, t, 1200U, web_ip, 3333U, 6U, 0x10U, 1U, 0U, 0U);
        enum reo_action act = reo_eval_egress_policy(
            &pol, &enf, 6U, web_ip, 3333U, 0U, 0U, 0U, 0U, 0U, &reason);
        ASSERT_TRUE(act == REO_ACT_DROP);
        ASSERT_TRUE(reason == REO_DROP_NON_WEB_PORT);
        /* Note: reo_enforce_confirm_pass NOT called on DROP */
    }
    ASSERT_TRUE((sk.egress_bytes_ewma >> REO_EWMA_FP_SHIFT) > 100000ULL);
    ASSERT_TRUE(enf.passed_bytes_ewma == 0ULL);

    /* Subsequent valid HTTPS packet passes immediately (no self-throttle lockout). */
    t += 1000000ULL;
    reo_enforce_maybe_decay(&enf, t);
    enum reo_action ok_act = reo_eval_egress_policy(
        &pol, &enf, 6U, web_ip, 443U, 0U, 1U, 0U, 0U, 0U, &reason);
    ASSERT_TRUE(ok_act == REO_ACT_PASS);
    reo_enforce_confirm_pass(&enf, 1200U, 0U, 0U);
    ASSERT_TRUE(enf.passed_bytes_ewma == (1200ULL << REO_EWMA_FP_SHIFT));

    /*
     * VULN-034 regression (part A): UDP destinations decay over time instead
     * of permanently locking out QUIC/NTP.
     */
    for (int i = 0; i < 10; i++) {
        t += 1000000ULL;
        reo_enforce_maybe_decay(&enf, t);
        ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, web_ip + (__u32)i, 443U,
                                           1U, 1U, 0U, 0U, 0U, &reason) == REO_ACT_PASS);
        reo_enforce_confirm_pass(&enf, 100U, 0U, 1U);
    }
    ASSERT_TRUE((enf.udp_dst_ewma >> REO_EWMA_FP_SHIFT) == 10U);
    /* 11th new UDP destination immediately hits conn cap */
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, web_ip + 99U, 443U,
                                       1U, 1U, 0U, 0U, 0U, &reason) == REO_ACT_DROP);
    ASSERT_TRUE(reason == REO_DROP_CONN_CAP);

    /* After 6 seconds idle, udp_dst_ewma decays to 0 -> new UDP flows pass again */
    t += 6000000000ULL;
    reo_enforce_maybe_decay(&enf, t);
    ASSERT_TRUE(enf.udp_dst_ewma == 0U);
    ASSERT_TRUE(reo_eval_egress_policy(&pol, &enf, 17U, web_ip + 99U, 443U,
                                       1U, 1U, 0U, 0U, 0U, &reason) == REO_ACT_PASS);

    /*
     * VULN-034 regression (part B): Cross-CPU TCP SYN + ingress FIN/RST
     * lifecycle updates active_tcp_conns without underflow or SYN|FIN spoof.
     */
    reo_enforce_confirm_pass(&enf, 64U, 1U, 0U);
    ASSERT_TRUE(enf.active_tcp_conns == 1U);
    /* Spoofed SYN|FIN and SYN|RST ignored */
    reo_enforce_on_tcp_close(&enf, 0x03U);
    reo_enforce_on_tcp_close(&enf, 0x06U);
    ASSERT_TRUE(enf.active_tcp_conns == 1U);
    /* Valid FIN from ingress decrements to 0 */
    reo_enforce_on_tcp_close(&enf, 0x01U);
    ASSERT_TRUE(enf.active_tcp_conns == 0U);
    /* Extra RST at 0 never underflows */
    reo_enforce_on_tcp_close(&enf, 0x04U);
    ASSERT_TRUE(enf.active_tcp_conns == 0U);

    printf("[PASS] test_global_enforce_no_self_throttle_and_udp_decay\n");
}

int main(void)
{
    test_struct_layout_and_abi();
    test_hll_cardinality_accuracy();
    test_leaky_bucket_overflow_and_decay();
    test_ewma_steady_state_high_pps();
    test_ewma_iat_variance_and_decay();
    test_ingress_icmp_and_conn_lifecycle();
    test_four_band_policy_and_security_fixes();
    test_packet_parser_fragments_and_non_ipv4();
    test_global_enforce_no_self_throttle_and_udp_decay();
    printf("ALL BPF SKETCH MATH TESTS PASSED.\n");
    return 0;
}
