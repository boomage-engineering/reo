/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Tier 0 tc fallback programs for kernels/interfaces without native XDP:
 * - reo_tc_egress: VM egress (host-side tap/veth tc ingress) with full 4-band enforcement.
 * - reo_tc_ingress: VM ingress (host-side tap/veth tc egress) updating ingress & ICMP/SYN-ACK sketches.
 */

#include <linux/pkt_cls.h>
#include "reo_bpf_core.h"

#define REO_TC_PULL_LEN 96U

REO_INLINE void
reo_tc_pull_headers(struct __sk_buff *skb)
{
    __u32 pull_len = (skb->len < REO_TC_PULL_LEN) ? skb->len : REO_TC_PULL_LEN;
    if (pull_len > 0U &&
        (__u32)((long)skb->data_end - (long)skb->data) < pull_len) {
        bpf_skb_pull_data(skb, pull_len);
    }
}

SEC("tc")
int reo_tc_egress(struct __sk_buff *skb)
{
    reo_tc_pull_headers(skb);

    const void *data = (const void *)(long)skb->data;
    const void *data_end = (const void *)(long)skb->data_end;

    __u32 pkt_len = skb->len;
    if (pkt_len == 0U && data_end > data)
        pkt_len = (__u32)((long)data_end - (long)data);

    enum reo_action act = reo_process_egress_pkt(
        data, data_end, skb->ifindex, pkt_len);

    return (act == REO_ACT_DROP) ? TC_ACT_SHOT : TC_ACT_OK;
}

SEC("tc")
int reo_tc_ingress(struct __sk_buff *skb)
{
    reo_tc_pull_headers(skb);

    const void *data = (const void *)(long)skb->data;
    const void *data_end = (const void *)(long)skb->data_end;

    if (data >= data_end)
        return TC_ACT_OK;

    __u32 pkt_len = skb->len;
    if (pkt_len == 0U)
        pkt_len = (__u32)((long)data_end - (long)data);

    reo_process_ingress_pkt(data, data_end, skb->ifindex, pkt_len);
    return TC_ACT_OK;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
