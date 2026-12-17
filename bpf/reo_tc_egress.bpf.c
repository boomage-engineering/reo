/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Tier 0 tc egress fallback program for kernels/interfaces without native XDP.
 * Uses identical O(1) feature sketch updates and 4-band enforcement logic.
 */

#include <linux/pkt_cls.h>
#include "reo_bpf_core.h"

SEC("tc")
int reo_tc_egress(struct __sk_buff *skb)
{
    const void *data = (const void *)(long)skb->data;
    const void *data_end = (const void *)(long)skb->data_end;

    if (data >= data_end)
        return TC_ACT_OK;

    __u32 pkt_len = skb->len;
    if (pkt_len == 0U)
        pkt_len = (__u32)((long)data_end - (long)data);

    enum reo_action act = reo_process_egress_pkt(
        data, data_end, skb->ifindex, pkt_len);

    return (act == REO_ACT_DROP) ? TC_ACT_SHOT : TC_ACT_OK;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
