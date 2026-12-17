/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Tier 0 XDP program attached to host-side tap/veth ingress (= VM egress).
 * Performs O(1) per-packet feature sketch updates and 4-band enforcement
 * without shipping raw packets to userspace.
 */

#include "reo_bpf_core.h"

SEC("xdp")
int reo_xdp_egress(struct xdp_md *ctx)
{
    const void *data = (const void *)(long)ctx->data;
    const void *data_end = (const void *)(long)ctx->data_end;

    if (data >= data_end)
        return XDP_PASS;

    __u32 pkt_len = (__u32)((long)data_end - (long)data);
    enum reo_action act = reo_process_egress_pkt(
        data, data_end, ctx->ingress_ifindex, pkt_len);

    return (act == REO_ACT_DROP) ? XDP_DROP : XDP_PASS;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
