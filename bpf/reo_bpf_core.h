/* SPDX-License-Identifier: Apache-2.0 */
#ifndef REO_BPF_CORE_H
#define REO_BPF_CORE_H

/*
 * Shared eBPF map definitions, packet L2/L3/L4 parser, O(1) sketch updater,
 * and 4-band graduated enforcement pipeline shared by reo_xdp.bpf.c and
 * reo_tc_egress.bpf.c.
 */

#include <linux/if_ether.h>
#include <linux/in.h>
#include <linux/ip.h>
#include <linux/tcp.h>
#include <linux/udp.h>

#include "bpf_compat.h"
#include "reo_common.h"
#include "reo_sketch_math.h"

#ifndef ETH_P_8021AD
#define ETH_P_8021AD 0x88A8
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

struct vlan_hdr_min {
    __be16 h_vlan_TCI;
    __be16 h_vlan_encapsulated_proto;
};

/* Per-VM O(1) feature sketches polled every 5-15 s by Tier 1 collector. */
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, REO_MAX_VMS);
    __type(key, __u32);
    __type(value, struct vm_sketch);
} vm_sketch_map SEC(".maps");

/* Per-VM 4-band graduated policy & connection/bucket thresholds. */
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, REO_MAX_VMS);
    __type(key, __u32);
    __type(value, struct vm_policy);
} vm_policy_map SEC(".maps");

/* Optional host tap/veth ifindex -> vm_id mapping (falls back to ifindex). */
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, REO_MAX_VMS);
    __type(key, __u32);
    __type(value, __u32);
} ifindex_vm_map SEC(".maps");

/* Per-(vm_id, dst_ip) lazy-decay leaky bucket (LRU prevents exhaustion DoS). */
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, REO_MAX_LEAKY_BUCKETS);
    __type(key, struct leaky_bucket_key);
    __type(value, struct leaky_bucket_val);
} vm_dst_leaky_bucket_map SEC(".maps");

/* DNS-proxy resolved IP cache with TTL for O(1) direct-to-IP correlation. */
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, REO_MAX_DNS_IPS);
    __type(key, struct dns_ip_key);
    __type(value, struct dns_ip_val);
} vm_dns_resolved_ip_map SEC(".maps");

/* Curated allowlist IPs (PyPI, npm, GitHub, Docker Hub, cloud/LLM APIs). */
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, REO_MAX_ALLOWLIST_IPS);
    __type(key, struct allowlist_ip_key);
    __type(value, __u32);
} curated_allowlist_map SEC(".maps");

/* Destination blocklist IPs (LRU bounded). */
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, REO_MAX_BLOCKLIST_IPS);
    __type(key, struct allowlist_ip_key);
    __type(value, __u32);
} dst_blocklist_map SEC(".maps");

/* Compact drop/escalation metadata ringbuf (zero raw packet shipping). */
struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, REO_RINGBUF_BYTES);
} reo_events SEC(".maps");

REO_INLINE void
reo_emit_drop_event(__u64 now_ns,
                    __u32 vm_id,
                    __u32 dst_ip,
                    __u16 dst_port,
                    __u8 proto,
                    __u8 band,
                    __u32 reason)
{
    struct reo_drop_event *ev =
        bpf_ringbuf_reserve(&reo_events, sizeof(*ev), 0);
    if (!ev)
        return;

    ev->ts_ns = now_ns;
    ev->vm_id = vm_id;
    ev->dst_ip = dst_ip;
    ev->dst_port = dst_port;
    ev->proto = proto;
    ev->band = band;
    ev->reason = reason;
    bpf_ringbuf_submit(ev, 0);
}

REO_INLINE __u32
reo_resolve_vm_id(__u32 ifindex)
{
    __u32 *mapped = bpf_map_lookup_elem(&ifindex_vm_map, &ifindex);
    if (mapped)
        return *mapped;
    return ifindex;
}

REO_INLINE enum reo_action
reo_process_egress_pkt(const void *data,
                       const void *data_end,
                       __u32 ifindex,
                       __u32 pkt_len)
{
    const struct ethhdr *eth = data;
    if ((const void *)(eth + 1) > data_end)
        return REO_ACT_PASS;

    __u32 vm_id = reo_resolve_vm_id(ifindex);
    __u64 now_ns = bpf_ktime_get_ns();

    const struct vm_policy *pol = bpf_map_lookup_elem(&vm_policy_map, &vm_id);

    /* Fast-path kill switch for CUT_AND_ESCALATE before L3/L4 parsing. */
    if (unlikely(pol && pol->band == (__u32)CUT_AND_ESCALATE)) {
        struct vm_sketch *sk = bpf_map_lookup_elem(&vm_sketch_map, &vm_id);
        if (sk)
            sk->dropped_pkts += 1U;
        reo_emit_drop_event(now_ns, vm_id, 0U, 0U, 0U,
                            (__u8)CUT_AND_ESCALATE, REO_DROP_CUT_AND_ESCALATE);
        return REO_ACT_DROP;
    }

    __u16 h_proto = eth->h_proto;
    const void *l3 = (const void *)(eth + 1);

    /* Handle optional single 802.1Q / 802.1AD VLAN tag. */
    if (h_proto == bpf_htons(ETH_P_8021Q) ||
        h_proto == bpf_htons(ETH_P_8021AD)) {
        const struct vlan_hdr_min *vh = l3;
        if ((const void *)(vh + 1) > data_end)
            return REO_ACT_PASS;
        h_proto = vh->h_vlan_encapsulated_proto;
        l3 = (const void *)(vh + 1);
    }

    if (h_proto != bpf_htons(ETH_P_IP))
        return REO_ACT_PASS;

    const struct iphdr *iph = l3;
    if ((const void *)(iph + 1) > data_end)
        return REO_ACT_PASS;

    __u32 ihl_len = (__u32)iph->ihl * 4U;
    if (ihl_len < sizeof(*iph) || ihl_len > 60U)
        return REO_ACT_PASS;

    const void *l4 = (const void *)iph + ihl_len;
    if (l4 > data_end)
        return REO_ACT_PASS;

    __u32 dst_ip = iph->daddr;
    __u8 proto = iph->protocol;
    __u16 dst_port = 0U;
    __u8 tcp_flags = 0U;
    __u8 is_new_syn = 0U;
    __u8 is_icmp_unreach = 0U;

    if (proto == IPPROTO_TCP) {
        const struct tcphdr *tcph = l4;
        if ((const void *)(tcph + 1) > data_end)
            return REO_ACT_PASS;
        dst_port = bpf_ntohs(tcph->dest);
        tcp_flags = ((const __u8 *)tcph)[13];
        is_new_syn = ((tcp_flags & 0x12U) == 0x02U) ? 1U : 0U;
    } else if (proto == IPPROTO_UDP) {
        const struct udphdr *udph = l4;
        if ((const void *)(udph + 1) > data_end)
            return REO_ACT_PASS;
        dst_port = bpf_ntohs(udph->dest);
    } else if (proto == IPPROTO_ICMP) {
        const struct reo_icmphdr *icmph = l4;
        if ((const void *)(icmph + 1) > data_end)
            return REO_ACT_PASS;
        if (icmph->type == REO_ICMP_DEST_UNREACH)
            is_icmp_unreach = 1U;
    }

    struct vm_sketch *sketch = bpf_map_lookup_elem(&vm_sketch_map, &vm_id);
    if (!sketch) {
        struct vm_sketch init_sk = {};
        bpf_map_update_elem(&vm_sketch_map, &vm_id, &init_sk, BPF_NOEXIST);
        sketch = bpf_map_lookup_elem(&vm_sketch_map, &vm_id);
        if (!sketch)
            return REO_ACT_PASS;
    }

    /* Check DNS-proxy resolved IP map with TTL check. */
    __u8 is_dns_preceded = 0U;
    struct dns_ip_key dkey = {
        .vm_id = vm_id,
        .resolved_ip = dst_ip,
    };
    struct dns_ip_val *dval =
        bpf_map_lookup_elem(&vm_dns_resolved_ip_map, &dkey);
    if (dval && (dval->expires_ns == 0ULL || now_ns <= dval->expires_ns))
        is_dns_preceded = 1U;

    /* Update O(1) feature sketch (zero packet shipping). */
    reo_sketch_record_pkt(sketch, now_ns, pkt_len, dst_ip, dst_port, proto,
                          tcp_flags, 1U, is_dns_preceded, is_icmp_unreach);

    /* Update per-(vm_id, dst_ip) lazy-decay leaky bucket. */
    __u8 bucket_overflow = 0U;
    __u32 thresh = pol ? pol->bucket_threshold : 0U;
    __u32 decay = pol ? pol->bucket_decay_per_sec : 0U;
    struct leaky_bucket_key lb_key = {
        .vm_id = vm_id,
        .dst_ip = dst_ip,
    };
    struct leaky_bucket_val *lb =
        bpf_map_lookup_elem(&vm_dst_leaky_bucket_map, &lb_key);
    if (!lb) {
        struct leaky_bucket_val init_lb = {
            .last_ts_ns = now_ns,
            .tokens = 1U,
            ._pad = 0U,
        };
        bpf_map_update_elem(&vm_dst_leaky_bucket_map, &lb_key, &init_lb,
                            BPF_ANY);
        if (sketch->max_bucket_level < 1U)
            sketch->max_bucket_level = 1U;
    } else {
        bucket_overflow = reo_leaky_bucket_update(lb, now_ns, thresh, decay);
        if (lb->tokens > sketch->max_bucket_level)
            sketch->max_bucket_level = lb->tokens;
        if (bucket_overflow)
            sketch->leaky_bucket_overflows += 1U;
    }

    /* Check destination blocklist & curated allowlist. */
    struct allowlist_ip_key ip_key = { .ip = dst_ip };
    __u8 is_blocklisted =
        (bpf_map_lookup_elem(&dst_blocklist_map, &ip_key) != (void *)0) ? 1U : 0U;
    __u8 is_allowlisted =
        (bpf_map_lookup_elem(&curated_allowlist_map, &ip_key) != (void *)0) ? 1U : 0U;

    __u32 drop_reason = REO_DROP_NONE;
    enum reo_action act = reo_eval_egress_policy(
        pol, sketch, proto, dst_port, is_new_syn, is_dns_preceded,
        is_allowlisted, is_blocklisted, bucket_overflow, &drop_reason);

    if (act == REO_ACT_DROP) {
        sketch->dropped_pkts += 1U;
        __u8 band = pol ? (__u8)pol->band : (__u8)FULL_EGRESS;
        reo_emit_drop_event(now_ns, vm_id, dst_ip, dst_port, proto, band,
                            drop_reason);
    }

    return act;
}

#endif /* REO_BPF_CORE_H */
