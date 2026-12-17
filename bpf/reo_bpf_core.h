/* SPDX-License-Identifier: Apache-2.0 */
#ifndef REO_BPF_CORE_H
#define REO_BPF_CORE_H

/*
 * Shared eBPF map definitions, packet L2/L3/L4 parsing, O(1) sketch updates,
 * and 4-band graduated enforcement pipeline shared by reo_xdp.bpf.c and
 * reo_tc_egress.bpf.c.
 */

#include "bpf_compat.h"
#include "reo_common.h"
#include "reo_sketch_math.h"

/* Per-VM O(1) per-CPU LRU feature sketches polled every 5-15 s by Tier 1 collector. */
struct {
    __uint(type, BPF_MAP_TYPE_LRU_PERCPU_HASH);
    __uint(max_entries, REO_MAX_VMS);
    __type(key, __u32);
    __type(value, struct vm_sketch);
} vm_sketch_map SEC(".maps");

/* Global cross-CPU per-VM enforcement state (prevents N*CPU bypass & drop self-lockout). */
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, REO_MAX_VMS);
    __type(key, __u32);
    __type(value, struct vm_enforce_state);
} vm_enforce_state_map SEC(".maps");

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

/* Emit rate-limited (100 ms cooldown per VM) drop alert without shipping packet payload. */
REO_INLINE void
reo_emit_drop_event_rl(struct vm_sketch *sketch,
                       __u64 now_ns,
                       __u32 vm_id,
                       __be32 dst_ip,
                       __u16 dst_port,
                       __u8 proto,
                       __u8 band,
                       __u32 reason)
{
    if (sketch) {
        if (sketch->last_drop_event_ns != 0ULL &&
            now_ns < sketch->last_drop_event_ns + REO_DROP_EVENT_COOLDOWN_NS) {
            return;
        }
        sketch->last_drop_event_ns = now_ns;
    }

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

REO_INLINE struct vm_sketch *
reo_lookup_or_init_sketch(__u32 vm_id)
{
    struct vm_sketch *sketch = bpf_map_lookup_elem(&vm_sketch_map, &vm_id);
    if (!sketch) {
        struct vm_sketch init_sk = {};
        bpf_map_update_elem(&vm_sketch_map, &vm_id, &init_sk, BPF_NOEXIST);
        sketch = bpf_map_lookup_elem(&vm_sketch_map, &vm_id);
    }
    return sketch;
}

REO_INLINE struct vm_enforce_state *
reo_lookup_or_init_enforce(__u32 vm_id, __u64 now_ns)
{
    struct vm_enforce_state *enf =
        bpf_map_lookup_elem(&vm_enforce_state_map, &vm_id);
    if (!enf) {
        struct vm_enforce_state init_enf = {
            .passed_bytes_ewma = 0ULL,
            .last_decay_ns = now_ns,
            .active_tcp_conns = 0U,
            .udp_dst_ewma = 0U,
        };
        bpf_map_update_elem(&vm_enforce_state_map, &vm_id, &init_enf,
                            BPF_NOEXIST);
        enf = bpf_map_lookup_elem(&vm_enforce_state_map, &vm_id);
    }
    return enf;
}

REO_INLINE enum reo_action
reo_process_egress_pkt(const void *data,
                       const void *data_end,
                       __u32 ifindex,
                       __u32 pkt_len)
{
    __u32 vm_id = reo_resolve_vm_id(ifindex);
    __u64 now_ns = bpf_ktime_get_ns();

    const struct vm_policy *pol = bpf_map_lookup_elem(&vm_policy_map, &vm_id);
    __u32 band = pol ? pol->band : (__u32)FULL_EGRESS;
    __u8 is_restricted = (band != (__u32)FULL_EGRESS) ? 1U : 0U;

    /* Fast-path kill switch for CUT_AND_ESCALATE before L3/L4 parsing. */
    if (unlikely(band == (__u32)CUT_AND_ESCALATE)) {
        struct vm_sketch *sk = bpf_map_lookup_elem(&vm_sketch_map, &vm_id);
        if (sk)
            sk->dropped_pkts += 1U;
        reo_emit_drop_event_rl(sk, now_ns, vm_id, 0U, 0U, 0U,
                               (__u8)CUT_AND_ESCALATE,
                               REO_DROP_CUT_AND_ESCALATE);
        return REO_ACT_DROP;
    }

    struct reo_parsed_pkt pkt;
    enum reo_parse_status pst = reo_parse_pkt(data, data_end, &pkt);

    if (pst == REO_PARSE_ARP)
        return REO_ACT_PASS;

    if (pst == REO_PARSE_NON_IP4 || pst == REO_PARSE_MALFORMED) {
        if (is_restricted) {
            struct vm_sketch *sk = bpf_map_lookup_elem(&vm_sketch_map, &vm_id);
            if (sk)
                sk->dropped_pkts += 1U;
            reo_emit_drop_event_rl(sk, now_ns, vm_id, 0U, 0U, 0U, (__u8)band,
                                   REO_DROP_MALFORMED_OR_NON_IP4);
            return REO_ACT_DROP;
        }
        return REO_ACT_PASS;
    }

    if (pst == REO_PARSE_FRAGMENT && is_restricted) {
        struct vm_sketch *sk = bpf_map_lookup_elem(&vm_sketch_map, &vm_id);
        if (sk)
            sk->dropped_pkts += 1U;
        reo_emit_drop_event_rl(sk, now_ns, vm_id, pkt.dst_ip, 0U, pkt.proto,
                               (__u8)band, REO_DROP_FRAGMENT);
        return REO_ACT_DROP;
    }

    /* Even if sketch/enforce lookup returns NULL, still run policy enforcement. */
    struct vm_sketch *sketch = reo_lookup_or_init_sketch(vm_id);
    struct vm_enforce_state *enf = reo_lookup_or_init_enforce(vm_id, now_ns);
    reo_enforce_maybe_decay(enf, now_ns);

    /* Check DNS-proxy resolved IP map with TTL check. */
    __u8 is_dns_preceded = 0U;
    struct dns_ip_key dkey = {
        .vm_id = vm_id,
        .resolved_ip = pkt.dst_ip,
    };
    struct dns_ip_val *dval =
        bpf_map_lookup_elem(&vm_dns_resolved_ip_map, &dkey);
    if (dval && (dval->expires_ns == 0ULL || now_ns <= dval->expires_ns))
        is_dns_preceded = 1U;

    /* Update O(1) feature sketch (zero packet shipping). */
    if (sketch) {
        reo_sketch_record_pkt(sketch, now_ns, pkt_len, pkt.dst_ip, pkt.dst_port,
                              pkt.proto, pkt.tcp_flags, 1U, is_dns_preceded,
                              pkt.is_icmp_unreach);
    }
    if (pst == REO_PARSE_OK_IP4 && pkt.proto == IPPROTO_TCP)
        reo_enforce_on_tcp_close(enf, pkt.tcp_flags);

    /* Update per-(vm_id, dst_ip) lazy-decay leaky bucket. */
    __u8 bucket_overflow = 0U;
    __u8 is_new_udp_dst = 0U;
    __u32 thresh = pol ? pol->bucket_threshold : 0U;
    __u32 decay = pol ? pol->bucket_decay_per_sec : 0U;
    struct leaky_bucket_key lb_key = {
        .vm_id = vm_id,
        .dst_ip = pkt.dst_ip,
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
        if (pst == REO_PARSE_OK_IP4 && pkt.proto == IPPROTO_UDP &&
            pkt.dst_port != 53U) {
            is_new_udp_dst = 1U;
        }
        if (sketch && sketch->max_bucket_level < 1U)
            sketch->max_bucket_level = 1U;
    } else {
        bucket_overflow = reo_leaky_bucket_update(lb, now_ns, thresh, decay);
        if (sketch) {
            if (lb->tokens > sketch->max_bucket_level)
                sketch->max_bucket_level = lb->tokens;
            if (bucket_overflow)
                sketch->leaky_bucket_overflows += 1U;
        }
    }

    /* Check destination blocklist & curated allowlist. */
    struct allowlist_ip_key ip_key = { .ip = pkt.dst_ip };
    __u8 is_blocklisted =
        (bpf_map_lookup_elem(&dst_blocklist_map, &ip_key) != (void *)0) ? 1U : 0U;
    __u8 is_allowlisted =
        (bpf_map_lookup_elem(&curated_allowlist_map, &ip_key) != (void *)0) ? 1U : 0U;

    __u8 is_new_flow = (pkt.is_new_syn || is_new_udp_dst) ? 1U : 0U;
    __u32 drop_reason = REO_DROP_NONE;
    enum reo_action act = reo_eval_egress_policy(
        pol, enf, pkt.proto, pkt.dst_ip, pkt.dst_port, is_new_flow,
        is_dns_preceded, is_allowlisted, is_blocklisted, bucket_overflow,
        &drop_reason);

    if (act == REO_ACT_PASS) {
        reo_enforce_confirm_pass(enf, pkt_len, pkt.is_new_syn, is_new_udp_dst);
        reo_sketch_confirm_egress_pass(sketch, is_new_flow);
    } else {
        if (sketch)
            sketch->dropped_pkts += 1U;
        reo_emit_drop_event_rl(sketch, now_ns, vm_id, pkt.dst_ip, pkt.dst_port,
                               pkt.proto, (__u8)band, drop_reason);
    }

    return act;
}

/*
 * Paired VM ingress handler (attached to host-side tap/veth tc egress = VM ingress).
 * Populates ingress_bytes_ewma, ingress_pkts_ewma, syn_ack_cnt, rst_cnt, icmp_unreach_cnt,
 * and updates global cross-CPU active_tcp_conns on inbound FIN/RST.
 */
REO_INLINE enum reo_action
reo_process_ingress_pkt(const void *data,
                        const void *data_end,
                        __u32 ifindex,
                        __u32 pkt_len)
{
    struct reo_parsed_pkt pkt;
    enum reo_parse_status pst = reo_parse_pkt(data, data_end, &pkt);
    if (pst != REO_PARSE_OK_IP4 && pst != REO_PARSE_FRAGMENT)
        return REO_ACT_PASS;

    __u32 vm_id = reo_resolve_vm_id(ifindex);
    struct vm_sketch *sketch = reo_lookup_or_init_sketch(vm_id);
    if (sketch) {
        __u64 now_ns = bpf_ktime_get_ns();
        reo_sketch_record_pkt(sketch, now_ns, pkt_len, pkt.src_ip, pkt.src_port,
                              pkt.proto, pkt.tcp_flags, 0U, 0U,
                              pkt.is_icmp_unreach);
    }
    if (pst == REO_PARSE_OK_IP4 && pkt.proto == IPPROTO_TCP) {
        struct vm_enforce_state *enf =
            bpf_map_lookup_elem(&vm_enforce_state_map, &vm_id);
        reo_enforce_on_tcp_close(enf, pkt.tcp_flags);
    }

    return REO_ACT_PASS;
}

#endif /* REO_BPF_CORE_H */
