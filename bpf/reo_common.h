/* SPDX-License-Identifier: Apache-2.0 */
#ifndef REO_COMMON_H
#define REO_COMMON_H

/*
 * Shared C ABI structs for Tier 0 eBPF sketches and userspace polling (ctypes/struct).
 * All structs use fixed-width __u32/__u64/__be32 fields with explicit padding so
 * sizeof() and field offsets are identical across BPF and x86_64/arm64 userspace.
 */

#include <linux/types.h>

#define REO_HLL_REG_BYTES 32
#define REO_HLL_NUM_REGS  64 /* 64 x 4-bit registers packed in 32 bytes */

/* Fixed-point shift for EWMA byte/packet counters (Q8 = x256). */
#define REO_EWMA_FP_SHIFT 8

/* Default leaky-bucket limits when no policy is explicitly provisioned. */
#define REO_DEFAULT_BUCKET_THRESHOLD     256U
#define REO_DEFAULT_BUCKET_DECAY_PER_SEC 64U

/* Minimum interval between ringbuf drop notifications per VM (100 ms). */
#define REO_DROP_EVENT_COOLDOWN_NS 100000000ULL

/* Map capacities (bounded LRU prevents VM map-exhaustion DoS). */
#define REO_MAX_VMS              4096
#define REO_MAX_LEAKY_BUCKETS    65536
#define REO_MAX_DNS_IPS          65536
#define REO_MAX_ALLOWLIST_IPS    4096
#define REO_MAX_BLOCKLIST_IPS    16384
#define REO_RINGBUF_BYTES        (256 * 1024)

/* 4-band graduated enforcement policy driven by Tier 1 EMA Trust T_t. */
enum reo_enforcement_band {
    FULL_EGRESS       = 0, /* T_t > 0.7: full egress (safety fuses still active) */
    THROTTLE_WEB_ONLY = 1, /* 0.4 < T_t <= 0.7: throttle + TCP 80/443 + UDP 443 + proxy DNS */
    CURATED_ALLOWLIST = 2, /* 0.2 < T_t <= 0.4: curated allowlist (TCP 80/443, UDP 443) + proxy DNS */
    CUT_AND_ESCALATE  = 3  /* T_t <= 0.2: drop all egress and trigger Tier 2 */
};

/* Enforcement action returned by shared policy evaluation. */
enum reo_action {
    REO_ACT_PASS = 0,
    REO_ACT_DROP = 1
};

/* Drop reasons reported in compact ringbuf metadata alerts (zero raw packets). */
enum reo_drop_reason {
    REO_DROP_NONE                 = 0,
    REO_DROP_CUT_AND_ESCALATE     = 1,
    REO_DROP_BLOCKLIST_HIT        = 2,
    REO_DROP_LEAKY_BUCKET         = 3,
    REO_DROP_CONN_CAP             = 4,
    REO_DROP_RAW_IP_BAND2         = 5,
    REO_DROP_NON_WEB_PORT         = 6,
    REO_DROP_THROTTLE_BPS         = 7,
    REO_DROP_NOT_ALLOWLISTED      = 8,
    REO_DROP_MALFORMED_OR_NON_IP4 = 9,
    REO_DROP_FRAGMENT             = 10
};

/*
 * Per-VM O(1) feature sketch maintained in vm_sketch_map (BPF_MAP_TYPE_LRU_PERCPU_HASH).
 * Layout: 10 x __u64 (80B) + 10 x __u32 (40B) + 32 x __u8 (32B) = 152 bytes.
 * Zero implicit compiler padding.
 */
struct vm_sketch {
    /* Exponentially decayed fixed-point counters (Q8 fixed-point: divide by 256). */
    __u64 egress_bytes_ewma;       /* offset 0 */
    __u64 ingress_bytes_ewma;      /* offset 8 */
    __u64 egress_pkts_ewma;        /* offset 16 */
    __u64 ingress_pkts_ewma;       /* offset 24 */
    __u64 small_egress_pkts_ewma;  /* offset 32: packets < 100 bytes (Crypto-Aegis) */

    /* Inter-arrival timing, EWMA decay clock, and ringbuf alert cooldown. */
    __u64 last_pkt_ns;             /* offset 40 */
    __u64 last_decay_ns;           /* offset 48: tick-aligned EWMA decay timestamp */
    __u64 iat_mean_us_ewma;        /* offset 56 */
    __u64 iat_var_us_ewma;         /* offset 64 */
    __u64 last_drop_event_ns;      /* offset 72 */

    /* Handshake, failure, DNS correlation, and safety-fuse counters. */
    __u32 syn_cnt;                 /* offset 80 */
    __u32 syn_ack_cnt;             /* offset 84 */
    __u32 rst_cnt;                 /* offset 88 */
    __u32 icmp_unreach_cnt;        /* offset 92 */
    __u32 raw_ip_conns;            /* offset 96 */
    __u32 dns_preceded_conns;      /* offset 100 */
    __u32 leaky_bucket_overflows;  /* offset 104 */
    __u32 max_bucket_level;        /* offset 108 */
    __u32 active_tcp_udp_conns;    /* offset 112 */
    __u32 dropped_pkts;            /* offset 116 */

    /* 64 x 4-bit HyperLogLog registers for unique (dst_ip, dst_port) cardinality. */
    __u8 hll_dst_ip_port[REO_HLL_REG_BYTES]; /* offset 120..151 */
};

/*
 * Global cross-CPU per-VM enforcement state maintained in vm_enforce_state_map
 * (BPF_MAP_TYPE_LRU_HASH, 24 bytes, 8-byte aligned, zero implicit padding).
 * Tracks only PASSED egress bytes and cross-CPU TCP/UDP flow counts so
 * multi-queue RSS cannot bypass caps by Nx and dropped packets cannot
 * self-inflate bandwidth throttle lockouts.
 */
struct vm_enforce_state {
    __u64 passed_bytes_ewma; /* offset 0: Q8 bytes/sec of PASSED egress only */
    __u64 last_decay_ns;     /* offset 8: tick-aligned EWMA decay timestamp */
    __u32 active_tcp_conns;  /* offset 16: global cross-CPU active TCP connections */
    __u32 udp_dst_ewma;      /* offset 20: Q8 exponentially decayed new-UDP-dst count */
};

struct leaky_bucket_key {
    __u32  vm_id;
    __be32 dst_ip; /* IPv4 address in network byte order */
};

struct leaky_bucket_val {
    __u64 last_ts_ns;
    __u32 tokens;
    __u32 _pad;
};

struct dns_ip_key {
    __u32  vm_id;
    __be32 resolved_ip; /* IPv4 address in network byte order */
};

struct dns_ip_val {
    __u64 expires_ns;
    __u32 asn_tier;
    __u32 _pad;
};

/*
 * Per-VM policy (32 bytes, zero implicit padding).
 * dns_proxy_ip MUST be set (non-zero, network byte order) for port 53 traffic
 * to be permitted in THROTTLE_WEB_ONLY and CURATED_ALLOWLIST.
 */
struct vm_policy {
    __u32  band;                 /* offset 0: enum reo_enforcement_band */
    __u32  max_tcp_udp_conns;    /* offset 4: 0 = unlimited */
    __u32  bucket_threshold;     /* offset 8: 0 = REO_DEFAULT_BUCKET_THRESHOLD */
    __u32  bucket_decay_per_sec; /* offset 12: 0 = REO_DEFAULT_BUCKET_DECAY_PER_SEC */
    __u64  throttle_bps_limit;   /* offset 16: bits/sec limit (0 = unlimited; e.g. 2000000 = 2 Mbps), Bands 1 & 2 */
    __be32 dns_proxy_ip;         /* offset 24: sandbox DNS proxy IPv4 (network byte order) */
    __u32  _pad;                 /* offset 28 */
};

struct allowlist_ip_key {
    __be32 ip; /* IPv4 address in network byte order */
};

/*
 * Compact control-plane alert event emitted via BPF ringbuf (no packet payload).
 * Note: dst_ip is network byte order (__be32), dst_port is host byte order (__u16).
 */
struct reo_drop_event {
    __u64  ts_ns;
    __u32  vm_id;
    __be32 dst_ip;   /* network byte order */
    __u16  dst_port; /* host byte order */
    __u8   proto;
    __u8   band;
    __u32  reason;
};

#endif /* REO_COMMON_H */
