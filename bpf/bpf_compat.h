/* SPDX-License-Identifier: Apache-2.0 */
#ifndef REO_BPF_COMPAT_H
#define REO_BPF_COMPAT_H

/*
 * Self-contained minimal eBPF definitions compatible with <linux/bpf.h>.
 * Avoids requiring libbpf headers (/usr/include/bpf) when compiling with
 * `clang -O2 -g -target bpf`.
 */

#include <linux/bpf.h>
#include <linux/types.h>

#ifndef SEC
#define SEC(name) __attribute__((section(name), used))
#endif

#ifndef __uint
#define __uint(name, val) int (*name)[val]
#endif

#ifndef __type
#define __type(name, val) typeof(val) *name
#endif

#ifndef __array
#define __array(name, val) typeof(val) *name[]
#endif

#ifndef __ksym
#define __ksym __attribute__((section(".ksyms")))
#endif

#ifndef likely
#define likely(x) __builtin_expect(!!(x), 1)
#endif

#ifndef unlikely
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif

/* Endianness conversion helpers for BPF bytecode (host-endian independent). */
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define bpf_htons(x) ((__u16)__builtin_bswap16((__u16)(x)))
#define bpf_ntohs(x) ((__u16)__builtin_bswap16((__u16)(x)))
#define bpf_htonl(x) ((__u32)__builtin_bswap32((__u32)(x)))
#define bpf_ntohl(x) ((__u32)__builtin_bswap32((__u32)(x)))
#else
#define bpf_htons(x) ((__u16)(x))
#define bpf_ntohs(x) ((__u16)(x))
#define bpf_htonl(x) ((__u32)(x))
#define bpf_ntohl(x) ((__u32)(x))
#endif

struct __sk_buff;

/* BPF helper function bindings using exact kernel BPF_FUNC_* IDs from <linux/bpf.h>. */
static void *(*const bpf_map_lookup_elem)(void *map, const void *key) =
    (void *)1; /* BPF_FUNC_map_lookup_elem */

static long (*const bpf_map_update_elem)(void *map, const void *key,
                                         const void *value, __u64 flags) =
    (void *)2; /* BPF_FUNC_map_update_elem */

static long (*const bpf_map_delete_elem)(void *map, const void *key) =
    (void *)3; /* BPF_FUNC_map_delete_elem */

static __u64 (*const bpf_ktime_get_ns)(void) =
    (void *)5; /* BPF_FUNC_ktime_get_ns */

static long (*const bpf_skb_pull_data)(struct __sk_buff *skb, __u32 len) =
    (void *)39; /* BPF_FUNC_skb_pull_data */

static void *(*const bpf_ringbuf_reserve)(void *ringbuf, __u64 size,
                                          __u64 flags) =
    (void *)131; /* BPF_FUNC_ringbuf_reserve */

static void (*const bpf_ringbuf_submit)(void *data, __u64 flags) =
    (void *)132; /* BPF_FUNC_ringbuf_submit */

static void (*const bpf_ringbuf_discard)(void *data, __u64 flags) =
    (void *)133; /* BPF_FUNC_ringbuf_discard */

#endif /* REO_BPF_COMPAT_H */
