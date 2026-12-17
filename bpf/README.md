# `bpf/` — Kernel Data & Enforcement Plane

CO-RE eBPF programs (`XDP` on host-side `tap`/`veth` ingress + `tc`/`cgroup_skb` egress fallback) with bounded `BPF_MAP_TYPE_LRU_PERCPU_HASH` maps and `BPF_MAP_TYPE_RINGBUF` event streaming.

See [`../ARCHITECTURE.md`](../ARCHITECTURE.md#31-tier-0-in-kernel-feature-sketches-bpf) and [`../adoption-guide/01-tier0-ebpf-and-dns.md`](../adoption-guide/01-tier0-ebpf-and-dns.md).
