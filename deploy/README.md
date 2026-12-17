# Reo Linux Production Deployment Guide

This guide covers deploying **Reo** on a multi-tenant Linux VM sandbox host:
- **Tier 0 (`bpf/`):** CO-RE eBPF feature sketches and graduated enforcement (`reo_xdp.bpf.o` with `reo_tc_egress.bpf.o` fallback) + `deploy/nftables_reo_template.nft`.
- **Tier 1 (`daemon/`):** Go real-time trust scorer (`5-15 s` sketch poller, EMA trust state, zero GPUs) managed by `deploy/reo-daemon.service`.
- **Periodic Async Jev Auditor (`reo/`):** Out-of-band Python `40/30/20/10` stratified heuristic grader (fail-open, never in the packet hot path).

---

## 1. Kernel & Host Prerequisites

Reo's Tier 0 eBPF plane (`arXiv:2608.27511`, `arXiv:2410.20244`) requires:

- **Linux Kernel `>= 5.8`** (required for `BPF_MAP_TYPE_RINGBUF`, unprivileged/scoped `CAP_BPF`, and mature CO-RE BTF support):
  - Verify CO-RE BTF is exposed by the running kernel:
    ```bash
    uname -r
    ls -lh /sys/kernel/btf/vmlinux
    ```
  - Kernel config flags required: `CONFIG_BPF=y`, `CONFIG_BPF_SYSCALL=y`, `CONFIG_DEBUG_INFO_BTF=y`, `CONFIG_NET_CLS_BPF=m` (for `tc` fallback), `CONFIG_XDP_SOCKETS=y`.
- **Cgroup v2** mounted at `/sys/fs/cgroup` (used by Tier 1 to read per-VM `cpu.stat` and `memory.current`).
- **BPF filesystem** mounted at `/sys/fs/bpf`:
  ```bash
  sudo mount -t bpf bpffs /sys/fs/bpf
  sudo mkdir -p /sys/fs/bpf/reo
  ```
- **Host tooling:** `clang` (>= 14), `llvm`, `bpftool`, `iproute2` (`tc`, `ip`), `nftables` (`nft`), Go (`>= 1.22` to build `daemon/`), and Python (`>= 3.11` for offline `training/` and periodic `auditor/`).

---

## 2. Build & Verify Tier 0 eBPF Objects

Compile the CO-RE eBPF programs and verify both the `< 512 B` BPF stack limit and the host C sketch-math unit tests:

```bash
cd bpf
make all test check-stack
```

Expected outputs:
- `reo_xdp.bpf.o` (XDP ingress program on host-side `tap`/`veth` interfaces = VM egress)
- `reo_tc_egress.bpf.o` (`tc` `clsact` egress fallback program)
- `test_sketch_math` passing (verifies 136-byte `struct vm_sketch` ABI, HLL cardinality, leaky-bucket decay, and EWMA IAT variance)
- `make check-stack` confirming max stack offset `< 512` bytes for both `.bpf.o` objects.

---

## 3. Attach `reo_xdp.bpf.o` vs. `reo_tc_egress.bpf.o` Fallback

### Option A: Native XDP (Preferred — Lowest Latency)
Attach `reo_xdp.bpf.o` to each VM's host-side `tap` or `veth` interface (where ingress to the host bridge is egress from the guest VM) and pin shared maps under `/sys/fs/bpf/reo/`:

```bash
# Example for VM interface tap-vm01
sudo bpftool prog loadall bpf/reo_xdp.bpf.o /sys/fs/bpf/reo/xdp_progs \
    type xdp pinmaps /sys/fs/bpf/reo
sudo ip link set dev tap-vm01 xdpgeneric pinned /sys/fs/bpf/reo/xdp_progs/reo_xdp_egress
# Use `xdpdrv` instead of `xdpgeneric` when the NIC/veth driver supports native XDP:
# sudo ip link set dev tap-vm01 xdpdrv pinned /sys/fs/bpf/reo/xdp_progs/reo_xdp_egress
```

### Option B: `tc` Egress Fallback (`reo_tc_egress.bpf.o`)
For kernels or virtual network drivers without native XDP support, attach `reo_tc_egress.bpf.o` to the `clsact` qdisc (using the same pinned maps in `/sys/fs/bpf/reo` if loaded via `bpftool` or `tc`):

```bash
sudo tc qdisc add dev tap-vm01 clsact
sudo tc filter add dev tap-vm01 egress bpf direct-action \
    obj bpf/reo_tc_egress.bpf.o sec tc
```

Map pinning layout under `/sys/fs/bpf/reo/`:
- `vm_sketch_map` (`BPF_MAP_TYPE_HASH`, polled every 5–15 s by Tier 1)
- `vm_policy_map` (`BPF_MAP_TYPE_HASH`, updated on band transitions)
- `ifindex_vm_map` (`BPF_MAP_TYPE_HASH`, `tap`/`veth` `ifindex -> vm_id`)
- `vm_dst_leaky_bucket_map` (`BPF_MAP_TYPE_LRU_HASH`, bounded per-`(vm_id, dst_ip)` counter)
- `vm_dns_resolved_ip_map` (`BPF_MAP_TYPE_LRU_HASH`, populated by sandbox DNS proxy)
- `curated_allowlist_map` (`BPF_MAP_TYPE_HASH`, populated from `configs/curated_allowlist.json`)
- `dst_blocklist_map` (`BPF_MAP_TYPE_LRU_HASH`)
- `reo_events` (`BPF_MAP_TYPE_RINGBUF`, compact drop alerts, zero packet payloads)

---

## 4. Load `deploy/nftables_reo_template.nft`

Validate the nftables policy template before applying it atomically:

```bash
sudo nft -c -f deploy/nftables_reo_template.nft
sudo nft -f deploy/nftables_reo_template.nft
```

This creates `table inet reo` with:
- Dynamic VM sets `@reo_vm_band1` (`full_egress`), `@reo_vm_band2` (`throttle_web_only`), `@reo_vm_band3` (`curated_allowlist`), `@reo_vm_band4` (`cut_and_escalate`), IPv6 counterparts `@reo_vm_band1_v6..4_v6`, and verdict map `@reo_vm_band_vmap`.
- Destination/correlation sets `@reo_dns_proxy` (sandbox DNS proxy target(s) allowed on port 53), `@reo_curated_allowlist` (populated from `configs/curated_allowlist.json`), `@reo_dns_resolved` (per-VM `ipv4_addr . ipv4_addr` 5m TTL set from DNS proxy), and `@reo_dst_blocklist` (15m TTL from leaky-bucket/Tier 2 events).

---

## 5. Run the Go Tier 1 Daemon (`reo-daemon.service`)

Build and install the pure-Go Tier 1 daemon (`daemon/`), install configuration files, and start the hardened systemd unit:

```bash
# 1. Build and test the Go Tier 1 daemon
cd daemon
go test -v ./...
go build -o reo-daemon .
sudo install -m 0755 reo-daemon /usr/local/bin/reo-daemon

# 2. Provision service user, state directories, and configs
sudo useradd --system --no-create-home --shell /usr/sbin/nologin reo || true
sudo install -d -m 0755 /etc/reo/configs
sudo install -m 0644 ../configs/*.json /etc/reo/configs/
sudo install -d -o reo -g reo -m 0750 /var/lib/reo /run/reo
sudo chown -R root:reo /sys/fs/bpf/reo && sudo chmod -R 0770 /sys/fs/bpf/reo

# 3. Install and enable the hardened systemd service
sudo install -m 0644 ../deploy/reo-daemon.service /etc/systemd/system/reo-daemon.service
sudo systemctl daemon-reload
sudo systemctl enable --now reo-daemon.service
sudo systemctl status reo-daemon.service
```

Verify the unit hardening:
```bash
systemd-analyze security reo-daemon.service
```

---

## 6. Run the Periodic Async Python Jev Auditor (Out-of-Band)

The Jev auditor runs **out-of-band** (never in the packet or Tier 1 hot path) every ~5 minutes on a `40/30/20/10` stratified sample of sanitized `TelemetryWindow` snapshots (`configs/trust_bands.json`). If the auditor is stopped or unreachable, Tier 0/1/2 enforcement continues **fail-open** without impact.

Example periodic cron/systemd-timer invocation:

```bash
# Run a periodic 4-stratum audit cycle and export high-confidence silver labels
/opt/reo/.venv/bin/python -m reo audit \
    --export-silver /var/lib/reo/silver_labels.jsonl \
    --json
```

When silver labels accumulate or Tier 2 confirms new gold labels, retrain and gate the Tier 1 shallow GBDT offline (`arXiv:2610.20658` leakage checks + unseen-attack holdouts) and export the LightGBM JSON model for the Go Tier 1 daemon:

```bash
/opt/reo/.venv/bin/python -m reo train \
    --export-lgb-json /etc/reo/configs/tier1_gbdt.json \
    --json
```
