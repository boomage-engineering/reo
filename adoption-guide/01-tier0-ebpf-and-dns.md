# 01 — Tier 0 eBPF Sketches, DNS Correlation & nftables

Tier 0 is Reo's kernel data plane. Rather than shipping raw packets to userspace over `AF_PACKET` or `RINGBUF`, every packet traversing a VM's host-side `tap`/`veth` interface updates a fixed-size per-CPU eBPF sketch (`struct vm_sketch`, `152 B`) in $O(1)$ time and enforces the VM's current 4-band policy (`struct vm_policy`, `32 B`).

![Tier 0 eBPF Packet Path and Memory Layout](assets/05-ebpf-packet-path.svg)

---

## 1. Kernel Setup & Building Tier 0 Objects

### 1.1 Verify Kernel BTF, Cgroup v2, and Mount `bpffs`

```bash
# 1. Confirm kernel >= 5.8 and CO-RE BTF availability
uname -r
ls -lh /sys/kernel/btf/vmlinux

# 2. Confirm cgroup v2 is mounted (required for Tier 1 CPU/memory context)
stat -fc %T /sys/fs/cgroup   # Expected: cgroup2fs

# 3. Mount bpffs and create Reo's map pin directory
sudo mount -t bpf bpffs /sys/fs/bpf || true
sudo mkdir -p /sys/fs/bpf/reo
```

### 1.2 Compile, Run Host Math Tests & Verify Verifier Stack Limit

Run `make all test check-stack` inside [`bpf/`](../bpf/Makefile):

```bash
cd /home/amit/mrin-oss/reo/bpf
make all test check-stack
```

Expected verified output (matching [`benchmarks/REPORT.md`](../benchmarks/REPORT.md)):
- **`reo_xdp.bpf.o`** — max stack offset **`288 bytes`** (`< 512` byte verifier limit).
- **`reo_tc_egress.bpf.o`** — max stack offset **`280 bytes`** (`< 512` byte verifier limit); contains **both** `reo_tc_egress` and `reo_tc_ingress`.
- **`test_sketch_math`** — validates `sizeof(struct vm_sketch) == 152` bytes, `sizeof(struct vm_policy) == 32` bytes, zero implicit padding, 64×4-bit HyperLogLog cardinality accuracy, lazy leaky-bucket decay, Q8 fixed-point EWMA (`>> 8`), IAT variance, and IPv4 fragment/non-IPv4 fail-closed behavior.

---

## 2. Attaching Tier 0 Programs (`XDP` vs. `tc` Fallback + Paired Ingress)

On a Linux virtualization host, packets **leaving** the guest VM arrive on the **ingress** side of the host's `tap`/`veth` interface, while packets **entering** the guest VM leave on the **egress** side of that same `tap`/`veth` interface.

> [!IMPORTANT]
> Always attach **both** VM egress enforcement (`reo_xdp_egress` or `reo_tc_egress`) **and** the paired VM ingress sketch hook (`reo_tc_ingress`). Without `reo_tc_ingress`, `ingress_bytes_ewma`, `ingress_pkts_ewma`, `syn_ack_cnt`, `rst_cnt`, and `icmp_unreach_cnt` stay zero, blinding Crypto-Aegis (`1910.09272`) and scan heuristics (`VULN-006`).

### 2.1 Option A: Native XDP (`xdpdrv`) or Generic `xdpgeneric` + Paired `reo_tc_ingress`

```bash
# 1. Load XDP egress program and pin shared maps under /sys/fs/bpf/reo/
sudo bpftool prog loadall bpf/reo_xdp.bpf.o /sys/fs/bpf/reo/xdp_progs \
    type xdp pinmaps /sys/fs/bpf/reo

# 2. Load tc programs sharing the SAME pinned maps in /sys/fs/bpf/reo/
sudo bpftool prog loadall bpf/reo_tc_egress.bpf.o /sys/fs/bpf/reo/tc_progs \
    type tc pinmaps /sys/fs/bpf/reo

# 3. Attach XDP to VM tap/veth (use xdpdrv if NIC/veth supports native XDP; xdpgeneric otherwise)
sudo ip link set dev tap-vm01 xdpdrv pinned /sys/fs/bpf/reo/xdp_progs/reo_xdp_egress \
  || sudo ip link set dev tap-vm01 xdpgeneric pinned /sys/fs/bpf/reo/xdp_progs/reo_xdp_egress

# 4. Attach paired VM ingress sketch hook on host-side tap egress
sudo tc qdisc replace dev tap-vm01 clsact
sudo tc filter replace dev tap-vm01 egress bpf direct-action \
    pinned /sys/fs/bpf/reo/tc_progs/reo_tc_ingress
```

### 2.2 Option B: Full `tc` `clsact` Fallback (`reo_tc_egress` + `reo_tc_ingress`)

For virtual interfaces or older drivers where XDP is unavailable or undesirable (e.g., complex GSO/GRO pipelines), attach both `tc` sections from `reo_tc_egress.bpf.o`:

```bash
# 1. Load and pin shared maps once
sudo bpftool prog loadall bpf/reo_tc_egress.bpf.o /sys/fs/bpf/reo/tc_progs \
    type tc pinmaps /sys/fs/bpf/reo

# 2. Attach clsact qdisc and both VM egress (host tc ingress) + VM ingress (host tc egress)
sudo tc qdisc replace dev tap-vm01 clsact
sudo tc filter replace dev tap-vm01 ingress bpf direct-action \
    pinned /sys/fs/bpf/reo/tc_progs/reo_tc_egress
sudo tc filter replace dev tap-vm01 egress bpf direct-action \
    pinned /sys/fs/bpf/reo/tc_progs/reo_tc_ingress
```

### 2.3 Provision `ifindex_vm_map` & Pinned Map Layout

Map `ifindex -> vm_id` (`vm_id_to_u32(vm_id)` via canonical SHA-256 lower-32-bit digest in [`reo/schema.py`](../reo/schema.py) and `daemon/sketch_abi.go`) so Tier 0 sketches align with Tier 1:

| Pinned Map (`/sys/fs/bpf/reo/...`) | Map Type & Capacity | Key / Value | Owner |
| :--- | :--- | :--- | :--- |
| `vm_sketch_map` | `LRU_PERCPU_HASH` (`4,096`) | `u32 vm_id` -> `struct vm_sketch` (`152 B`) | Kernel updates; Go daemon sums across CPUs |
| `vm_policy_map` | `HASH` (`4,096`) | `u32 vm_id` -> `struct vm_policy` (`32 B`) | Go daemon writes; Kernel reads |
| `ifindex_vm_map` | `HASH` (`4,096`) | `u32 ifindex` -> `u32 vm_id` | VM lifecycle provisioner writes |
| `vm_dst_leaky_bucket_map` | `LRU_HASH` (`65,536`) | `(vm_id, __be32 dst_ip)` -> `leaky_bucket_val` | Kernel lazy-decay tracker |
| `vm_dns_resolved_ip_map` | `LRU_HASH` (`65,536`) | `(vm_id, __be32 resolved_ip)` -> `(expires_ns, asn_tier)` | DNS proxy writes; Kernel reads |
| `curated_allowlist_map` | `HASH` (`4,096`) | `__be32 ip` -> `u32` | Synced from `configs/curated_allowlist.json` |
| `dst_blocklist_map` | `LRU_HASH` (`16,384`) | `__be32 ip` -> `u32` | Safety fuse / Tier 2 writes |
| `reo_events` | `RINGBUF` (`256 KiB`) | `struct reo_drop_event` (`24 B`, `100 ms` RL) | Kernel emits alerts (zero payloads) |

---

## 3. Wiring the Sandbox DNS Proxy (`reo/dns_proxy/`)

Over `90%` of benign sandbox traffic resolves domains via DNS to trusted CDNs, package registries, and cloud/LLM APIs before opening TCP/UDP flows. Conversely, scanning, DDoS, C2, and custom Stratum proxies disproportionately hit raw IPs or low-reputation ASNs.

```mermaid
sequenceDiagram
    autonumber
    participant VM as Guest VM (vm_id)
    participant DNS as Reo DNS Proxy (reo/dns_proxy/)
    participant BPF as vm_dns_resolved_ip_map (LRU 65,536)
    participant NFT as nftables @reo_dns_resolved
    participant XDP as Tier 0 XDP / tc Egress

    VM->>DNS: DNS Query (e.g. registry.npmjs.org A)
    DNS->>DNS: Wire bounds check (<=512B, qd<=4, an<=32)<br/>Entropy & TXT/NULL tunnel check (all labels)
    DNS->>DNS: Upstream lookup + CNAME chain check<br/>(worst-tier wins; clamp TTL <= 3600s monotonic)
    DNS-->>VM: DNS Response
    DNS->>BPF: Upsert (vm_id, dst_ip) -> (expires_ns, asn_tier)
    DNS->>NFT: Add element (vm_ip . dst_ip) timeout 5m
    VM->>XDP: TCP/443 SYN to dst_ip
    XDP->>BPF: O(1) lookup (vm_id, dst_ip) + expiry check
    alt Found & not expired
        XDP->>XDP: dns_preceded_conns++ -> PASS (Bands 1-2)
    else Cache miss (Raw IP)
        XDP->>XDP: raw_ip_conns++ -> DROP in Band 2+ (REO_DROP_RAW_IP_BAND2)
    end
```

### 3.1 Key Security Properties of `reo/dns_proxy/`

- **CNAME Forgery & Unsolicited Answer Blocking (`VULN-027`):** `DNSIPCorrelator.record_dns_response()` traverses only valid CNAME chains starting from `question.qname`, ignores unsolicited `A`/`AAAA` records, and classifies reputation conservatively by the **worst** tier in the chain (`evil-c2.example CNAME pypi.org` cannot hijack `TRUSTED_CDN_REGISTRY`).
- **Monotonic Clock & Bounded TTL (`VULN-026`, `VULN-028`):** `expires_ns` uses `time.monotonic_ns()` matching `bpf_ktime_get_ns()`, and attacker-supplied TTLs (`0xFFFFFFFF` = 136 years) are clamped to `max_ttl_s` (default `3600 s`) to prevent permanent cache poisoning and `u64` overflow.
- **7-Character Subdomain Tunneling Hardening (`VULN-029`):** `analyze_domain_tunneling()` computes aggregate `subdomain_entropy`, `total_subdomain_length`, and `subdomain_depth` across all non-TLD labels so splitting a tunnel into 7-character labels cannot cap per-label entropy below `3.20`.
- **Mandatory `dns_proxy_ip` in `vm_policy`:** Every VM's `vm_policy.dns_proxy_ip` must be set to the host sandbox DNS proxy IPv4 (`__be32`). In Bands 1 and 2 (`THROTTLE_WEB_ONLY`, `CURATED_ALLOWLIST`), TCP/UDP port `53` is dropped unless `dst_ip == pol->dns_proxy_ip` (`VULN-002`).

### 3.2 Minimal Python Integration Loop for `DNSIPCorrelator`

```python
import time
from reo.dns_proxy import DNSIPCorrelator

correlator = DNSIPCorrelator(
    max_entries=65_536,       # Matches REO_MAX_DNS_IPS in bpf/reo_common.h
    max_per_vm=4_096,
    max_ttl_s=3_600,
)

# Inside your sandbox DNS proxy UDP/TCP forwarder when an upstream response arrives:
bpf_update = correlator.record_dns_response(
    vm_id="vm-free-dev-01",
    response_bytes=upstream_wire_bytes,
    now_ns=time.monotonic_ns(),
)
if bpf_update is not None:
    # Write bpf_update.pack_key() (8B) and bpf_update.pack_val() (16B)
    # to /sys/fs/bpf/reo/vm_dns_resolved_ip_map, and add (vm_ip . dst_ip) to @reo_dns_resolved.
    pass

# Every 10s when Go/Python collector builds TelemetryWindow.dns_reputation:
dns_summary = correlator.summarize_vm_window("vm-free-dev-01")  # strictly numeric, zero raw domains
```

---

## 4. Applying `deploy/nftables_reo_template.nft`

Reo pairs in-kernel eBPF enforcement with an atomic `table inet reo` nftables policy template ([`deploy/nftables_reo_template.nft`](../deploy/nftables_reo_template.nft)) covering `hook forward`.

```bash
# 1. Dry-run syntax validation before touching live rules
sudo nft -c -f /home/amit/mrin-oss/reo/deploy/nftables_reo_template.nft

# 2. Apply atomically
sudo nft -f /home/amit/mrin-oss/reo/deploy/nftables_reo_template.nft

# 3. Seed your sandbox DNS proxy IP(s) into @reo_dns_proxy
sudo nft add element inet reo reo_dns_proxy '{ 10.200.0.1 }'

# 4. Seed resolved curated allowlist CIDRs/IPs (from configs/curated_allowlist.json)
sudo nft add element inet reo reo_curated_allowlist '{ 151.101.0.0/16, 104.16.0.0/12 }'

# 5. Inspect active table and counters
sudo nft list table inet reo
```

Security guarantees built into `table inet reo` (`VULN-022`):
- **IPv6 fail-closed:** Dedicated `@reo_vm_band1_v6..4_v6` sets and `meta nfproto ipv6 counter drop` inside `throttle_web_only`, `curated_allowlist`, `cut_and_escalate`, and unmapped `vm_egress` prevent IPv6 bypasses.
- **Per-VM DNS & bandwidth meters:** Uses `meter reo_band2_rate { ip saddr limit rate over 250 kbytes/second }` and `meter reo_band3_rate { ip saddr limit rate over 125 kbytes/second }` so one noisy VM cannot starve neighbors.
- **Per-VM DNS correlation set:** `@reo_dns_resolved` uses concatenated keys (`ipv4_addr . ipv4_addr`, 5m timeout) so VM A's DNS lookup never authorizes VM B's raw-IP connection.
- **Non-TCP/UDP drop in restricted bands:** `meta l4proto != { tcp, udp } counter drop` closes ICMP/GRE/ESP covert channels in Bands 2–4.

---

## 5. Tier 0 Troubleshooting Table

| Symptom / Failure Mode | Root Cause | Diagnostic Check | Resolution |
| :--- | :--- | :--- | :--- |
| **`/sys/kernel/btf/vmlinux: No such file`** | Kernel `< 5.8` or built without `CONFIG_DEBUG_INFO_BTF=y` | `grep CONFIG_DEBUG_INFO_BTF /boot/config-$(uname -r)` | Upgrade to Linux `>= 5.8` with BTF enabled (Ubuntu 20.04+ HWE, Debian 11+, RHEL 9+, Amazon Linux 2023). |
| **`ip link set dev tap-vm01 xdpdrv` fails (`EOPNOTSUPP`)** | Virtual driver or bridge port lacks native XDP `ndo_bpf` | `dmesg \| tail -n 20` or `ethtool -i tap-vm01` | Fall back cleanly to `xdpgeneric` or **Option B** (`tc` `clsact` with `reo_tc_egress` + `reo_tc_ingress`). |
| **`BPF program load failed: stack size exceeded`** | Local build flags altered or compiler inlining regressed | `cd bpf && make check-stack` | Keep `-O2` in `bpf/Makefile`; verified stack offsets are `288 B` (`reo_xdp.bpf.o`) and `280 B` (`reo_tc_egress.bpf.o`), well under `512 B`. |
| **`ingress_*` / `syn_ack_cnt` / `icmp_unreach_cnt` stay `0`** | Paired `reo_tc_ingress` not attached on host `tap` egress | `sudo tc filter show dev tap-vm01 egress` | Attach `reo_tc_ingress` to `tap-vm01` `tc egress` sharing `/sys/fs/bpf/reo` maps (`VULN-006`). |
| **Legitimate IPv6 or fragmented packets dropped in Band 2+** | Expected fail-closed behavior (`REO_DROP_MALFORMED_OR_NON_IP4` / `REO_DROP_FRAGMENT`) | Check `reo_events` ringbuf reason codes (`9` or `10`) and `nft list table inet reo` counters | Reo intentionally fails closed on IPv6, QinQ, and IPv4 fragments in restricted bands (`VULN-003`, `VULN-022`). Keep sandboxes on IPv4 + standard MTU (`<= 1500`). |
| **DNS queries fail in Band 2 (`throttle_web_only`) or Band 3** | `vm_policy.dns_proxy_ip == 0` or missing from `@reo_dns_proxy` | Check `bpftool map dump pinned /sys/fs/bpf/reo/vm_policy_map` and `nft list set inet reo reo_dns_proxy` | Set `--dns-proxy-ip` / `DaemonConfig.DNSProxyIP` to your proxy IPv4 and add it to `@reo_dns_proxy` (`VULN-002`). |
| **Maps hit `ENOSPC` under heavy VM churn** | Unpinned or mismatched map definitions | `sudo bpftool map show` | Verify `LRU_PERCPU_HASH` (`vm_sketch_map`) and `LRU_HASH` (`vm_dst_leaky_bucket_map`, `vm_dns_resolved_ip_map`, `dst_blocklist_map`) are pinned once and shared. |
