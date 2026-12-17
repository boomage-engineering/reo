# 02 — Tier 1 Go Daemon, Account Priors & Trust Bands

Tier 1 ("System 1") is Reo's real-time trust scoring engine. Every `5–15 s` (default `10 s`), the Go daemon ([`daemon/`](../daemon/)) aggregates per-CPU eBPF `vm_sketch_map` counters, merges host cgroup v2 CPU/I/O and ASN reputation, evaluates 9 behavioral heuristics + a compiled zero-allocation LightGBM GBDT (`0.489 µs/VM`, `2,043,318 VMs/sec/core`, `0 allocs/op`), updates each VM's continuous EMA trust state $T_t \in [0, 1]$, and writes the resulting 4-band policy back to Tier 0.

![4-Band EMA Trust Lifecycle](assets/02-graduated-trust-bands.png)

---

## 1. The 4-Band Graduated Enforcement State Machine

Instead of brittle binary VM kills (which create huge false-positive blast radius on `npm install` or `docker pull`), Reo maps continuous EMA trust $T_t$ to four graduated enforcement bands defined in [`configs/trust_bands.json`](../configs/trust_bands.json):

```mermaid
stateDiagram-v2
    [*] --> FullEgress: "T_0 = 0.85 (Est. Pro)\nT_0 = 0.70 (Verified)"
    [*] --> ThrottleWebOnly: "T_0 = 0.50 (New Free / Anon)"

    FullEgress: "Band 1: full_egress (T > 0.7)\n512 conns, unlimited bps, safety fuse active"
    ThrottleWebOnly: "Band 2: throttle_web_only (0.4 < T <= 0.7)\n128 conns, 2 Mbps, TCP 80/443 + UDP 443, no raw IP"
    CuratedAllowlist: "Band 3: curated_allowlist (0.2 < T <= 0.4)\n64 conns, 1 Mbps, TCP/443 curated allowlist + DNS"
    CutAndEscalate: "Band 4: cut_and_escalate (T <= 0.2)\n0 conns, drop all egress, trigger Tier 2"

    FullEgress --> ThrottleWebOnly: "T_t <= 0.7 (alpha_down=0.50)"
    ThrottleWebOnly --> FullEgress: "T_t > 0.7 (alpha_up=0.90)"
    ThrottleWebOnly --> CuratedAllowlist: "T_t <= 0.4 OR Safety Fuse Clamp (T_t <= 0.40)"
    FullEgress --> CuratedAllowlist: "Safety Fuse (>=3 overflows or margin <= -0.5)"
    CuratedAllowlist --> ThrottleWebOnly: "T_t > 0.4"
    CuratedAllowlist --> CutAndEscalate: "T_t <= 0.2"
    CutAndEscalate --> CuratedAllowlist: "T_t > 0.2 (slow recovery)"
```

---

## 2. Trust Mechanics: Account Priors, Asymmetric EMA & Safety Fuse

### 2.1 Closed-Enum Account Priors ($T_0$)

Configured in `configs/trust_bands.json` (`account_priors`) and implemented identically in `daemon/trust.go` (`PriorFromTenant`) and `reo/engine/trust.py` (`prior_from_tenant`):

| Tenant Cohort | Criteria (`plan_tier`, `account_age_bucket`, `prior_clean_windows_bucket`) | Initial Prior $T_0$ | Starting Band |
| :--- | :--- | :---: | :--- |
| **Anonymous / New Free** | `anonymous` or `free` with `< 24h` (`lt_1h`, `1h_24h`) and `<= 10` clean windows (or missing context) | **`0.50`** | Band 2 (`throttle_web_only`) |
| **Verified Free / New Paid** | `free` (`>= 1d` or `>= 11` clean windows), `anonymous` (`> 100` clean), or new `pro`/`enterprise` (`<= 7d`, `<= 100` clean) | **`0.70`** | Band 2 boundary (upgrades to Band 1 after ~1 clean window) |
| **Established Paid** | `pro` or `enterprise` with `7d_30d` / `gt_30d` age or `gt_100` clean windows | **`0.85`** | Band 1 (`full_egress`) |

This directly neutralizes **Purpleurchin** and **GitHub Actions fork-PR** cohort rotation: throwaway VPN-registered accounts start at $T_0 = 0.50$ inside `throttle_web_only` (blocking raw-IP and non-443 Stratum egress from packet #1), while established paid users start at $T_0 = 0.85$ so `npm install`, `docker pull`, and `git clone` suffer `0.000%` cut FPR.

### 2.2 Asymmetric EMA ($\alpha_{\text{down}} = 0.50$, $\alpha_{\text{up}} = 0.90$)

Every poll window computes instantaneous trust $s_t = 1 - p_{\text{abuse}} \in [0, 1]$ and updates:

$$T_t = \alpha_{\text{eff}} \cdot T_{t-1} + (1 - \alpha_{\text{eff}}) \cdot s_t$$

where:
- **Fast Drop ($\alpha_{\text{down}} = 0.50$ when $s_t < T_{t-1}$):** Malicious windows cut remaining trust in half per `10 s` window.
- **Slow Recovery ($\alpha_{\text{up}} = 0.90$ when $s_t > T_{t-1}$):** Clean/idle windows recover only `10%` of the gap toward $s_t$ per window.

**Why asymmetry matters (`VULN-030`):** Under a symmetric $\alpha = 0.70$, an attacker interleaving **1 DoS burst + 2 idle windows** could oscillate indefinitely inside `full_egress`. With $\alpha_{\text{down}} = 0.50$ and $\alpha_{\text{up}} = 0.90$, `1-DoS / 2-Idle` interleaving decays monotonically into Band 3 (`curated_allowlist`) and Band 4 (`cut_and_escalate`), as demonstrated live by [`examples/showcase.py`](../examples/showcase.py).

### 2.3 Hard Safety Fuse Clamp ($T_t \le 0.40$)

If `fanout_scan.leaky_bucket_overflows >= 3` **or** `H_DST_IP_LEAKY_BUCKET` fires with `margin <= -0.5` (indicating a severe single-target flood), Reo immediately:
1. Clamps $T_t \le 0.40$ (`safety_fuse.clamp_trust_max`), forcing an instant transition into at least **Band 3 (`curated_allowlist`)** or **Band 4 (`cut_and_escalate`)** even for $T_0 = 0.85$ established accounts (`VULN-014`, `VULN-030`).
2. Tightens the VM's Tier 0 leaky bucket (`bucket_threshold = 64`, `bucket_decay_per_sec = 32`) and adds `dst_ip_flood` to `barred_patterns`.

---

## 3. Configuring `configs/*.json`

All Tier 1 thresholds, trust bands, and allowlists are declarative JSON files in [`configs/`](../configs/):

1. **`configs/trust_bands.json`** — Configures `ema` (`alpha_down: 0.50`, `alpha_up: 0.90`, `poll_interval_seconds: 10`), `safety_fuse` (`severe_overflow_count: 3`, `clamp_trust_max: 0.40`), `account_priors`, `enforcement_bands`, and `periodic_jev_audit` (`40/30/20/10` weights).
2. **`configs/heuristics_default.json`** — Thresholds, severities (`0.75–0.95`), `scale_floor`, and `barred_pattern` mappings for all 9 Tier 1 rules:
   - Baseline controls: `H_DST_IP_LEAKY_BUCKET`, `H_FREE_CONN_CAP`, `H_FREE_CPU_CAP_NET_RATIO`
   - Intent detectors: `H_RAW_IP_LOW_REP_ASN`, `H_PORT_SCAN`, `H_SYN_FLOOD`, `H_STRATUM_CADENCE`, `H_PROXY_FANOUT`, `H_DNS_TUNNELING`
3. **`configs/curated_allowlist.json`** — Band 3 (`0.2 < T <= 0.4`) TCP/443 DNS-preceded allowlist covering `package_registries` (PyPI, npm, Cargo, RubyGems, Debian/Ubuntu HTTPS apt, Go proxy), `code_hosts` (GitHub, GitLab), `container_registries` (Docker Hub, GHCR, GCR/Artifact Registry), and `llm_cloud_apis` (Anthropic, OpenAI, Google Gemini/Vertex, AWS/GCP/Cloudflare).

> [!TIP]
> To customize Band 3 for internal package mirrors or artifact registries, add entries under `categories` in `configs/curated_allowlist.json` and sync their resolved IPs/CIDRs into both `@reo_curated_allowlist` (nftables) and `curated_allowlist_map` (eBPF).

---

## 4. Building & Deploying the Go Tier 1 Daemon (`reo-daemon.service`)

Follow [`deploy/README.md`](../deploy/README.md) and [`deploy/reo-daemon.service`](../deploy/reo-daemon.service):

```bash
# 1. Run Go unit & race tests and build the static binary (Go 1.23+)
cd /home/amit/mrin-oss/reo/daemon
go test -race -v ./...
go build -o reo-daemon .
sudo install -m 0755 reo-daemon /usr/local/bin/reo-daemon

# 2. Provision least-privilege service user, configs, and bpffs permissions
sudo useradd --system --no-create-home --shell /usr/sbin/nologin reo || true
sudo install -d -m 0755 /etc/reo/configs
sudo install -m 0644 ../configs/*.json /etc/reo/configs/
sudo install -d -o reo -g reo -m 0750 /var/lib/reo /run/reo
sudo chown -R root:reo /sys/fs/bpf/reo && sudo chmod -R 0770 /sys/fs/bpf/reo

# 3. Install, enable, and verify systemd hardening
sudo install -m 0644 ../deploy/reo-daemon.service /etc/systemd/system/reo-daemon.service
sudo systemctl daemon-reload
sudo systemctl enable --now reo-daemon.service
sudo systemctl status reo-daemon.service
systemd-analyze security reo-daemon.service
```

Key `reo-daemon.service` security & resource constraints:
- **Capabilities:** Strictly `CAP_BPF` and `CAP_NET_ADMIN` with `NoNewPrivileges=yes`, `ProtectSystem=strict`, `MemoryDenyWriteExecute=yes`, and `SystemCallFilter=@system-service bpf`.
- **Resource envelope:** `MemoryHigh=384M`, `MemoryMax=512M`, `CPUQuota=100%`, `TasksMax=64`. Bounded `DefaultMaxVMs = 65536` LRU state cache in `daemon/trust.go` guarantees memory stays bounded under ephemeral VM churn (`VULN-025`).

---

## 5. Exporting a Leakage-Gated LightGBM JSON Model to Go

Reo **never** uses Python `pickle` for model artifacts (`VULN-013`, `VULN-020`). Instead, `python -m reo train` validates features through the `L*(f) <= 0.85` leakage gate, temporal holdout, and leave-one-abuse-class-out unseen-attack splits, then exports a portable LightGBM `dump_model()` JSON (`<= 16 MiB` limit, max tree depth `32` in `daemon/gbdt.go`):

```bash
cd /home/amit/mrin-oss/reo
.venv/bin/python -m reo train \
    --input /var/lib/reo/labeled_windows.jsonl \
    --export-lgb-json /etc/reo/configs/tier1_gbdt.json \
    --save-dir /var/lib/reo/models/tier1_latest \
    --json
```

(Omit `--input` in staging to run against synthetic calibration data and verify the pipeline end-to-end.)

The exported `tier1_gbdt.json` uses the canonical **22 fast behavioral features** (`TIER1_FAST_FEATURE_NAMES` in `reo/schema.py` / `Tier1FeatureNames` in `daemon/sketch_abi.go`), with `missing_type` (`None`/`Zero`/`NaN`) faithfully compiled into `daemon/gbdt.go`'s flat zero-allocation tree array (`0.307 µs/VM`, `0 B/op`). Reload `reo-daemon` cleanly after promoting a new model:

```bash
sudo systemctl reload-or-restart reo-daemon.service
```
