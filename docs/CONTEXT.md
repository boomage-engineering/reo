# Project Context & Origin

*(See also [docs/case-studies.md](case-studies.md) for real-world freejacking & sandbox-abuse post-mortems—Purpleurchin, Netlify, GitHub Actions, and Railway—that validate Reo's design.)*

## Why Reo Exists

Reo was born out of operating a **general-access VM sandbox platform** where the vast majority of abuse happens over **network I/O**.

### Original Problem Statement

> I am seeing network abuse on my application which provides sandboxes to general access customers. Majority of the abuse is happening because of the network IO. A couple of things that have been useful to me have been not letting free accounts have a high CPU usage, implementing an IP address leaky bucket—meaning we are tracking which VM connects to which IP and count every single packet, and as time passes we decrement from this counter; if you overshoot a threshold, that means someone is DoSing someone else—and there is a hard cap on TCP/UDP connections for free accounts.
>
> However, the system is not foolproof and is majorly based on heuristics. One idea is using System One decision models on a sliding window of network egress, yielding a **trust value** and barring egress of specific patterns if it falls below a certain threshold. The concern here is that ML costs would just end up being too expensive.
>
> More importantly, we need to figure out a way to define what nefarious and malicious behaviors look like within a virtual machine environment—mining, DoSing someone else, or using sandboxes for malicious intent—and tie usage patterns to **intent**. Beyond that, we need to define what **acceptable behavior** looks like (high trust value). The core problem is: **how do we get to that trust value, and how do we make it super cheap?**

---

## Baseline Defenses Already Proven Useful

Reo preserves and codifies these existing operational controls directly inside the **eBPF kernel plane (`bpf/`)** as first-class primitives rather than throwing them away:

| Existing Control | What It Stops | Where Reo Codifies It |
| :--- | :--- | :--- |
| **Free-account CPU cap** | Reduces ROI of naive CPU cryptojacking | `host_context.cgroup_cpu_util_mean` + cgroup v2 quota telemetry |
| **Per-`(VM, Dst IP)` leaky-bucket packet counter** | Volumetric outbound DoS against a single target IP | `bpf/` `vm_dst_leaky_bucket_map` (`LRU_HASH`) + `fanout_scan.max_dst_ip_bucket_level` / `leaky_bucket_overflows` |
| **Hard TCP/UDP connection cap (free tier)** | Naive mass scanning, connection-exhaustion floods, open proxies | `bpf/` `vm_policy_map` connection counter + `fanout_scan.active_tcp_udp_conns` |

### Why Heuristics Alone Fall Short
- **Threshold hugging:** Sophisticated abusers throttle just beneath static leaky-bucket and connection caps (e.g., low-and-slow scanning, distributed DoS across many target IPs, Stratum mining over TLS/VPN at low packet rates).
- **Blind to intent:** Static counters cannot tell apart a legitimate `docker pull` / `npm install` / CI build / web API client from credential stuffing, scraping abuse, or C2 beaconing.
- **No feedback loop:** Without systematic grading, operators don't know which heuristics have silent false negatives (abuse slipping through) or high false positives (breaking legitimate customers).

---

## Tying Usage Patterns to Intent (Malicious vs. Acceptable)

A single heuristic (like packet count per IP) is easy to game. Intent becomes much clearer when you combine **destination behavior**, **flow shape**, and **host telemetry** to compute a continuous **Trust Value** $\tau \in [0, 1]$ (where $\tau = 1.0$ is clearly acceptable behavior and $\tau \to 0.0$ is high-confidence malicious intent):

| Intent | Network + Host Signature | Why Simple Heuristics Miss It |
| :--- | :--- | :--- |
| **DDoS / Flooding** | High PPS, small uniform packets, high egress:ingress ratio, UDP/SYN/ICMP bursts, low payload entropy, single target IP or amplification ports. | Distributed across many targets or kept just under per-IP leaky-bucket thresholds. |
| **Scanning / Recon** | High unique `(dst_ip, dst_port)` cardinality per window, high SYN-to-SYN-ACK failure rate, RST/ICMP-unreachable storms, direct-to-IP (no prior DNS). | Low packet count per destination IP, so per-IP buckets never trip. |
| **Cryptomining** | Low-bandwidth, long-lived TCP flow, steady periodic packets (low IAT variance), Stratum ports or TLS to low-reputation ASNs, paired with sustained high CPU/GPU and no interactive I/O. | Tiny network footprint; completely invisible to volume-based rate limits. |
| **Proxy / C2 / Tunneling** | Periodic beaconing (rigid IAT), symmetric ingress ≈ egress relay traffic, raw-IP connections, or high-entropy DNS queries (DNS tunneling). | Looks like normal low-to-medium web traffic unless you track symmetry and periodicity. |
| **Acceptable / High-Trust Sandbox** | DNS-preceded connections to high-reputation ASNs/CDNs (PyPI, npm, GitHub, Docker, LLM APIs), bursty human/agent-driven timing (high IAT variance + idle gaps), download-heavy bursts (package installs) followed by local compute, standard TLS on 443. | Legitimate `npm install` or `git clone` can look like a connection spike if you only count TCP connections. |

### Highest-Leverage Signal: DNS-to-IP Correlation + Destination ASN Reputation

> Over 90% of legitimate sandbox traffic resolves via DNS to a small set of known CDNs, registries, and cloud/API ASNs. Scanning, DDoS, C2, and mining pools disproportionately connect **directly to raw IPs** (no prior DNS resolution) or to **low-reputation / bulletproof ASNs**.

Reo treats **DNS-to-IP correlation** (`dns_preceded_conn_ratio` / `raw_ip_conn_ratio`) paired with **Destination ASN reputation** (`trusted_asn_cdn_ratio` vs. `dst_reputation_bad_ratio`) as a first-class feature group across `bpf/`, `collector/`, `engine/`, and `auditor/`.

---

## Solving the Core Problem: Accurate Trust Value, Super Cheap

The mistake that makes ML expensive is running inference **per packet** or using **deep learning / LLMs** inline. Reo solves the **accuracy vs. cost** equation with a **3-tier System 0 / System 1 / System 2 pipeline** paired with an **out-of-band Periodic Jev Grader**:

1. **Tier 0 — In-Kernel Feature Sketches (eBPF / Conntrack, Nanoseconds, Zero Packet Shipping):**
   - Don't ship raw packets to userspace. Maintain a small per-VM sketch struct in an eBPF map updated in $O(1)$ per packet/flow using exponentially decayed counters (egress/ingress bytes & packets, tiny HLL/capped set for unique `(dst_ip, dst_port)`, direct-to-IP ratio vs. DNS proxy, TCP handshake failures, running IAT mean & variance, per-`(VM, Dst IP)` leaky bucket) paired with cgroup CPU% and interactive session activity.
2. **Tier 1 — "System 1" Trust Scorer (~10 µs on CPU, Zero GPUs):**
   - A lightweight daemon polls the eBPF map every **5–15 seconds** and scores ~15–20 features via heuristics + a shallow GBDT (30–50 trees) or Isolation Forest (~50k–100k VMs/sec per CPU core).
   - Updates a continuous EMA Trust State $T_t = \alpha \cdot T_{t-1} + (1 - \alpha) \cdot s_t$ initialized from account priors ($T_0 = 0.50$ new free / $0.85$ established).
   - Drives **4-band graduated enforcement** (dynamic eBPF/nftables) instead of binary bans:
     - **$T > 0.7$:** Full egress.
     - **$0.4 < T \le 0.7$:** Throttle bandwidth, block non-80/443 ports, block direct-to-IP connections.
     - **$0.2 < T \le 0.4$:** Restrict to curated allowlist (package registries, GitHub, major LLM/cloud APIs).
     - **$T \le 0.2$:** Cut egress and trigger **Tier 2**.
3. **Tier 2 — "System 2" Escalation (<1% of VMs):**
   - Only when $T \le 0.2$ (or on weird anomalies) spend compute: inspect TLS SNI/JA4 + HDBSCAN cluster (`2109.03878`), DNS query entropy, or snapshot the VM's running process list. Confirmed cases feed back as gold labels to retrain Tier 1.
4. **Periodic Async Jev Grader (Out-of-Band):**
   - Periodically audits a small stratified sample of sanitized eBPF sketches (especially $T > 0.7$ high-trust VMs) to confirm non-maliciousness, continuously grade Tier 1 heuristics/GBDT (silent FN & FP scorecards), and distill into a tiny (0.8B–1.5B) self-hosted `SecJev` checkpoint.
