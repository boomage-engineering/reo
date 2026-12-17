# Notable Industry Case Studies & Post-Mortems

Real-world freejacking and sandbox-abuse incidents that motivate Reo's architecture, account-prior trust model, and low-cost defense economics.

---

## 1. The "Purpleurchin" Freejacking Campaign (GitHub, Heroku, Buddy)
- **Sources:** [Sysdig TRT](https://www.sysdig.com/blog/massive-cryptomining-operation-github-actions), [BleepingComputer](https://www.bleepingcomputer.com/news/security/massive-cryptomining-campaign-abuses-free-tier-cloud-dev-resources/)
- **What Happened:** Uncovered by Sysdig TRT, this automated campaign rotated across **30+ GitHub accounts, 2,000 Heroku accounts, and 900 Buddy accounts** using over 130 Docker Hub images. Attackers used shell scripts (`userlinux8888`) and VPNs to register accounts, obfuscate workflow names, and run a centralized command-and-control Stratum proxy (`linuxapp`). Sysdig estimated each abused free account cost providers **$7–$15/month** in compute, forcing providers to burn **over $100,000 in infrastructure to mine a single Monero (XMR)**.
- **Reo Defense Mapping:**
  - **Cautious new-account priors ($T_0 = 0.50$):** Throwaway VPN-registered accounts start near the `throttle_web_only` boundary, preventing immediate unrestricted non-443 / raw-IP egress.
  - **Protocol-agnostic behavioral detection:** Centralized Stratum proxies evade static pool blocklists and workflow-name checks, but trigger **Tier 0/1 Crypto-Aegis directional IAT & small-packet sketches** (`1910.09272`) + **raw-IP / low-rep ASN** signals + **high CPU with zero interactive I/O**.
  - **Cross-account proxy convergence:** Tier 2 HDBSCAN TLS clustering (`2109.03878`) and destination reputation feedback rapidly flag shared C2 Stratum proxy endpoints across rotated free accounts.

## 2. Netlify Cryptominer Campaign
- **Source:** [Netlify Threat Intelligence Brief](https://www.netlify.com/blog/netlify-threat-intelligence-brief-anatomy-of-an-abusive-cryptominer-campaign/)
- **What Happened:** A multi-wave campaign operated across **over 3,200 email addresses**. Rather than mining GPU-heavy coins, attackers targeted **CPU-optimized algorithms** (VerusCoin, TideCoin, and Sugarchain) inside build pipelines, repeatedly mutating binary download and execution stages to evade static signature detection.
- **Reo Defense Mapping:**
  - **Signature-independent network+host fusion:** Polymorphic binaries and mutated staging scripts cannot mask the underlying runtime signature—sustained near-cap cgroup CPU without interactive I/O paired with steady periodic egress to non-CDN/non-registry ASNs.
  - **Periodic Jev grading on "allowed" build traffic:** Because malicious miners try to blend into legitimate build pipelines, Reo's `40% HIGH_TRUST_ALLOWED` periodic Jev audit catches silent false negatives and retrains Tier 1 before new mutation waves scale out.

## 3. GitHub Actions Fork & Pull Request Abuse
- **Sources:** [GitHub Blog](https://blog.github.com/open-source/maintainers/github-actions-update-helping-maintainers-combat-bad-actors/), [Christian Taillon Post-Mortem](https://christiantaillon.medium.com/github-actions-abuse-by-cryptominers-8492e88e1400)
- **What Happened:** Following widespread abuse where attackers forked public repositories and submitted malicious pull requests to trigger unapproved CI runners for hours at a time, GitHub overhauled its runner trust model. Previously, abuse flags penalized upstream repository maintainers; GitHub shifted enforcement strictly to the fork owner and introduced mandatory approval before workflows execute for first-time contributors.
- **Reo Defense Mapping:**
  - **Actor-scoped trust priors & gradual escalation:** Trust $T_t$ is tracked per VM and initialized per actor (`account_age_bucket`, `plan_tier`, `prior_clean_windows_bucket`), ensuring throwaway first-time accounts are tightly constrained (`T <= 0.7` → `throttle_web_only` / `curated_allowlist`) without penalizing established users.
  - **Time-bounded EMA decay:** Long-running multi-hour abuse sessions accumulate sustained negative signals in $T_t$, driving them into `cut_and_escalate` ($T \le 0.2$) even if they throttle below single-window rate limits.

## 4. Railway's Free Tier Sunset
- **Source:** [Community Post-Mortem Discussion](https://www.reddit.com/r/webdev/comments/143tfc2/railway_the_heroku_alternative_shuts_down_their/)
- **What Happened:** Due to rampant, unsustainable compute and bandwidth abuse by automated cryptominers and proxy farms, PaaS provider Railway deprecated its no-credit-card free tier, shifting to a trial-credit and paid model to restore platform stability for legitimate developers.
- **Reo Defense Mapping:**
  - **Defense economics must beat abuse economics:** Keeping a general-access sandbox tier viable requires defense overhead to be pennies—hence Reo's **zero-packet-shipping Tier 0 eBPF sketches**, **CPU-only ~10 µs Tier 1 GBDT** (zero GPUs in the hot path), **<1% Tier 2 escalation**, and **budget-capped periodic Jev grading**.
  - **Proxy-farm coverage:** Explicit detection of symmetric ingress ≈ egress relay traffic across diverse ASNs with low CPU (`H_PROXY_FANOUT` + `raw_ip_conn_ratio`) directly targets the proxy-farm abuse vector that sank free tiers.

---

## Common Attack Patterns Identified

| Abuse Vector | Execution Mechanism | Primary Impact on Provider | How Reo Mitigates It |
| :--- | :--- | :--- | :--- |
| **Build-Time Compute Hijacking** | Running long-lived miners or scrapers during CI/CD build steps rather than deploying a persistent app. | Exhausted build queues, degraded build latency for legitimate users, and unbilled CPU spikes. | Sustained CPU + zero interactive I/O + steady periodic egress IAT decays $T_t$ even inside short-lived build sandboxes; periodic Jev audits catch build-blending silent FNs. |
| **Account Cohort Rotation** | Programmatically generating accounts via disposable emails, Gmail dot-aliases, and residential proxies/VPNs. | Circumvents per-account quotas and IP rate limits by spreading load horizontally. | New/unverified accounts initialize at cautious prior $T_0 = 0.50$; Tier 2 TLS clustering & shared destination/proxy reputation link rotated cohorts targeting the same C2/Stratum proxy. |
| **Supply-Chain & Secret Scraping** | Compromising popular CI actions (e.g., `tj-actions/changed-files`, `actions-cool/issues-helper`) or scraping misconfigured logs to steal cloud IAM keys. | Escalates free-tier abuse into full-scale cloud account takeovers and massive GPU instance provisioning. | Sudden anomalous outbound POST/egress spikes to unapproved/low-rep ASNs or direct raw IPs drop $T_t$ into `curated_allowlist`, blocking exfiltration destinations while preserving package registries. |
| **Egress & Phishing Abuse** | Using free static hosting or serverless functions as fast-flux redirectors, C2 proxies, or credential-harvesting pages. | Domain/IP blocklisting by security vendors, damaging platform-wide deliverability and reputation. | Symmetric proxy/relay detection (`bytes_out_in_ratio ≈ 1`), high-entropy DNS / fast-flux ASN checks, and Band 2 (`throttle_web_only`) barring of raw-IP & non-80/443 traffic protect provider IP reputation. |

---

## Implications for Reo's Synthetic Test Suite (`tests/`)

The `adversarial-e2e-tests` workstream should include explicit scenario fixtures modeled on these four incidents:
1. **`scenario_purpleurchin_stratum_proxy`:** Fresh free-tier VMs ($T_0 = 0.50$) mining via an obfuscated custom Stratum proxy IP (not on public pool lists).
2. **`scenario_netlify_polymorphic_cpu_miner`:** Short-burst download followed by sustained CPU-capped mining mimicking a build pipeline, testing periodic Jev silent-FN discovery.
3. **`scenario_railway_proxy_farm`:** Low-CPU VMs forwarding symmetric ingress ≈ egress relay traffic across many unrelated ASNs just below static TCP connection caps.
4. **`scenario_benign_heavy_dev` (Hard Negative):** Established and new users running `npm install`, `docker pull`, `git clone`, and LLM API calls—verifying high trust $T_t > 0.7$ and graceful degradation without false bans.
