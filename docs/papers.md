# Core Research Papers Powering Reo

## 1. eBPF-Based Cybersecurity Mechanisms: A Systematic Literature Review
- **arXiv:** [2608.27511](https://arxiv.org/abs/2608.27511) (Kostopoulos, Tsakonas, Markakis — Aug 2026)
- **Key Findings:** PRISMA review of 54 studies (2018–2026) across 7 security domains. Median eBPF CPU overhead is **2.4%** (1.1–8.6%), rising to 10–20% on kernel hot paths. **81.8%** of IDS systems extract features in eBPF and run ML in userspace (0.5–2 ms) due to 512 B stack limits, bounded loops, and verifier complexity. **96.2%** of studies neglect eBPF's own security (map exhaustion, portability across kernel versions).
- **How Reo Uses It:** Keeps ML in userspace; uses BTF/CO-RE + `BPF_MAP_TYPE_LRU_PERCPU_HASH` + `BPF_MAP_TYPE_RINGBUF`; avoids noisy syscall hot paths.

## 2. SmartX Intelligent Sec: A Security Framework Based on Machine Learning and eBPF/XDP
- **arXiv:** [2410.20244](https://arxiv.org/abs/2410.20244) (Farasat, Kim, Posegga — Oct 2024)
- **Key Findings:** Demonstrates closed-loop automation: eBPF/XDP captures network packets (supporting `hw`, `native`, and `skb` modes), feeds a userspace ML classifier (BiLSTM), and dynamically updates eBPF/XDP filtering rules to drop malicious connections in real time.
- **How Reo Uses It:** Adopts the closed-loop eBPF capture → userspace ML → dynamic BPF enforcement map architecture, with graceful fallback from native XDP to `skb`/`tc` mode.

## 3. Cryptomining Makes Noise: A Machine Learning Approach for Cryptojacking Detection
- **arXiv:** [1910.09272](https://arxiv.org/abs/1910.09272) (Caprolu, Raponi, Oligeri, Di Pietro — Oct 2019)
- **Key Findings:** Introduces *Crypto-Aegis*, detecting Bitcoin/Monero/Bytecoin mining (solo, pool, full node) purely from network traffic—even inside VPN tunnels—by separating inbound vs. outbound flows and modeling packet-size and inter-arrival-time (IAT) statistics over fixed-packet windows (0.96 F1, 0.99 ROC-AUC).
- **How Reo Uses It:** Directly informs Reo's directional packet-size, IAT, and periodicity feature set in `collector/` so cryptojackers cannot hide behind TLS or VPN tunnels.

## 4. Unsupervised Detection and Clustering of Malicious TLS Flows
- **arXiv:** [2109.03878](https://arxiv.org/abs/2109.03878) (Gomez, Kotzias, Dell'Amico, Bilge, Caballero — Sep 2021)
- **Key Findings:** Supervised binary TLS classifiers draw overly loose boundaries and cannot group malware families. Extracting 90 features across TLS client, server, certificate, and encrypted application payload (port-agnostic) and clustering with **HDBSCAN** (z-score numerical + TF-weighted categorical) achieves 0.993 clustering F1 and a **0.032% false detection rate** over 35M live TLS flows.
- **How Reo Uses It:** Adds an unsupervised HDBSCAN TLS clustering track in `engine/` alongside supervised ML and feeds novel clusters directly into the `NOVEL_CLUSTER` stratum of the periodic Jev auditor.

## 5. Empirical Evaluation of Machine Learning for Cloud Cryptojacking Detection: Effects of Preprocessing and Evaluation Protocols
- **arXiv:** [2610.20658](https://arxiv.org/abs/2610.20658) (Chakravorty, Elsayed — Oct 2026)
- **Key Findings:** Evaluates RF, XGBoost, LightGBM, Gradient Boosting, Decision Tree, and KNN. Introduces the majority-adjusted **Leakage Score $L^*(f)$** to catch identifier artifacts; shows accuracy drops from >99.5% (random split) to 77–80% on unseen attacks; demonstrates SMOTE must only be applied to imbalanced training folds; recommends MCC and attack-class precision/recall over raw accuracy.
- **How Reo Uses It:** Forms the backbone of `training/` and `docs/evaluation-protocol.md`—making leakage auditing, unseen-attack splits, and MCC gating first-class CI checks.

## 6. Practicality of In-Kernel/User-Space Packet Processing Empowered by Lightweight Neural Network and Decision Tree
- **Venue:** *Computer Networks* (2024) — Takanori Hara, Masahiro Sasabe ([Kansai Univ](https://www2.itc.kansai-u.ac.jp/~sasabe/publications/hara24PracticalityInKernelUserspace.html) / [ResearchGate](https://www.researchgate.net/publication/377244012_Practicality_of_in-kerneluser-space_packet_processing_empowered_by_lightweight_neural_network_and_decision_tree))
- **Key Findings:** Benchmarks in-kernel **eBPF/XDP** (integer-only 8-bit quantized NNs via tail calls and integer Decision Trees) against user-space **AF_XDP**. Integer-only **Decision Trees reduced processing time to 1.6%** of baseline (vs. 15.3% for quantized NNs) and led single-core packet throughput, while lightweight NNs improved complex multi-class boundaries.
- **How Reo Uses It:** Directly validates choosing **shallow Decision Trees / GBDT (30–50 trees)** over deep NNs for Tier 1 CPU scoring, and establishes a concrete optimization path to compile a distilled integer Decision Tree directly into Tier 0 eBPF/XDP if per-VM polling ever needs sub-microsecond in-kernel gating.

## 7. Flow-Based Detection and Proxy-Based Evasion of Encrypted Malware C2 Traffic
- **arXiv:** [2009.01122](https://arxiv.org/abs/2009.01122) (Carlos Novo, Ricardo Morla — Sep 2020)
- **Key Findings:** Analyzes adversarial evasion against flow-based encrypted C2 detectors, exposing the gap between unconstrained feature-space perturbations and **protocol-feasible crafted flows** (e.g., proxy-based flow lengthening/shaping). Shows that realistic crafting limits which features attackers can manipulate, and that **iterative adversarial hardening** produces a balanced playing field where no single static detector dominates all crafting strategies.
- **How Reo Uses It:** Shapes Reo's adversarial evaluation protocol (`tests/` must test **protocol-feasible proxy/shaping evasion** like flow lengthening and packet padding rather than unrealistic feature noise) and reinforces Reo's **continuous retraining + periodic Jev grading** loop over any static model.

## 8. Periodic Jev Auditing & Security Lineage
- **[2610.01079](https://arxiv.org/abs/2610.01079) (Jev-IDS):** Single-pass System One decisions excel under label scarcity (1.5× novel-attack recall over GPT-5.6 Luna; 15× fewer false alarms than low-data RF).
- **[2610.03073](https://arxiv.org/abs/2610.03073) (SecJev):** Small domain-specialized checkpoints (0.8B–4B) beat general 9B models by +20.51 pp at low GPU cost.
- **[2610.18612](https://arxiv.org/abs/2610.18612) (Nudge the Judge):** 81.5% of Jev apps suffer Program Decision Hijacking from attacker-controlled context strings—motivating Reo's strict zero-raw-string sanitizer.
