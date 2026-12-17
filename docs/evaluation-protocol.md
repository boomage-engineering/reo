# Reo Evaluation & Grading Protocol

Grounded in `arXiv:2610.20658` (*Empirical Evaluation of Machine Learning for Cloud Cryptojacking Detection*), `arXiv:2109.03878` (*Unsupervised Detection and Clustering of Malicious TLS Flows*), and `arXiv:2610.17820` / `2610.18612` (Jev adversarial evaluations).

## 1. Automated Feature Leakage Gate (`L*(f)`)

Before any Classical ML model is trained or promoted, `training/leakage.py` evaluates every feature $f$ independently:

$$L(f) = \sum_{v \in V_f} \frac{n_v}{N} \max_{c \in C} \hat{p}(y = c \mid f = v)$$

$$L^*(f) = \frac{L(f) - p_{\mathrm{maj}}}{1 - p_{\mathrm{maj}}}$$

- Continuous features are discretized into quantile bins for lookup evaluation.
- **Gate:** Any feature with $L^*(f) > 0.85$ is flagged for manual/automated inspection as a potential collection artifact (e.g., synthetic IP range, timestamp drift, or sandbox ID leak) and excluded unless explicitly whitelisted as a causal behavioral signal.

## 2. Mandatory Split Protocols (No Random-Split-Only Reporting)

Every model benchmark must report results across **three** splits:

1. **Temporal Holdout (Primary):** Train on earlier time windows ($t_0 \dots t_k$), evaluate on strictly future windows ($t_{k+1} \dots t_n$).
2. **Leave-One-Abuse-Class-Out (Unseen Attack):** Hold out an entire abuse family (e.g., hold out `cryptojacking` or `c2_beacon`) to measure generalization to novel threats (mirroring `2610.20658`'s NSL-KDD unseen-attack test).
3. **Hard-Negative Benign Suite:** Evaluate exclusively on verified-benign heavy-network developer workloads (`npm install`, `docker pull`, CI builds, legitimate API scraping) to verify false-positive discipline.

**SMOTE Discipline:** Oversampling (`SMOTE`) is applied **only inside the training fold** when minority class ratio $< 10\%$, never before splitting and never on balanced datasets.

## 3. Required Metrics

Raw accuracy is **never** a promotion criterion. Required metrics:

- **Matthews Correlation Coefficient (MCC)** (primary scalar metric under class imbalance)
- **Attack-Class Precision & Recall** (per abuse class, not just macro)
- **Benign False Positive Rate (FPR)** — target $\le 0.5\%$ for soft throttle, $\le 0.05\%$ for hard block/kill (inspired by `2109.03878`'s 0.032% FDR)
- **Latency & Overhead Budgets:**
  - eBPF host CPU overhead: target $\le 3\%$ median (per `2608.27511` 2.4% median)
  - Userspace ML inference: target $\le 2\text{ ms}$ per 30 s window

## 4. Continuous Jev Heuristic Grading KPIs

Every audit cycle $T_{\text{audit}}$, `auditor/grader.py` computes per-heuristic ($H_i$) and per-model scorecards from stratified Jev audits:

- **Silent Miss Rate (FN Proxy):** Rate at which Jev flags `ALLOWED_RANDOM` windows as malicious ($p_{\text{jev}} \ge 0.85$).
- **Near-Threshold Leakage Rate:** Rate at which Jev flags `NEAR_THRESHOLD` windows as malicious—directly guides threshold tightening.
- **Over-Trigger Rate (FP Proxy):** Rate at which Jev confirms `TRIGGERED` windows as benign ($p_{\text{jev}} \le 0.15$)—directly guides threshold relaxation or hard-negative retraining.
- **Cluster Purity & Promotion:** When a novel HDBSCAN TLS cluster accumulates $\ge N$ windows with mean $p_{\text{jev}} \ge 0.85$, it is flagged for signature promotion.

## 5. Adversarial Regression Tests (`2610.18612`, `2610.17820`, `2009.01122`)

Before deploying any `auditor/` or `engine/` update:
- **Sanitization Fuzzing (`2610.18612`):** Attempt to inject adversarial prompts via synthetic HTTP/DNS/SNI payloads; assert **0% pass-through** into the serialized Jev request.
- **Protocol-Feasible Flow-Shaping Evasion (`2009.01122`):** Test realistic proxy-based evasion (flow lengthening, dummy packet padding, splitting bursts across targets) rather than unconstrained feature noise; verify iterative adversarial hardening improves recall without regressing benign FPR.
- **Low-and-Slow Evasion Tests:** Throttle synthetic miner/scanner rates just below heuristic cutoffs; assert the `MID_BAND_NEAR_THRESHOLD` / `HIGH_TRUST_ALLOWED` periodic sampler captures them and Jev flags the miss in the scorecard.
