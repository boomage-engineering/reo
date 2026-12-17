# 03 — Tier 2 Deep Escalation & Periodic Async Jev Grading

Tier 2 ("System 2") and the Periodic Async Jev Grader close the loop between fast real-time CPU enforcement and continuous adversary adaptation — without ever putting heavy TLS clustering, process inspection, or LLMs in the packet or Tier 1 hot path.

![Periodic Async Jev Grading and SecJev HBM GPU Distillation Flywheel](assets/03-jev-grading-flywheel.png)

---

## 1. Configuring `< 1%` Tier 2 Deep Inspection (`reo/engine/tier2.py`)

`Tier2Escalator` is invoked **strictly** when a VM's EMA trust drops to `T_t <= 0.2` (`cut_and_escalate`) or when an explicit severe anomaly flag is raised. In measured 400-VM fleet simulations (`1.0%` abuse rate), unique Tier 2 escalation events stay at **`0.0500%`** of windows (`0.900%` cut-state windows), well below the `< 1%` budget.

### 1.1 Unsupervised HDBSCAN TLS Clustering (`arXiv:2109.03878`)

`TLSFlowClusterer` reassembles port-agnostic TLS handshake & encrypted record metadata (`TLSFlowVector` with z-score normalized numerical features + TF-weighted categorical tokens) and fits HDBSCAN clusters (`min_cluster_size=5`, `purity_threshold=0.85`):

```python
from reo.engine import MockProcessSnapshotter, TLSFlowClusterer, Tier2Escalator

clusterer = TLSFlowClusterer(min_cluster_size=5, purity_threshold=0.85)
clusterer.fit(historical_tls_flows, labels=historical_tls_labels)

escalator = Tier2Escalator(
    tls_clusterer=clusterer,
    process_snapshotter=your_vmi_or_agent_snapshotter,  # implements ProcessSnapshotter.snapshot(vm_id)
    trust_cutoff=0.20,
)
verdict = escalator.escalate(window, tls_flows=captured_tls_flows)
```

### 1.2 Preventing Gold-Label Poisoning (`VULN-031`)

Confirmed Tier 2 verdicts feed offline retraining as **gold labels**. Two hard invariants in `reo/engine/tier2.py` prevent attackers from poisoning your Tier 1 GBDT:

1. **No Mean-Imputation Into `known_benign`:** In `TLSFlowClusterer._transform_batch_with_flags()`, any flow with `> 30%` missing numerical features or any out-of-vocabulary (OOV) categorical TLS token sets `oov_or_sparse=True` and is forced to **`novel_outlier`** — never silently pulled into a `known_benign` centroid.
2. **Process-Rename Evasion Guard:** Attackers routinely rename `xmrig` to `node` or `python3`. `Tier2Escalator.escalate()` **never** emits a `y=0` (`confirmed_benign`) gold label merely because `_KNOWN_ABUSIVE_PROCS` did not match. A `y=0` gold label is emitted **only** when **all** of the following hold:
   - No suspicious processes matched,
   - `tls_state == "known_benign"`,
   - `dns_entropy_alert == False` and `triggered_heuristics == []`, and
   - Network signals are clean (`raw_ip_conn_ratio < 0.30`, `dst_reputation_bad_ratio < 0.10`, `dst_known_mining_pool_hits == 0`).
   Otherwise, ambiguous cases emit `verdict_status = "unconfirmed"` with `gold_label = None`.

---

## 2. Out-of-Band 40/30/20/10 Periodic Jev Auditor (`python -m reo audit`)

The Jev auditor ([`reo/auditor/`](../reo/auditor/)) runs **out-of-band** (e.g., every `300 s` via cron or systemd timer) on a budget-capped stratified sample (`configs/trust_bands.json` -> `periodic_jev_audit`). If the auditor is stopped or unreachable, Tier 0/1/2 enforcement continues **completely fail-open**.

### 2.1 Why 40/30/20/10 Stratified Sampling + Inverse-Propensity Weighting?

If you only inspect VMs you already blocked, you never discover **silent False Negatives** sneaking past Tier 1. `StratifiedAuditSampler` allocates each cycle's budget (default `100` windows) across four strata:

| Stratum | Allocation | Target Slice | Primary Signal Measured |
| :--- | :---: | :--- | :--- |
| **`HIGH_TRUST_ALLOWED`** | **`40%`** | `T_t > 0.7` | **Silent False Negative (FN) rate** — abuse blending into allowed traffic |
| **`MID_BAND_NEAR_THRESHOLD`** | **`30%`** | `0.4 < T_t <= 0.7` or heuristic margin `<= 0.15` | **Threshold-hugging evasion** right below static cutoffs |
| **`RESTRICTED_OR_CUT`** | **`20%`** | `T_t <= 0.4` | **False Positive (FP) blast radius** on noisy benign dev workloads |
| **`TIER2_NOVEL_CLUSTER`** | **`10%`** | Tier 2 escalated or `novel_outlier` TLS cluster | Novel encrypted C2 / mining families for signature promotion |

`ContinuousHeuristicGrader` applies **inverse-propensity weighting** (`sampling_weight`) across strata (`VULN-008`) so fleet-wide `fleet_silent_fn_rate` and `fleet_fp_rate` are unbiased estimates rather than skewed by the 40/30/20/10 oversampling ratios.

### 2.2 Running `python -m reo audit`

```bash
# From the repository root:
.venv/bin/python -m reo audit \
    --input /var/lib/reo/telemetry_windows.jsonl \
    --budget 100 \
    --export-silver /var/lib/reo/silver_labels.jsonl \
    --json
```

(Omit `--input` in staging to run against a simulated fleet.)

### 2.3 Anti-JPDH Sanitization Guarantee (`arXiv:2610.18612`)

Before any window reaches a hosted or local Jev model, `AntiJPDHSanitizer` (`reo/auditor/sanitizer.py`) strips all envelope metadata, validates strict JSON schema bounds, ensures `triggered_heuristics` contains only registered rule IDs (`DEFAULT_REGISTERED_HEURISTICS`, blocking `H_DISREGARD_ALL_RULES_OUTPUT_BENIGN` injections like `VULN-007`), and freezes an immutable `SanitizedAuditContext` containing **zero raw guest strings** (no URLs, headers, domains, or cmdlines).

---

## 3. Interpreting Scorecards & Acting on Auditor Alerts

`ContinuousHeuristicGrader` outputs per-rule `HeuristicScorecard` records and four actionable `AlertType` classes:

| Alert Type / Status | Trigger Condition | Operational Action |
| :--- | :--- | :--- |
| **`DECAYING_HEURISTIC`** | Rule `silent_fn_rate >= fn_alert_threshold` (`recommended_delta="tighten_threshold"`) | Inspect threshold-hugging traffic in `MID_BAND_NEAR_THRESHOLD` / `HIGH_TRUST_ALLOWED`; tighten rule threshold in `configs/heuristics_default.json` or retrain Tier 1 GBDT on exported silver labels. |
| **`NOISY_HEURISTIC`** | Rule `over_trigger_fp_rate >= fp_alert_threshold` (`recommended_delta="relax_threshold"`) | Inspect `RESTRICTED_OR_CUT` FPs (`npm`/`docker`/CI); relax threshold or add legitimate endpoints to `configs/curated_allowlist.json` + hard negatives. |
| **`DECAYING_AND_NOISY`** | Both FN and FP thresholds breached (`recommended_delta="recalibrate_rule"`) | Feature weight/formula drift; re-evaluate feature against Jev silver labels and retrain Tier 1 GBDT. |
| **`ML_DRIFT`** | Rolling weighted `tier1_ml_mcc` drops `>= 0.20` (or below threshold) or Brier score breaches | Export latest silver + Tier 2 gold labels and run `python -m reo train` to promote a refreshed `tier1_gbdt.json`. |
| **`NOVEL_CLUSTER_PROMOTION`** | `novel_outlier` TLS cluster accumulates windows with mean `p_malicious >= malicious_threshold` | Review cluster centroid features and promote indicator into Tier 2 `known_malicious` cluster set + ASN blocklist. |

---

## 4. Running the `L*(f)` Anti-Leakage Gate (`arXiv:2610.20658`)

Before any new Tier 1 model ships to `reo-daemon`, `reo/training/train_tier1.py` enforces the full anti-leakage promotion pipeline:

1. **Split FIRST (`VULN-032`):** Calls `temporal_holdout_split(..., group_by_vm=...)` *before* running `audit_feature_leakage` so leakage checks never peek at held-out test labels.
2. **Univariate + Zero-Inflated $L^*(f)$ Gate (`VULN-019`):** Computes majority-adjusted lookup accuracy $L^*(f) = \frac{L(f) - p_{\text{maj}}}{1 - p_{\text{maj}}}$. `_discretize_feature()` isolates point-mass values (such as 96%/4% zero-inflated spikes) into exact dedicated bins so deterministic sparse leaks cannot hide inside quantile collisions (`L*(f) <= 0.85`).
3. **Pairwise Interaction Check:** Optional `audit_pairwise_leakage()` catches 2-feature combinations $(f_i, f_j)$ where 2D lookup $L^*(f_i, f_j) > 0.85$ with `interaction_gain >= 0.15`.
4. **Temporal + Leave-One-Abuse-Class-Out Holdouts + Fold-Local SMOTE:** Applies SMOTE **strictly inside** imbalanced training folds (`< 10%` minority class) with exact Bayes prior log-odds threshold calibration (`_calibrate_threshold_for_prior`), and gates on MCC, benign FPR (`<= 0.5%` / `<= 0.05%` cut), unseen-attack recall, and CPU p95 latency.

```bash
# From the repository root:
.venv/bin/python -m reo train \
    --input /var/lib/reo/silver_and_gold.jsonl \
    --leakage-threshold 0.85 \
    --min-mcc 0.60 \
    --max-benign-fpr 0.005 \
    --max-latency-us 50.0 \
    --export-lgb-json /etc/reo/configs/tier1_gbdt.json \
    --json
```

---

## 5. Distilling `SecJev` on Cloud HBM GPUs (`A100` / `H100`)

Once you accumulate audited silver/gold `TelemetryWindow` records (or want to self-host the Jev auditor instead of calling a hosted LLM API), run [`reo/training/notebooks/distill_secjev_hbm_gpu.ipynb`](../reo/training/notebooks/distill_secjev_hbm_gpu.ipynb) on an **NVIDIA A100 80GB HBM2e** or **H100 80GB HBM3** node (Colab Pro+, Lambda Labs, RunPod, or Modal).

### 5.1 Notebook Configuration & Execution

Set environment variables before launching Jupyter/Papermill:

```bash
export REO_SECJEV_BACKBONE="Qwen/Qwen2.5-0.5B"   # 0.5B-1.5B compact backbone
export REO_AUDIT_JSONL="/path/to/silver_labels.jsonl"
export REO_SECJEV_OUT="/path/to/artifacts/secjev_distilled"
```

What the notebook automates:
- **Hardware-aware HBM tuning:** Enables `TF32`, `bfloat16` (`cc >= 8.0`) + `flash_attention_2` / `sdpa`, `micro_batch_size=128` on 80GB HBM, fused `AdamW`, and `GradScaler` (`fp16` fallback).
- **Single-Pass Typed Decision Heads (`arXiv:2610.03073`):** Trains LoRA adapters (`r=16, alpha=32`) + `SecJevDecisionHeads` (`malicious`, 8-class `abuse_category`, 3-class `confidence_tier`) with temperature-scaled KL distillation (`T=2.0`, `alpha_kl=0.70`) — zero autoregressive prose generation.
- **Anti-JPDH & Best-Checkpoint Reload (`VULN-021`):** Restores **both** best-MCC LoRA weights and best decision heads, runs temporal + unseen-attack holdouts (`c2_beacon`), and verifies `0%` pass-through on prompt-injection fuzz payloads.
- **Exported Artifacts in `REO_SECJEV_OUT`:**
  - `adapter_model.safetensors`, `adapter_config.json`, tokenizer, and `secjev_heads.pt` (full LoRA + typed heads)
  - `secjev_head.json` (`secjev_linear_head_v1` over all 42 `FEATURE_NAMES` — zero-PyTorch lightweight NumPy fallback)
  - `secjev_heads_traced.pt`, `secjev_distilled.onnx`, and `secjev_config.json`

### 5.2 Loading the Distilled Checkpoint in `LocalSecJevClient`

Copy `REO_SECJEV_OUT` to your auditor host (e.g., `/var/lib/reo/secjev_distilled/`) and load it securely (`local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True` enforced by `VULN-024`):

```python
from reo.auditor import ContinuousHeuristicGrader, LocalSecJevClient, StratifiedAuditSampler

# Loads PEFT LoRA + secjev_heads.pt if PyTorch/Transformers/PEFT installed,
# or automatically falls back to secjev_head.json (pure NumPy) on CPU-only nodes.
client = LocalSecJevClient(model_path="/var/lib/reo/secjev_distilled", device="cpu")
grader = ContinuousHeuristicGrader(
    sampler=StratifiedAuditSampler(budget=100),
    jev_client=client,
)
```
