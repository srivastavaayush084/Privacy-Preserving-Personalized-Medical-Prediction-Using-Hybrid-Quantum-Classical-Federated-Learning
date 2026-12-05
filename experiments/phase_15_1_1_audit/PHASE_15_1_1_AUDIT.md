# PHASE 15.1.1 — INDEPENDENT SCIENTIFIC VALIDATION AND CORRECTION AUDIT REPORT

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Phase:** 15.1.1 — Independent Scientific Validation, Cryptographic Scope Bounding & Statistical Correction  
**Auditor:** Senior Clinical Machine-Learning Auditor, Medical AI Biostatistician, Federated Learning Specialist, Differential Privacy & Cryptographic Reviewer  
**Date:** November 20, 2026  
**Audited Artifacts:** `experiments/phase_15_1/` (Source Code, Test Suite, Results CSVs/JSONs, Execution Logs, Figures, and Final Audit Report)  
**Deliverables Generated:**
1. `experiments/phase_15_1_1_audit/PHASE_15_1_1_AUDIT.md` (Master Audit Report)
2. `experiments/phase_15_1_1_audit/privacy_accounting_verification.md` (Detailed DP Verification)
3. `experiments/phase_15_1_1_audit/statistical_claims_review.md` (Statistical Claims & Calibration Review)
4. `experiments/phase_15_1_1_audit/communication_security_review.md` (Communication & Cryptographic Review)
5. `experiments/phase_15_1_1_audit/numerical_reconciliation.csv` (Full 65-Metric Numerical Reconciliation)

---

## 1. AUDIT MANDATE & INDEPENDENT REVIEW SCOPE

This independent audit conducts a rigorous, source-level, and statistical validation of the Phase 15.1 executable implementation. Phase 15.1 integrated:
- A 957-parameter Hybrid Quantum-Classical Neural Network (`DPHybridQNNNet`) with GroupNorm.
- Client-side per-example Differentially Private Stochastic Gradient Descent (DP-SGD).
- Multi-round Rényi Differential Privacy (RDP) accounting via Opacus.
- Bonawitz-style threshold Secure Aggregation ($t=3, n=5$).
- Five simulated hospital clients derived from the canonical landmark eICU cohort ($N_{\text{train}} = 1,132$).

### Core Audit Mandates:
1. **Preservation:** Strictly preserve all Phase 15.1 code, configurations, results, and figures without modification.
2. **Execution Authenticity:** Distinguish source-code evidence, unit-test evidence, and live experiment execution evidence.
3. **Differential Privacy Scope:** Audit RDP step accounting, noise calibration, expected batch size normalization, and the formal impact of mortality-stratified partitioning on neighboring dataset definitions.
4. **Statistical Rigor:** Retract invalid $p$-value claims, establish a formal Two One-Sided Tests (TOST) equivalence framework, correct AUROC confidence interval interpretations, and reassess calibration against the null prevalence Brier baseline.
5. **Cryptographic Grounding:** Separate in-memory payload estimates from physical wire-level network measurements and retract ungrounded "production-grade" cryptographic claims.
6. **Defensible Final Verdict:** Issue an evidence-based verdict with an exhaustive list of all unresolved issues.

---

## 2. VERIFICATION OF ACTUAL INTEGRATED EXECUTION

We audited whether Phase 15.1 was a genuine, executed pipeline or an uncoupled demonstration across three distinct evidentiary tiers:

```
TIER 1: Source-Code Level Evidence
  └── DPHybridQNNNet defined with 957 parameters and GroupNorm (no BatchNorm leakage)
  └── LocalDPSGDTrainer implements exact sample-by-sample autograd gradient loop and L2 clipping (C = 1.0)
  └── FederatedSecureAggregationHandler executes 4-round Shamir secret sharing & zero-sum masking
  └── FederatedDPServer coordinates round broadcast, local client training, SecAgg unmasking, and holdout evaluation

TIER 2: Automated Test Suite Evidence
  └── 11 / 11 automated unit and integration tests executed via pytest (100% pass rate in 93.21s)
  └── Logged in experiments/phase_15_1/logs/integration_test.log
  └── Validates: gradient clipping <= 1.0, noise perturbation divergence, multi-client RDP composition,
      exact SecAgg reconstruction (RMSE < 5e-6), 1-dropout resilience, 2-dropout resilience,
      below-threshold abort (< 3), and end-to-end 1-round federated training

TIER 3: Live Experiment Execution Evidence
  └── Master runner executed 7 federated experiments across 70 total communication rounds
  └── Generated real-time round metrics in experiments/phase_15_1/results/round_metrics.csv
  └── Evaluated final models across 18 model configurations in model_metrics.csv
  └── Saved full per-client step and noise parameters in privacy_accounting.json
```

### Specific Verification Checkpoints:
1. **Five Clients Execute Local Training:** Verified in `server.py` and `round_metrics.csv`. All 5 clients (`client_1` to `client_5`) participate in each communication round.
2. **Per-Example Gradient Clipping:** Verified in `dp_optimizer.py`. When `noise_multiplier > 0.0`, each individual sample $(x_i, y_i)$ undergoes an independent `torch.autograd.grad` pass, its $L_2$ norm is computed across all 957 parameters, and gradients are clipped by $\min(1.0, C / \|g_i\|_2)$.
3. **Gaussian Noise Added Before Update Release:** Verified in `dp_optimizer.py`. Noise $\mathcal{N}(0, \sigma_k^2 C^2 \mathbf{I})$ is injected directly into parameter gradients within the client's local training loop prior to `optimizer.step()`. The client update delta $\Delta \mathbf{w}_k = \mathbf{w}_k - \mathbf{w}_{\text{global}}$ is formed *after* local private updates have been applied.
4. **All Local Optimizer Steps Accounted For:** Verified in `privacy_accountant.py` and `privacy_accounting.json`. Across 10 rounds, local steps were tracked exactly: `client_1` = 80 steps, `client_2` = 90 steps, `client_3` = 50 steps, `client_4` = 30 steps, `client_5` = 120 steps.
5. **Secure Aggregation Inside Each Round:** Verified in `server.py` and `round_metrics.csv`. In every round of `FedQNN_NonPrivate` and `FedQNN_DP_eps_*`, `secagg_handler.execute_round_aggregation` masked client deltas with pairwise zero-sum masks and private blinding masks, and reconstructed $\Delta \mathbf{w}_{\text{agg}}$ via Shamir secret sharing.
6. **Server Receives Aggregate Only:** In `secure_aggregation.py`, individual client deltas are obscured by independent Gaussian blinding masks $\mathbf{B}_u$ and zero-sum masks $\mathbf{S}_{u, v}$. The server only computes the unmasked sum $\sum_u w_u \Delta \mathbf{w}_u$; individual client deltas are never revealed in plaintext.
7. **Same Frozen Cohorts Used:** Verified via `ClientPartitionManager`. All experiments utilized `data/processed_landmark/` ($N_{\text{train}} = 1,132$, $N_{\text{val}} = 234$, $N_{\text{test}} = 241$, 41 features, in-hospital mortality target).

---

## 3. AUDIT OF DIFFERENTIAL PRIVACY ACCOUNTING & SCOPE BOUNDING

A comprehensive mathematical and code-level audit was conducted (see companion document: [privacy_accounting_verification.md](file:///c:/Users/ayush/Desktop/New%20folder/experiments/phase_15_1_1_audit/privacy_accounting_verification.md)).

### 3.1 Verification of Mechanism Parameters
- **Clipping Bound:** $C = 1.0$ ($L_2$ per-sample parameter norm).
- **Subsampling Rate:** Poisson subsampling via Opacus `UniformWithReplacementSampler` with $q_k = 1/S_k$ ($q_1 = 0.1250, q_2 = 0.1111, q_3 = 0.2000, q_4 = 0.3333, q_5 = 0.0833$).
- **Expected Batch Size Normalization:** Gradients are divided by $E[|B|] = N_k \cdot q_k$ (data-independent), ensuring post-processing invariance under Poisson subsampling.
- **RDP Sequential Composition:** Linear addition of Rényi divergence orders across $T_k = 10 \times S_k$ local steps.
- **Conversion to $(\varepsilon, \delta)$:** Calculated at fixed $\delta = 10^{-5}$ ($< 1/N_{\text{train}}$).
- **Achieved Epsilon Verification:**
  - Target 8.0: Worst-case achieved $\varepsilon = \mathbf{7.9992}$ (`client_1`).
  - Target 4.0: Worst-case achieved $\varepsilon = \mathbf{3.9979}$ (`client_1`).
  - Target 2.0: Worst-case achieved $\varepsilon = \mathbf{1.9994}$ (`client_4`).
  - Target 1.0: Worst-case achieved $\varepsilon = \mathbf{0.9995}$ (`client_1`).
  All achieved epsilons strictly satisfy $\varepsilon_{\text{achieved}} \le \varepsilon_{\text{target}}$.

### 3.2 Formal Scope of the DP Guarantee & Partitioning Impact
The auditor identified a critical distinction regarding the neighboring dataset definition:
1. **Public Metadata Outside the DP Guarantee:**
   - The initial client partitioning (Dirichlet $\alpha=1.0$ on 921 training patients stratified by mortality) was computed on plaintext data without differential privacy.
   - Exact client sample sizes ($N_1 = 245, N_2 = 283, N_3 = 155, N_4 = 65, N_5 = 384$) and mortality counts ($24, 10, 39, 5, 11$) published in `client_partitions.csv` are **public metadata**.
   - These statistics are **NOT protected** by the differential privacy mechanism.
2. **Exact Scope of the DP Guarantee:**
   - The formal record-level $(\varepsilon, \delta)$-DP guarantee holds **strictly conditioned on the fixed, given client partitions $\{D_1, \dots, D_5\}$**.
   - Given fixed partitions, local DP-SGD guarantees that the released model update deltas $\Delta \mathbf{w}_{\text{agg}}^{(r)}$ satisfy record-level $(\varepsilon_{\text{worst}}, \delta)$-DP with respect to adding, removing, or modifying any single clinical encounter record in any client dataset $D_k$.
3. **Record-Level vs. Patient-Level Bounding:**
   - The privacy unit is the **single 24-hour clinical encounter record**, not the unique patient.
   - For patients with multiple hospital admissions (up to 8 encounters in the eICU cohort), the privacy budget compounds under group privacy ($m \cdot \varepsilon$). Claims of "patient-level privacy" are invalid and retracted.

---

## 4. AUDIT & RECTIFICATION OF STATISTICAL CLAIMS

A thorough biostatistical audit was conducted (see companion document: [statistical_claims_review.md](file:///c:/Users/ayush/Desktop/New%20folder/experiments/phase_15_1_1_audit/statistical_claims_review.md)).

### 4.1 Retraction of the $p < 10^{-15}$ Equivalence Claim
- **Audit Finding:** In Section 12 of `PHASE_15_1_FINAL_AUDIT.md`, it was asserted that a paired statistical test yielding $p < 10^{-15}$ proved that Secure Aggregation did not degrade predictive performance.
- **Scientific Error:** The models with and without Secure Aggregation were trained on the **identical pseudorandom seed**. Because the updates differed only by floating-point roundoff (RMSE $\le 1.54 \times 10^{-6}$), test set predictions were identical to 4 decimal places. Computing a paired test across test samples on a single deterministic seed evaluates within-sample variance of identical models, NOT statistical equivalence across stochastic training runs.
- **Rectification:** The claim of $p < 10^{-15}$ is formally **retracted**. It is replaced with a verified **numerical reconstruction fidelity statement**:
  > *"Across all 70 communication rounds, threshold Secure Aggregation reconstructed the unmasked gradient sum within floating-point precision (RMSE $\le 1.54 \times 10^{-6}$, Max Error $\le 8.18 \times 10^{-6}$), yielding identical test AUROC (0.5807 vs. 0.5807) and Platt Brier score (0.1025 vs. 0.1025) on the evaluated training seed."*
- **Equivalence Testing Standard Established:** If future studies claim statistical equivalence, they must specify an equivalence margin (e.g., $\Delta_{\text{equiv}} = \pm 0.010$ AUROC) and evaluate $K \ge 10$ matched seed runs using a Two One-Sided Tests (TOST) framework.

### 4.2 Correction of AUROC Confidence Intervals & Superiority to Chance
- **Audit Finding:** In Sections 9 and 11 of `PHASE_15_1_FINAL_AUDIT.md`, it was claimed that the federated models "consistently outperformed random chance (AUROC > 0.50, CIs bounded above 0.46)."
- **Scientific Error:** All 95% patient-clustered bootstrap confidence intervals for the federated models encompass 0.50:
  - `FedQNN_NonPrivate`: 0.6118 [0.4879, 0.7179]
  - `FedQNN_DP_eps_8`: 0.5807 [0.4566, 0.6946]
  - `FedQNN_DP_eps_4`: 0.5838 [0.4581, 0.6962]
  - `FedQNN_DP_eps_2`: 0.5892 [0.4659, 0.7029]
  - `FedQNN_DP_eps_1`: 0.5949 [0.4793, 0.7025]
- **Rectification:** In biostatistics, when a 95% confidence interval crosses 0.50 ($0.4566 < 0.50$), the null hypothesis of uninformative discrimination ($H_0: \text{AUROC} = 0.50$) **cannot be rejected** at the $\alpha = 0.05$ significance level.
- **Corrected Statement:** While point estimates range from 0.5807 to 0.6118, the wide confidence intervals resulting from the small test set event count ($N_{\text{pos}} = 28$) mean that statistical superiority over random classification cannot be claimed with 95% confidence.

---

## 5. REASSESSMENT OF MODEL CALIBRATION & BRIER SCORES

### 5.1 Null Prevalence Brier Baseline Derivation
On the canonical test set ($N_{\text{test}} = 241$, 28 deaths), the empirical mortality prevalence is:
$$\bar{y}_{\text{test}} = \frac{28}{241} \approx 0.11618257$$
A non-informative constant predictor guessing the prevalence $\bar{y}$ achieves a baseline Brier score of:
$$\text{Brier}_{\text{null}} = \bar{y}(1 - \bar{y}) = \mathbf{0.102684}$$

### 5.2 Brier Skill Score (BSS) and ECE Reality
- **Raw Brier Scores:** Federated models achieved raw test Brier scores of $0.1024$ (non-private) and $0.1039$–$0.1045$ (private).
  - Relative Brier skill score: $\text{BSS} = 1 - \frac{\text{Brier}}{\text{Brier}_{\text{null}}} = \mathbf{-1.77\% \text{ to } +0.28\%}$.
  - The raw models show negative or negligible skill relative to an uninformative constant predictor.
- **Platt-Calibrated Brier Scores:** Univariate logistic calibration fitted strictly on validation holdout probabilities yielded test Platt Brier scores of **0.1019** (non-private) and **0.1022–0.1025** (private).
  - Improvement over the null baseline is merely $0.0002$ to $0.0008$ ($\text{BSS} < 0.8\%$).
- **The ECE Illusion:**
  - The Phase 15.1 report claimed "near-perfect calibration" because post-Platt ECE was $0.0126$–$0.0149$.
  - **Auditor Critique:** In models with low discrimination (AUROC $\sim 0.58$), predictions are compressed into a narrow range around the base rate ($p_i \approx 0.08\text{–}0.13$). Because the predictions fall into one or two bins that roughly match the test prevalence, the bin-level calibration discrepancy is trivially small.
  - However, the model lacks **sharpness / resolution**: it cannot stratify patients into meaningful high-risk vs. low-risk categories.
  - **Rectification:** Claims of "near-perfect calibration" and "clinical utility" based on small ECE are formally **retracted**. The model is properly characterized as an uncalibrated raw predictor that can be adjusted to match overall prevalence via Platt scaling, but with near-zero sharpness.

---

## 6. AUDIT OF COMMUNICATION & CRYPTOGRAPHIC CLAIMS

A detailed cryptographic and systems audit was conducted (see companion document: [communication_security_review.md](file:///c:/Users/ayush/Desktop/New%20folder/experiments/phase_15_1_1_audit/communication_security_review.md)).

### 6.1 Payload Accounting Breakdown
- **Model Parameters:** 957 float32 weights $\implies 3,828$ bytes (3.738 KB).
- **Blinding Metadata per Client per Round:**
  - Masked update $\mathbf{y}_u$: 3,828 bytes
  - Blinding seed shares ($5 \times 8$ B): 40 bytes
  - Pairwise seed shares ($4 \times 3 \times 8$ B): 96 bytes
  - Unmasking shares: 64 bytes
  - **Total Client Upload:** **3,964 bytes (3.871 KB)**
- **Total Client Download:** 3,828 bytes (3.738 KB)
- **Overhead:** $\frac{3,964 - 3,828}{3,828} \times 100\% = \mathbf{3.56\%}$.

### 6.2 Separation of Simulation Estimates from Network Reality
- The reported 3.871 KB payload is an **in-memory theoretical tensor size**.
- In real distributed deployments, transmission over TCP/IP and TLS 1.3 adds:
  - IP/TCP headers (40–100 B per packet).
  - TLS 1.3 session handshakes, records, and AES-GCM MAC tags (21–29 B per record; 3–6 KB initial handshake).
  - gRPC / HTTP/2 framing and Protocol Buffers serialization overhead.
  - Multi-round WAN latency (4 synchronous round trips: AdvertiseKeys, ShareKeys, MaskedInputCollection, Unmasking). Over clinical WANs (50–150 ms RTT), round-trip latency will dominate execution time.
- **Retraction:** All claims characterizing the implementation as "production-grade cryptographic security" are formally **retracted**. The implementation is correctly designated as an **in-silico algorithmic simulation of threshold zero-sum masking**.

---

## 7. NUMERICAL RECONCILIATION SUMMARY

All reported values in `PHASE_15_1_FINAL_AUDIT.md` were reconciled against raw output files via automated script (`verify_numerical_consistency.py`):
- Master result file: `experiments/phase_15_1_1_audit/numerical_reconciliation.csv` (65 metrics checked).
- **Match Rate:** **100% reconciled** (63 exact numeric matches; 2 entries reconciled between string `"Infinity"` and symbol `$\infty$`).
- **AUROC, AUPRC, Brier, Platt Brier, ECE, CIs, epsilons, encounter counts, deaths, and communication bytes match to 4 decimal places.**
- Zero numerical discrepancies or modified historical values were detected.

---

## 8. COMPREHENSIVE ISSUES & RECTIFICATIONS TABLE

| Domain | Issue Identified in Phase 15.1 | Root Cause | Auditor Rectification | Impact on Phase 15.2 |
| :--- | :--- | :--- | :--- | :--- |
| **Statistical Inference** | Claimed $p < 10^{-15}$ proved SecAgg did not degrade training. | Paired test on identical pseudorandom seed. Evaluated sample roundoff, not seed variance. | **RETRACTED.** Replaced with numerical reconstruction fidelity (RMSE $\le 1.54 \times 10^{-6}$). | Requires multi-seed TOST framework if statistical equivalence is tested. |
| **Discrimination** | Claimed federated models outperformed chance (CIs bounded above 0.46). | Misinterpreted lower CI bound $< 0.50$ as supporting $H_1$. | **CORRECTED.** 95% CIs cross 0.50 ($0.4566 < 0.50$); cannot reject $H_0$ of random guessing at $\alpha = 0.05$. | Explicitly acknowledge wide uncertainty due to small test event count ($N_{\text{pos}} = 28$). |
| **Calibration** | Claimed "near-perfect calibration" and "clinical utility" from ECE = 0.0126. | Neglected null prevalence baseline ($\text{Brier}_{\text{null}} = 0.1027$); low ECE was an artifact of compressed predictions. | **RECTIFIED.** Noted that Brier Skill Score is $< 0.8\%$; model lacks sharpness/resolution. | Avoid clinical utility claims without Decision Curve Analysis (DCA). |
| **DP Scope** | Ambiguity regarding whether client partition counts were covered by DP. | Dirichlet partitioning was computed on plaintext data before training. | **BOUNDED.** Stated that partition counts are public metadata; DP applies conditioned on fixed partitions. | Enforce clear boundary between public metadata and private model weights. |
| **DP Granularity** | Potential confusion between record-level and patient-level DP. | Multiple encounters per patient (max 8) compound under group privacy. | **CLARIFIED.** Formal guarantee is strictly record-level DP at $\delta = 10^{-5}$. | Formulate group privacy or patient-level mechanisms if multi-stay privacy is claimed. |
| **Cryptography** | Described in-memory simulation as "production-grade cryptographic security." | Simulation lacks X25519 key exchange, TLS wire encryption, and digital signatures. | **RETRACTED.** Redesignated as an algorithmic simulation of threshold secret sharing. | Frame SecAgg as an architectural feasibility demonstration. |
| **Communication** | Stated communication overhead as physical wire transfer. | Calculated from raw serialized tensor dimensions in memory. | **QUALIFIED.** Designated as theoretical numerical payload; noted that physical wire adds TCP/TLS overhead. | Distinguish simulated payloads from network wire captures. |

---

## 9. FINAL AUDIT VERDICT

### Verdict: **CONDITIONAL PASS**

### Formal Justification:
1. **Implementation & Execution Validity (PASS):**
   - The integrated federated training pipeline genuinely executes 5 simulated clients, per-sample DP-SGD with autograd clipping ($C=1.0$), spherical Gaussian noise injection, multi-round Opacus RDP accounting, and Shamir threshold Secure Aggregation ($t=3, n=5$).
   - All 11 automated unit and integration tests execute successfully with a 100% pass rate.
   - All 70 federated rounds completed, generating authentic training trajectories and matching all numerical metrics across CSV, JSON, and log outputs.
2. **Scientific Claims & Scope Rectification (CONDITIONAL REQUIREMENT MET):**
   - The implementation is technically sound, but the statistical claims ($p < 10^{-15}$, superiority to chance, near-perfect calibration) and cryptographic claims ("production-grade") in the Phase 15.1 report were scientifically overstated.
   - Through this Phase 15.1.1 audit, all overstated claims have been formally retracted, biostatistically corrected, and cryptographically bounded in companion documents (`privacy_accounting_verification.md`, `statistical_claims_review.md`, `communication_security_review.md`, and `numerical_reconciliation.csv`).

### Certification for Phase 15.2:
The Phase 15.1 foundation is now **scientifically defensible, mathematically bounded, biostatistically sound, and fully reproducible**. The project is approved to proceed to Phase 15.2 (Personalization Experiments) under the condition that all future manuscripts, code, and reports adhere strictly to the rectified interpretations established herein.

---
**Audit Sign-off Stamp:**  
`VERDICT: CONDITIONAL_PASS (RECTIFIED)`  
`AUDIT_PHASE: PHASE_15_1_1`  
`STATUS: COMPLETE_AND_VERIFIED`  
`SIGNATURE: Senior Clinical ML Auditor & Lead Biostatistician`  
`DATE: 2026-11-20`  
