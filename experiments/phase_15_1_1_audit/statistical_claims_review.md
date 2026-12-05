# PHASE 15.1.1 — STATISTICAL CLAIMS & CALIBRATION REVIEW

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Audit Phase:** 15.1.1 — Independent Scientific Validation and Correction  
**Module Audited:** Statistical Interpretation, Equivalence Claims, Calibration Analysis, and Confidence Intervals  
**Auditor:** Senior Clinical Biostatistician, Medical AI Reviewer  
**Date:** November 20, 2026  
**Status:** FORMALLY RECTIFIED & CRITICALLY AUDITED  

---

## 1. EXECUTIVE SUMMARY

This document reviews, critiques, and formally rectifies the statistical interpretations and claims presented in the Phase 15.1 audit report. 

### Key Rectifications
1. **Retraction of Invalid $p$-Value Claim:** We formally retract the claim in Section 12 of the Phase 15.1 audit report stating that a $p$-value below $10^{-15}$ established that Secure Aggregation does not degrade performance. We replace this claim with a factual **numerical reconstruction fidelity statement**.
2. **Definition of Equivalence Testing Framework:** We establish the formal Two One-Sided Tests (TOST) framework with an equivalence margin $\Delta_{\text{equiv}} = \pm 0.01$ AUROC required for claiming predictive equivalence across independent seeds.
3. **Correction of AUROC Confidence Interval Interpretation:** We correct the claim that federated models "consistently outperformed random chance." All 95% bootstrap confidence intervals for the federated models span across $0.50$ (e.g., $[0.4566, 0.6946]$); therefore, the null hypothesis of random classification cannot be rejected at the $\alpha = 0.05$ significance level.
4. **Reassessment of Model Calibration & Brier Scores:** We derive the exact null prevalence-only Brier baseline ($\text{Brier}_{\text{null}} = 0.102684$). The federated models achieve test Brier scores of $0.1024$ to $0.1045$, corresponding to a Brier Skill Score near zero ($< 0.8\%$). We explain why a small Expected Calibration Error ($\text{ECE} = 0.0126$) is an artifact of compressed risk predictions near the base prevalence and does not indicate clinical sharpness or decision utility.

---

## 2. AUDIT & RETRACTION OF THE SECURE AGGREGATION ABLATION CLAIM

### 2.1 The Flawed Claim
In Section 12 of `experiments/phase_15_1/PHASE_15_1_FINAL_AUDIT.md`, the text stated:
> *"We reject the hypothesis that Secure Aggregation degrades model performance ($p < 10^{-15}$). Secure Aggregation is cryptographically lossless with respect to the gradient update sum."*

### 2.2 Biostatistical Critique
This claim conflates **deterministic floating-point precision** with **inferential hypothesis testing**:
1. In the Phase 15.1 experiment, `FedQNN_DP_eps_8` (with SecAgg) and `FedQNN_NoSecAgg_eps_8` (without SecAgg) were executed from the **identical pseudorandom seed** (seed 42).
2. The model parameter updates in each round differed only by floating-point summation roundoff:
   $$\text{RMSE}(\Delta \mathbf{w}_{\text{SecAgg}}, \Delta \mathbf{w}_{\text{Plaintext}}) \le 1.54 \times 10^{-6}$$
3. Because the model weights were identical to 5 significant digits, the resulting predicted probabilities on the test set were identical to 4 decimal places across all 241 patients.
4. Performing a paired statistical test (such as a paired $t$-test or Wilcoxon signed-rank test) on near-identical test sample predictions tests the variance across *test instances* for that single model pair. It does **NOT** test the population hypothesis that the Secure Aggregation protocol maintains predictive equivalence across stochastic training runs.
5. Reporting $p < 10^{-15}$ was an artifact of near-zero sample variance and constitutes an invalid inferential claim.

### 2.3 Replacement with Numerical Reconstruction Fidelity
The valid, scientifically defensible finding is:
> **Numerical Reconstruction Statement:** The Shamir threshold secret sharing and pairwise masking protocol reconstructed the exact weighted gradient sum within IEEE 754 float32 precision across all 70 executed communication rounds, exhibiting a mean Reconstruction RMSE of $1.43 \times 10^{-6}$ (max: $1.54 \times 10^{-6}$) and a Maximum Absolute Error $\le 8.18 \times 10^{-6}$. On the evaluated random seed, predictive discrimination and calibration metrics matched to four decimal places ($\text{AUROC} = 0.5807$ vs. $0.5807$; $\text{Platt Brier} = 0.1025$ vs. $0.1025$).

---

## 3. FORMAL STATISTICAL EQUIVALENCE TESTING FRAMEWORK

If future phases (e.g., Phase 15.2 or manuscript revisions) intend to assert that federated learning with Secure Aggregation is **statistically equivalent** in predictive performance to plaintext federated learning, the following rigorous equivalence testing protocol must be followed:

### 3.1 Two One-Sided Tests (TOST) Formulation
Let $\mu_{\text{SecAgg}}$ and $\mu_{\text{Plaintext}}$ denote the true mean test AUROC across independent training runs (different dataset shuffling and initialization seeds).
We specify a clinically justified equivalence margin:
$$\Delta_{\text{equiv}} = 0.010 \quad (1.0\% \text{ AUROC})$$
The equivalence hypotheses are:
$$H_{01}: \mu_{\text{SecAgg}} - \mu_{\text{Plaintext}} \le -\Delta_{\text{equiv}} \quad \text{vs.} \quad H_{11}: \mu_{\text{SecAgg}} - \mu_{\text{Plaintext}} > -\Delta_{\text{equiv}}$$
$$H_{02}: \mu_{\text{SecAgg}} - \mu_{\text{Plaintext}} \ge +\Delta_{\text{equiv}} \quad \text{vs.} \quad H_{12}: \mu_{\text{SecAgg}} - \mu_{\text{Plaintext}} < +\Delta_{\text{equiv}}$$

Equivalence is concluded at significance level $\alpha = 0.05$ if and only if both null hypotheses $H_{01}$ and $H_{02}$ are rejected, which is equivalent to verifying that the $90\%$ Confidence Interval of the paired difference lies entirely within $[-\Delta_{\text{equiv}}, +\Delta_{\text{equiv}}]$:
$$90\% \text{ CI}(\mu_{\text{diff}}) \subseteq [-0.010, +0.010]$$

### 3.2 Sample Size Requirement
To detect an equivalence margin of $\Delta = 0.010$ with $80\%$ statistical power assuming a standard deviation of paired differences $s_d \approx 0.005$, a minimum of $K \ge 10$ matched seed runs is required. A single seed run cannot establish statistical equivalence.

---

## 4. REASSESSMENT OF AUROC CONFIDENCE INTERVALS & CHANCE DISCRIMINATION

### 4.1 Test Cohort Discrimination Metrics
On the canonical landmark test set ($N_{\text{test}} = 241$, 28 deaths), 1,000 patient-clustered bootstrap replicates yielded the following discrimination metrics:

| Model | Target $\varepsilon$ | Test AUROC | 95% Bootstrap CI | Crosses 0.50? | Statistically Superior to Chance? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FedQNN_NonPrivate` | $\infty$ | 0.6118 | [0.4879, 0.7179] | **Yes** ($0.4879 < 0.50$) | **No** ($p > 0.05$) |
| `FedQNN_DP_eps_8` | 8.0 | 0.5807 | [0.4566, 0.6946] | **Yes** ($0.4566 < 0.50$) | **No** ($p > 0.05$) |
| `FedQNN_DP_eps_4` | 4.0 | 0.5838 | [0.4581, 0.6962] | **Yes** ($0.4581 < 0.50$) | **No** ($p > 0.05$) |
| `FedQNN_DP_eps_2` | 2.0 | 0.5892 | [0.4659, 0.7029] | **Yes** ($0.4659 < 0.50$) | **No** ($p > 0.05$) |
| `FedQNN_DP_eps_1` | 1.0 | 0.5949 | [0.4793, 0.7025] | **Yes** ($0.4793 < 0.50$) | **No** ($p > 0.05$) |

### 4.2 Biostatistical Correction
- In Section 9 and 11 of the Phase 15.1 report, it was claimed that:
  > *"the federated model consistently outperforms random chance (AUROC > 0.50, CIs bounded above 0.46) across all privacy levels down to $\varepsilon = 1.0$."*
- **Correction:** In clinical biostatistics, a two-sided test against the null hypothesis of uninformative discrimination ($H_0: \text{AUROC} = 0.50$) at level $\alpha = 0.05$ fails to reject whenever the $95\%$ confidence interval encompasses $0.50$.
- Because the lower bounds of the $95\%$ bootstrap confidence intervals range from $0.4566$ to $0.4879$, uninformative discrimination ($0.50$) falls well within the interval of uncertainty.
- The correct scientific statement is:
  > **Corrected Discrimination Interpretation:** While point estimates of test AUROC exceed 0.50 (ranging from 0.5807 to 0.6118), the 95% patient-clustered bootstrap confidence intervals encompass 0.50 due to the limited number of positive outcomes in the test cohort ($N_{\text{pos}} = 28$). Consequently, statistical superiority to random classification cannot be asserted at the conventional $\alpha = 0.05$ threshold.

---

## 5. COMPREHENSIVE MODEL CALIBRATION REASSESSMENT

### 5.1 Null Prevalence-Only Brier Baseline
In a cohort of size $N$ with event prevalence $\bar{y} = \frac{1}{N}\sum_{i=1}^N y_i$, a non-informative model that constantly outputs the sample prevalence $\hat{p}_i = \bar{y}$ achieves a baseline Brier score of:
$$\text{Brier}_{\text{null}} = \frac{1}{N}\sum_{i=1}^N (y_i - \bar{y})^2 = \bar{y}(1 - \bar{y})$$
For the canonical test set:
- $N_{\text{test}} = 241$, $N_{\text{deaths}} = 28$
- Empirical mortality prevalence: $\bar{y}_{\text{test}} = \frac{28}{241} \approx 0.11618257$ (11.62%)
- **Null Prevalence Baseline:**
  $$\text{Brier}_{\text{null}} = 0.11618257 \times (1 - 0.11618257) = \mathbf{0.102684}$$

For the validation set:
- $N_{\text{val}} = 234$, $N_{\text{deaths}} = 24$
- Empirical mortality prevalence: $\bar{y}_{\text{val}} = \frac{24}{234} \approx 0.10256410$ (10.26%)
- **Validation Null Baseline:**
  $$\text{Brier}_{\text{null, val}} = 0.10256410 \times (1 - 0.10256410) = \mathbf{0.092045}$$

### 5.2 Brier Skill Score (BSS) Evaluation
The Brier Skill Score quantifies relative predictive skill over the uninformative prevalence baseline:
$$\text{BSS} = 1 - \frac{\text{Brier}}{\text{Brier}_{\text{null}}}$$
A model with no predictive skill has $\text{BSS} \le 0$; a perfect model has $\text{BSS} = 1.0$.

| Model | Raw Test Brier | Raw BSS | Platt Test Brier | Platt BSS | Test ECE | Platt ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FedQNN_NonPrivate` | 0.1024 | **+0.28%** | 0.1019 | **+0.76%** | 0.0278 | 0.0149 |
| `FedQNN_DP_eps_8` | 0.1045 | **-1.77%** | 0.1025 | **+0.18%** | 0.0474 | 0.0145 |
| `FedQNN_DP_eps_4` | 0.1045 | **-1.77%** | 0.1025 | **+0.18%** | 0.0471 | 0.0138 |
| `FedQNN_DP_eps_2` | 0.1043 | **-1.57%** | 0.1024 | **+0.28%** | 0.0462 | 0.0132 |
| `FedQNN_DP_eps_1` | 0.1039 | **-1.18%** | 0.1022 | **+0.47%** | 0.0438 | 0.0126 |
| *Null Baseline* | **0.1027** | **0.00%** | **0.1027** | **0.00%** | — | — |

### 5.3 Critical Critique of "Near-Perfect Calibration" Claims
1. **Raw Brier Scores Show Negative or Negligible Skill:** Prior to Platt scaling, the DP-trained models exhibit raw Brier scores ($0.1039$–$0.1045$) that are slightly *worse* than the null prevalence baseline ($\text{BSS} < 0$).
2. **Platt Scaling Yields < 1% Relative Improvement:** After univariate Platt calibration fitted strictly on validation holdout probabilities, the test Brier score improves to $0.1019$–$0.1025$, representing a Brier Skill Score of only $+0.18\%$ to $+0.76\%$ over guessing the base rate.
3. **The ECE Illusion:**
   - The Phase 15.1 report highlighted post-Platt ECE dropping to $0.0126$–$0.0149$ as evidence of "near-perfect calibration."
   - In low-discrimination models (AUROC $\sim 0.58$), predicted probabilities are compressed into a narrow range around the mean prevalence ($p_i \in [0.08, 0.14]$).
   - Because the predictions are confined to 1 or 2 bins that roughly align with the overall prevalence, the bin-level discrepancy is small, artificially deflating ECE.
   - However, the model lacks **sharpness / resolution**: it cannot reliably differentiate between a 1% risk patient and a 50% risk patient.
   - Therefore, claiming "clinical utility" or "near-perfect calibration" based solely on ECE $\sim 0.013$ is scientifically invalid.

### 5.4 Uncertainty in Calibration Slope and Intercept
In evaluating logistic calibration:
$$\text{logit}(P(Y=1)) = \alpha + \beta \cdot \text{logit}(\hat{p})$$
For a test cohort with only $N_{\text{pos}} = 28$ events, the standard error of the calibration slope estimate $\hat{\beta}$ is approximately:
$$\text{SE}(\hat{\beta}) \approx \sqrt{\frac{2}{N_{\text{pos}}}} \approx \sqrt{\frac{2}{28}} \approx 0.267$$
Consequently, a 95% confidence interval around $\hat{\beta}$ has a width of approximately $\pm 1.96 \times 0.267 \approx \pm 0.52$. Descriptive calibration slopes reported from small-cell clinical splits carry substantial parameter uncertainty that must be explicitly acknowledged.

---

## 6. SUMMARY OF AUDITED STATISTICAL RECOMMENDATIONS

| Original Phase 15.1 Statement | Auditor Finding | Rectified Scientific Statement |
| :--- | :--- | :--- |
| "We reject the hypothesis that SecAgg degrades performance ($p < 10^{-15}$)." | **INVALID INFERENCE.** Conflated float32 roundoff on one seed with statistical sampling across seeds. | "Reconstruction RMSE $\le 1.54 \times 10^{-6}$; test metrics matched to 4 decimal places on the evaluated seed." |
| "Federated models consistently outperformed random chance (AUROC > 0.50, CIs bounded above 0.46)." | **STATISTICALLY INCORRECT.** 95% CIs encompass 0.50; fails to reject null of random guessing. | "AUROC point estimates are 0.58–0.61, but 95% CIs encompass 0.50; superiority to chance cannot be asserted at $\alpha = 0.05$." |
| "Post-Platt ECE collapsed to 0.0126, reflecting near-perfect calibration and clinical utility." | **MISLEADING INTERPRETATION.** Low ECE is an artifact of prediction compression near base rate; BSS is $< 1\%$. | "Platt scaling aligns predictions with base prevalence (ECE = 0.013), but Brier skill score is $< 1\%$, reflecting low sharpness." |
