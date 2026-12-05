# Statistical Methodology and Equivalence Testing Report

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Phase:** 15.2 (Biostatistical Methodology & Equivalence Testing Protocol)  
**Date:** November 20, 2026  
**Status:** Authoritative Statistical Deliverable  

---

## 1. Biostatistical Methodology and Inferential Framework

In clinical machine learning, demonstrating that a new architecture is viable requires moving beyond point estimates and superficial significance claims. Phase 15.2 establishes a biostatistical testing framework tailored to the constraints of clinical federated learning on landmark intensive care cohorts.

### 1.1 The Equivalence vs. Superiority Paradigm
In personalized federated learning, researchers frequently claim that client-specific adapters "outperform" global federated baselines based purely on observed sample means (e.g., $0.72$ vs. $0.71$). However:
1. When sample sizes are moderate ($N_{\text{test}} = 241$, 28 mortality events), small empirical differences are often within sampling noise.
2. Conversely, failure to achieve $p < 0.05$ on a standard two-tailed difference test does **not** prove equivalence ("absence of evidence is not evidence of absence").
3. A personalized model that achieves **statistical equivalence** within a narrow margin while providing **lower inter-hospital variance** or **better local calibration** is clinically preferable to an unstable global model.

To resolve this, Phase 15.2 employs **Two One-Sided Tests (TOST)** alongside paired hypothesis testing.

---

## 2. Formal Two One-Sided Tests (TOST) Protocol

### 2.1 Equivalence Margin Definition
We pre-specify the clinical equivalence margin for discrimination:
$$\Delta_{\text{equiv}} = \pm 0.010 \quad \text{AUROC}$$
Any difference in AUROC $|\mu_d| < 0.010$ is defined as clinically negligible, whereas differences exceeding $0.010$ represent clinically meaningful shifts in ranking ability.

### 2.2 Hypothesis Structure
Let $d_s = \text{AUROC}_{\text{Personalized}, s} - \text{AUROC}_{\text{Global}, s}$ denote the paired difference in test AUROC for random seed $s \in \{1, \dots, n\}$.
The composite equivalence hypothesis tests two directional null hypotheses:
1. **Lower Bound Null:**
   $$H_{01}: \mu_d \le -\Delta_{\text{equiv}} \quad \text{vs.} \quad H_{11}: \mu_d > -\Delta_{\text{equiv}}$$
   Test statistic:
   $$t_1 = \frac{\bar{d} - (-\Delta_{\text{equiv}})}{s_d / \sqrt{n}}, \quad p_1 = 1 - F_{t, n-1}(t_1)$$
2. **Upper Bound Null:**
   $$H_{02}: \mu_d \ge +\Delta_{\text{equiv}} \quad \text{vs.} \quad H_{12}: \mu_d < +\Delta_{\text{equiv}}$$
   Test statistic:
   $$t_2 = \frac{\bar{d} - \Delta_{\text{equiv}}}{s_d / \sqrt{n}}, \quad p_2 = F_{t, n-1}(t_2)$$

### 2.3 Decision Rule
Statistical equivalence within $[-\Delta_{\text{equiv}}, +\Delta_{\text{equiv}}]$ is concluded at significance level $\alpha = 0.05$ if and only if **both** one-sided nulls are rejected:
$$p_{\text{TOST}} = \max(p_1, p_2) < 0.05$$
Equivalently, the two-sided $(1 - 2\alpha) = 90\%$ confidence interval for $\mu_d$ must fall entirely within $[-\Delta_{\text{equiv}}, +\Delta_{\text{equiv}}]$.

---

## 3. Calibration Metrics and Null Reference Baselines

### 3.1 Brier Score and Brier Skill Score (BSS)
The raw Brier score is the mean squared error of predicted probabilities:
$$\text{Brier} = \frac{1}{N_{\text{test}}} \sum_{i=1}^{N_{\text{test}}} (p_i - y_i)^2$$
In cohorts with low mortality prevalence ($\pi = 28 / 241 \approx 0.11618$), a naive null model predicting a constant prevalence $\hat{p}_i = \pi$ achieves an artificially low Brier score:
$$\text{Brier}_{\text{null}} = \pi (1 - \pi) = 0.11618 \times (1 - 0.11618) = \mathbf{0.102684}$$

Reporting raw Brier score without referencing $\text{Brier}_{\text{null}}$ creates a misleading impression of predictive accuracy. Phase 15.2 formally evaluates the **Brier Skill Score (BSS)**:
$$\text{BSS} = 1 - \frac{\text{Brier}}{\text{Brier}_{\text{null}}}$$
- $\text{BSS} > 0$: Model provides superior probabilistic calibration compared to the naive base-rate assigner.
- $\text{BSS} = 0$: Model provides zero added calibration value over the null prevalence baseline.
- $\text{BSS} < 0$: Model predictions are miscalibrated and inferior to assigning the cohort base rate.

### 3.2 Expected Calibration Error (ECE) and Risk Compression
ECE measures the weighted average absolute difference between predicted risk and observed empirical frequency across $M = 10$ uniform bins:
$$\text{ECE} = \sum_{m=1}^M \frac{|\mathcal{B}_m|}{N} \left| \text{acc}(\mathcal{B}_m) - \text{conf}(\mathcal{B}_m) \right|$$
*Methodological Caution (Phase 15.1.1 Rectification):* When a neural network suffers from under-confident predictions where all predicted probabilities are compressed into a narrow interval near the prevalence (e.g., $[0.08, 0.15]$), the ECE can appear deceptively small ($< 0.02$). ECE must therefore always be cross-referenced against the **calibration slope** and **Brier Skill Score** to detect probability compression.

### 3.3 Calibration Slope and Intercept
The logistic calibration curve fits true labels against predicted log-odds:
$$\text{logit}(P(Y=1 \mid p)) = \beta_0 + \beta_1 \cdot \text{logit}(p)$$
- **Calibration Intercept $\beta_0$ (Calibration-in-the-large):** Measures whether predictions systematically overestimate ($\beta_0 < 0$) or underestimate ($\beta_0 > 0$) overall mortality. Ideal: $\beta_0 = 0.0$.
- **Calibration Slope $\beta_1$ (Spread):** Measures whether predicted risks are too extreme ($\beta_1 < 1.0$) or too compressed ($\beta_1 > 1.0$). Ideal: $\beta_1 = 1.0$.

---

## 4. Patient-Clustered Resampling Methodology

Because clinical patients may have multiple ICU admissions or repeated landmark observations within an encounter, standard i.i.d. bootstrap resampling yields artificially narrow confidence intervals due to intra-patient correlation.

Phase 15.2 uses **Patient-Clustered Bootstrap Resampling**:
1. Identify the $U = 198$ unique patients (`uniquepid`) in the test cohort ($N=241$ encounters).
2. For each bootstrap iteration $b \in \{1, \dots, 1000\}$:
   - Sample $U$ patient IDs with replacement from the unique patient set.
   - Include **all encounters** belonging to the selected patients in bootstrap sample $\mathcal{D}_b^*$.
   - Recompute AUROC, AUPRC, raw Brier, and BSS on $\mathcal{D}_b^*$.
3. Extract the empirical 2.5th and 97.5th percentiles to construct the 95% patient-clustered confidence intervals.
