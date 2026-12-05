# Client Heterogeneity and Hospital Disparity Analysis

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Phase:** 15.2 (Hospital Site Heterogeneity & Performance Disparity Audit)  
**Date:** November 20, 2026  
**Status:** Authoritative Client Heterogeneity Deliverable  

---

## 1. Clinical Context and Non-IID Partition Formulation

Federated learning in critical care differs fundamentally from distributed training on consumer devices. In multi-center healthcare networks:
- **Case Mix Variation:** Specialized tertiary surgical units treat severely ill trauma and septic shock patients, while community hospitals primarily manage post-operative recovery or diabetic ketoacidosis.
- **Prevalence Shift:** Baseline in-hospital mortality rates vary by nearly an order of magnitude across clinical units.
- **Sample Size Imbalance:** Major academic medical centers generate hundreds of patient admissions per month, while regional satellite facilities have limited beds.

To model this reality without compromising patient anonymity, Phase 15.2 utilizes a **patient-atomic non-IID Dirichlet partition** ($\alpha = 1.0$) over the canonical 24-hour landmark training cohort ($N = 1,132$ encounters, 921 unique patients, 89 deaths) across 5 simulated hospital nodes.

---

## 2. Quantitative Client Profile and Clinical Heterogeneity

| Client ID | Encounters $N_k$ | Unique Patients $U_k$ | Encounter Share | Deaths | Baseline Mortality Rate | Simulated Clinical Specialty | Sample Weight $w_k$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Client 1** | 245 | 199 | 21.64% | 24 | **9.80%** | Mixed Medical-Surgical ICU | 0.2164 |
| **Client 2** | 283 | 236 | 25.00% | 10 | **3.53%** | Coronary Care / Telemetry Unit | 0.2500 |
| **Client 3** | 155 | 126 | 13.69% | 39 | **25.16%** | High-Acuity Surgical Trauma ICU | 0.1369 |
| **Client 4** | 65 | 44 | 5.74% | 5 | **7.69%** | Small Community Hospital ICU | 0.0574 |
| **Client 5** | 384 | 316 | 33.92% | 11 | **2.86%** | Step-Down / Intermediate Monitoring | 0.3392 |
| **Total / Pooled** | **1,132** | **921** | **100.0%** | **89** | **7.86%** | Multi-Center ICU Network | **1.0000** |

### Key Clinical Heterogeneity Observations:
1. **8.8-Fold Mortality Disparity:** Client 3 exhibits a baseline mortality of $25.16\%$, whereas Client 5 exhibits only $2.86\%$.
2. **5.9-Fold Encounter Imbalance:** Client 5 ($N=384$) possesses nearly six times the clinical volume of Client 4 ($N=65$).
3. **Severe Global Weighting Bias:** In standard sample-weighted FedAvg ($\mathbf{w} \leftarrow \sum_k \frac{n_k}{N} \mathbf{w}_k$), Client 5 and Client 2 together account for **58.92%** of the update weight, while Client 3 (which holds **43.8% of all mortality events**) accounts for only **13.69%** of the model update weight!

---

## 3. The Failure Mode of Homogeneous Global Federated Models

When a single shared model $\mathbf{w}_{\text{global}}$ is trained across this network:
1. **Calibration Collapse on High-Acuity Sites:** The global model's classification intercept is pulled toward the majority low-acuity sites ($2.86\% - 3.53\%$). When deployed at Client 3 ($25.16\%$ mortality), the global model systematically underestimates patient mortality risk, resulting in large positive calibration intercepts ($\beta_0 \gg 0$) and elevated Brier scores.
2. **False Alarms on Low-Acuity Sites:** Conversely, when the global model encounters borderline patients in Client 5, it overestimates mortality, triggering alarm fatigue.
3. **Ethical Disparity ("Leaving Hospitals Behind"):** In healthcare AI, an algorithm that improves average performance across a network while degrading performance at high-acuity or under-resourced hospitals fails ethical deployment criteria.

---

## 4. Personalization as a Mechanism for Disparity Reduction

Client personalization via `FedQNN-Adapter` addresses this clinical challenge by decoupling representation learning from decision threshold calibration:
1. **Shared Representation:** The 957-parameter backbone learns physiological feature embeddings (vital sign trajectories, organ system interactions, quantum feature maps) that are universal across human physiology.
2. **Local Decision Adaptation:** The 305-parameter adapter adjusts the classification head and latent residual offsets to match the local hospital's base rate and case mix.

### Quantitative Metrics for Heterogeneity Reduction:
- **Inter-Client Performance Dispersion ($\sigma_{\text{AUROC}}$):**
  $$\sigma_{\text{AUROC}} = \sqrt{\frac{1}{K-1} \sum_{k=1}^K (\text{AUROC}_k - \overline{\text{AUROC}})^2}$$
  A successful personalized architecture must reduce $\sigma_{\text{AUROC}}$ relative to the global federated baseline.
- **Worst-Site Robustness Floor ($\min_k \text{AUROC}_k$):**
  Ensures that the most challenging or data-sparse hospital site (e.g., Client 4 with $N=65$) does not suffer catastrophic degradation.
- **Inter-Client Calibration Dispersion ($\sigma_{\text{Brier}}$):**
  Measures whether probabilistic predictions are consistently calibrated across both low-acuity and high-acuity facilities.
