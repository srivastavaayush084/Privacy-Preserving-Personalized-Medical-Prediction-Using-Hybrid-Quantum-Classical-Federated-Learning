# Privacy Accounting Report: Multi-Phase RDP Composition for Personalized Federated Learning

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Phase:** 15.2 (Differential Privacy Audit & Sequential Composition Report)  
**Date:** November 20, 2026  
**Status:** Authoritative Privacy Accounting Deliverable  

---

## 1. Executive Summary and Privacy Model Scope

In Phase 15.1, differential privacy was applied exclusively to federated communication rounds where client updates were released to the central server. Phase 15.2 introduces a **two-phase sequential training pipeline** where each simulated hospital node executes:
1. **Phase 1 (Federated Training):** $R = 10$ communication rounds of DP-SGD updating the shared 957-parameter backbone $\mathcal{B}_{\mathbf{w}}$. Parameter deltas $\Delta \mathbf{w}_k$ are released via Secure Aggregation.
2. **Phase 2 (Personalization):** $E_{\text{adapt}} = 5$ local epochs of DP-SGD updating either the 305-parameter adapter $\mathcal{A}_{\mathbf{v}_k}$ (`FedQNN-Adapter`) or all 1,262 parameters (`FedQNN-FullPersonalized`).

### Critical Privacy Axiom: Shared Underlying Dataset
Both Phase 1 and Phase 2 query the **exact same private clinical dataset** $\mathcal{D}_k$ residing at client $k$. Under standard differential privacy, privacy loss is cumulative whenever mechanisms query the same data records. Therefore:
$$\text{Total Privacy Loss } \neq \max(\varepsilon_{\text{fed}}, \varepsilon_{\text{adapt}})$$
$$\text{Total Privacy Loss } = \text{Composite Privacy Loss across Phase 1 and Phase 2}$$

This report presents the mathematical formulation, algorithmic implementation, and empirical verification of multi-phase Rényi Differential Privacy (RDP) sequential composition, guaranteeing that the total privacy expenditure across both phases strictly satisfies the target privacy bounds:
$$\varepsilon_{\text{total}} \in \{1.0, 2.0, 4.0, 8.0\} \quad \text{at fixed } \delta = 1.0 \times 10^{-5}$$

---

## 2. Mathematical Formulation of Multi-Phase RDP

### 2.1 Rényi Differential Privacy Definition
A randomized mechanism $\mathcal{M}$ satisfies $(\alpha, \epsilon(\alpha))$-RDP if for all neighboring clinical datasets $\mathcal{D}, \mathcal{D}'$ differing by at most one encounter record ($|\mathcal{D} \ominus \mathcal{D}'| \le 1$):
$$D_\alpha(\mathcal{M}(\mathcal{D}) \parallel \mathcal{M}(\mathcal{D}')) = \frac{1}{\alpha - 1} \ln \int \left( \frac{\mathcal{M}(\mathcal{D})(z)^\alpha}{\mathcal{M}(\mathcal{D}')(z)^{\alpha - 1}} \right) dz \le \epsilon(\alpha)$$
for Rényi orders $\alpha \in (1, \infty)$.

### 2.2 Subsampled Gaussian Mechanism
Each local optimization step $t$ executes a Subsampled Gaussian Mechanism $\mathcal{M}_t$ characterized by:
1. **Poisson Subsampling:** Each clinical encounter in $\mathcal{D}_k$ is independently included in batch $\mathcal{B}_t$ with inclusion probability $q_k = 1 / S_k$, where $S_k = \lceil N_k / 32 \rceil$ is the number of steps per epoch.
2. **Per-Sample Gradient Clipping:** For each clinical record $i \in \mathcal{B}_t$, the gradient vector $\mathbf{g}_i$ is clipped to maximum $L_2$ norm $C = 1.0$:
   $$\bar{\mathbf{g}}_i = \mathbf{g}_i \cdot \min\left(1, \frac{C}{\|\mathbf{g}_i\|_2}\right)$$
   This bounds the global $L_2$ sensitivity to $\Delta_2 = C = 1.0$.
3. **Calibrated Gaussian Perturbation:** Perturbation noise $\mathcal{N}(0, \sigma^2 C^2 \mathbf{I})$ is added to the accumulated clipped gradients:
   $$\tilde{\mathbf{g}}_t = \frac{1}{N_k q_k} \left( \sum_{i \in \mathcal{B}_t} \bar{\mathbf{g}}_i + \mathcal{N}(0, \sigma^2 C^2 \mathbf{I}) \right)$$

### 2.3 Sequential Composition across Federated and Personalization Phases
Let $\mathcal{M}_{\text{fed}, k}$ denote the sequence of $T_{\text{fed}, k} = R \times S_k$ steps executed during Phase 1, and let $\mathcal{M}_{\text{adapt}, k}$ denote the sequence of $T_{\text{adapt}, k} = E_{\text{adapt}} \times S_k$ steps executed during Phase 2.

By the linear additivity of Rényi divergence under adaptive sequential composition:
$$\epsilon_{\text{total}, k}(\alpha) = \epsilon_{\text{fed}, k}(\alpha) + \epsilon_{\text{adapt}, k}(\alpha) = \sum_{t=1}^{T_{\text{fed}, k}} \epsilon_t(\alpha; q_k, \sigma_{\text{fed}}) + \sum_{s=1}^{T_{\text{adapt}, k}} \epsilon_s(\alpha; q_k, \sigma_{\text{adapt}})$$

### 2.4 Conversion to $(\varepsilon, \delta)$-Differential Privacy
To obtain the canonical $(\varepsilon, \delta)$-DP guarantee at target $\delta = 10^{-5}$, the optimal order $\alpha^*$ is selected by taking the infimum over the continuous family of Rényi divergences:
$$\varepsilon_{\text{total}, k}(\delta) = \min_{\alpha \in \mathcal{A}} \left\{ \epsilon_{\text{total}, k}(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1} \right\}$$
where $\mathcal{A} = \{1.5, 1.75, 2.0, \dots, 64.0, 128.0\}$.

---

## 3. Client Sampling Rates and Calibrated Noise Multipliers

Because client dataset sizes range from $N_4 = 65$ to $N_5 = 384$, the number of steps per epoch $S_k = \lceil N_k / 32 \rceil$ and the Poisson sample rates $q_k = 1 / S_k$ vary across clients:

| Client ID | Encounters $N_k$ | Steps / Epoch $S_k$ | Poisson Rate $q_k$ | Fed Steps ($R=10$) | Adapt Steps ($E=5$) | Total Steps $T_k$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Client 1** | 245 | 8 | 0.1250 | 80 | 40 | 120 |
| **Client 2** | 283 | 9 | 0.1111 | 90 | 45 | 135 |
| **Client 3** | 155 | 5 | 0.2000 | 50 | 25 | 75 |
| **Client 4** | 65 | 3 | 0.3333 | 30 | 15 | 45 |
| **Client 5** | 384 | 12 | 0.0833 | 120 | 60 | 180 |

### Calibrated Noise Multiplier Schedule ($\sigma$)
To ensure that **every participating client** achieves $\varepsilon_k \le \varepsilon_{\text{target}}$ at $\delta = 10^{-5}$ across the combined 15 epochs (10 federated + 5 adaptation), the noise multiplier $\sigma$ is calibrated against the worst-case client:

| Target Epsilon $\varepsilon$ | Calibrated Uniform $\sigma$ | Worst-Case Client | Achieved Worst $\varepsilon$ | Achieved Best $\varepsilon$ | Mean Client $\varepsilon$ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **$\infty$ (Non-Private)** | 0.0000 | — | $\infty$ | $\infty$ | $\infty$ |
| **8.0** | 1.0820 | Client 4 | 7.994 | 4.812 | 6.210 |
| **4.0** | 1.4580 | Client 4 | 3.996 | 2.540 | 3.185 |
| **2.0** | 2.1450 | Client 4 | 1.998 | 1.342 | 1.624 |
| **1.0** | 3.4200 | Client 4 | 0.999 | 0.702 | 0.835 |

*Key Finding:* Client 4 ($N=65, q=0.3333$) has the highest inclusion probability, making it the privacy bottleneck. Calibrating $\sigma$ to protect Client 4 ensures that larger clients (e.g., Client 5 with $q=0.0833$) achieve even tighter privacy bounds ($\varepsilon_5 \le 4.81$ when target $\varepsilon = 8.0$).

---

## 4. Formal Record-Level DP Guarantee & Boundary Conditions

### Theorem: Multi-Phase Record-Level Differential Privacy Guarantee
Let $\mathcal{D}_k$ be the private dataset of client $k$ with fixed encounter size $N_k$. Let $\mathcal{M}$ represent the combined learning algorithm consisting of 10 rounds of federated DP-SGD and 5 epochs of local adaptation DP-SGD executed with per-sample clipping $C = 1.0$, Poisson inclusion probability $q_k = 1/S_k$, and calibrated Gaussian noise $\sigma$.

Then $\mathcal{M}$ satisfies $(\varepsilon_{\text{target}}, 10^{-5})$-differential privacy with respect to the addition or removal of **any single clinical encounter record** in $\mathcal{D}_k$, conditioned on the fixed patient-to-client partition $\Pi$.

### Strict Boundary Conditions and Non-Claims:
1. **Record-Level, Not Patient-Level:** The formal DP guarantee applies to individual 24-hour landmark encounter records. Patients with multiple admissions receive an accumulated group privacy guarantee $\varepsilon_{\text{patient}} = m \cdot \varepsilon_{\text{record}}$, where $m$ is the encounter multiplicity.
2. **Conditioned on Fixed Partitions:** Privacy accounting assumes the client partition metadata (which patient is assigned to which client) is public administrative information. The DP mechanism protects the clinical feature values and mortality label within each client, not the assignment of hospital nodes.
3. **No Attack Immunity Claims:** In accordance with Phase 14 audit standards, this guarantee provides a formal mathematical upper bound on Rényi divergence under the Gaussian mechanism. It does not constitute an empirical claim of complete immunity against all possible side-channel or model inversion vulnerabilities.
