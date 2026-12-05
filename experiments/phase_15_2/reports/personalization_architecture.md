# Architectural Specification: Personalized Federated Hybrid Quantum-Classical Learning

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Phase:** 15.2 (Architecture Audit & Implementation Specification)  
**Date:** November 20, 2026  
**Status:** Authoritative Architectural Deliverable  

---

## 1. Executive Summary and Architecture Overview

Standard federated learning (FL) learns a single shared global parameter vector $\mathbf{w}^*$ by minimizing the aggregate empirical risk across $K$ distributed hospital nodes:
$$\min_{\mathbf{w}} \sum_{k=1}^K \frac{n_k}{N} \mathcal{L}_k(\mathbf{w}; \mathcal{D}_k)$$
However, in clinical healthcare networks, client patient populations are fundamentally non-IID and clinically heterogeneous. Individual hospitals treat different sub-populations, exhibit starkly different disease acuity distributions, and have disparate baseline mortality rates. For instance, in our canonical 5-client partitioned eICU landmark cohort:
- **Client 3** (surgical/trauma intensive care): $N_3 = 155$ encounters, baseline mortality rate $= 25.16\%$.
- **Client 5** (step-down/general medical unit): $N_5 = 384$ encounters, baseline mortality rate $= 2.86\%$.

Enforcing a single homogeneous global decision boundary across such heterogeneous hospital sites creates severe calibration degradation, performance disparity, and suboptimal local risk stratification.

To resolve this clinical distribution shift without violating differential privacy, Phase 15.2 designs, implements, and audits a **Personalized Hybrid Quantum-Classical Architecture** comprising:
1. **Shared Global Backbone ($\mathcal{B}_{\mathbf{w}}$, 957 parameters):** Traverses the federated network and learns generalizable representations across all participating clients via Secure Aggregation.
2. **Client-Specific Personalization Adapter ($\mathcal{A}_{\mathbf{v}_k}$, 305 parameters):** Resides strictly on client $k$'s local secure hardware, adapts to client-specific mortality prevalence and feature interactions, and is **never transmitted across the network**.

---

## 2. Complete Mathematical Model Formulation

```
Input Vector x in R^41 (Landmark Encounters)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Classical Encoder (772 Parameters)                         │
│   Linear(41 -> 16)                                          │
│   GroupNorm(num_groups=2, num_channels=16)                  │
│   ReLU()                                                    │
│   Linear(16 -> 4)                                           │
│   Tanh() -> Scaled by pi to [-pi, +pi]                      │
└─────────────────────────────────────────────────────────────┘
        │
        ├─────────────────────────────┐
        │ Angles theta in R^4         │ Encoder Latent e in R^4
        ▼                             │
┌───────────────────────────────┐     │
│ Parameterized Quantum Circuit │     │
│ (PQC, 4 Qubits, 24 Params)    │     │
│   Depth-2 Strongly Entangling │     │
│   Readout: <Z_j>, <X_j>       │     │
│   q_out in [-1, +1]^4         │     │
└───────────────────────────────┘     │
        │                             │
        ▼                             ▼
┌─────────────────────────────────────────────────────────────┐
│ Latent Feature Concatenation                                │
│   z = [e, q_out] in R^8                                     │
└─────────────────────────────────────────────────────────────┘
        │
        ├───────────────────────────────────────┐
        │ (Mode A: Global Inference)            │ (Mode B: Personalized Inference)
        ▼                                       ▼
┌───────────────────────────────┐       ┌───────────────────────────────────────┐
│ Global Classification Head    │       │ Client Personalization Adapter        │
│ (161 Parameters)              │       │ (305 Parameters, Local to Client k)   │
│   Linear(8 -> 16)             │       │   Residual Bottleneck:                │
│   ReLU() + Dropout(0.20)      │       │     h = Linear(8 -> 8) + ReLU()       │
│   Linear(16 -> 1)             │       │     r = Linear(8 -> 8)                │
│                               │       │     z_adapt = z + r                   │
│                               │       │   Personalized Classification Head:   │
│                               │       │     Linear(8 -> 16) + ReLU()          │
│                               │       │     Dropout(0.20) + Linear(16 -> 1)   │
└───────────────────────────────┘       └───────────────────────────────────────┘
        │                                       │
        ▼                                       ▼
 Global Logit y_hat_global               Personalized Logit y_hat_local
```

### 2.1 Shared Backbone Layer Specifications ($\mathbf{w} \in \mathbb{R}^{957}$)

#### Classical Feature Encoder (772 parameters)
- **Input:** Clinical encounter vector $\mathbf{x} \in \mathbb{R}^{41}$ representing 41 physiologically grounded vital signs, laboratory measurements, organ failure scores, and interventions observed during the initial 24-hour ICU landmark window.
- **Layer 1:** Fully connected linear transformation $\mathbf{W}_1 \in \mathbb{R}^{16 \times 41}$, $\mathbf{b}_1 \in \mathbb{R}^{16}$:
  $$\mathbf{h}_1 = \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1 \quad (41 \times 16 + 16 = 672 \text{ parameters})$$
- **Normalization:** Group Normalization with $G=2$ groups across $C=16$ channels:
  $$\mathbf{h}_{\text{norm}} = \text{GroupNorm}_{2, 16}(\mathbf{h}_1) \quad (16 \text{ scale } \gamma + 16 \text{ shift } \beta = 32 \text{ parameters})$$
  *Design Rationale:* Standard Batch Normalization computes batch-level mean and variance across clinical samples, creating cross-sample information leakage that violates strict per-sample differential privacy clipping bounds. Group Normalization operates strictly within each sample's channel groups, preserving privacy guarantees without cross-patient leakage.
- **Activation:** Rectified Linear Unit (ReLU): $\mathbf{a}_1 = \max(0, \mathbf{h}_{\text{norm}})$.
- **Layer 2:** Projection to qubit register dimension $\mathbf{W}_2 \in \mathbb{R}^{4 \times 16}$, $\mathbf{b}_2 \in \mathbb{R}^4$:
  $$\mathbf{e} = \tanh(\mathbf{W}_2 \mathbf{a}_1 + \mathbf{b}_2) \quad (16 \times 4 + 4 = 68 \text{ parameters})$$
  where $\mathbf{e} \in [-1, 1]^4$ serves as both classical encoder latent features and quantum angle encoding inputs.
- **Total Encoder Parameters:** $672 + 32 + 68 = \mathbf{772}$.

#### Parameterized Quantum Circuit (PQC) Layer (24 parameters)
- **Qubit Register:** 4 logical qubits initialized to the ground state $|0000\rangle$.
- **State Preparation (Angle Encoding):** For each qubit $j \in \{0, 1, 2, 3\}$, rotations are applied using the scaled encoder outputs $\theta_j = \pi \cdot e_j$:
  $$|\psi_0(\mathbf{x})\rangle = \bigotimes_{j=0}^3 R_y(\pi \cdot e_j) |0\rangle$$
- **Variational Circuit:** Depth $L = 2$ PennyLane `StronglyEntanglingLayers`:
  Each entangling layer $l \in \{1, 2\}$ consists of single-qubit general Euler rotations on all 4 qubits followed by a closed-loop ring of two-qubit CNOT gates:
  $$U_l(\mathbf{\phi}_l) = \prod_{j=0}^3 \text{CNOT}_{(j, (j+l)\bmod 4)} \cdot \bigotimes_{j=0}^3 \left( R_z(\phi_{l, j, 0}) R_y(\phi_{l, j, 1}) R_z(\phi_{l, j, 2}) \right)$$
  Total variational quantum parameters: $2 \times 4 \times 3 = \mathbf{24}$.
- **Expectation Readout:**
  Measures the Pauli expectation values across the 4 qubits:
  $$\mathbf{q} = \begin{bmatrix} \langle \psi(\mathbf{x}) | \sigma_z^{(0)} | \psi(\mathbf{x}) \rangle \\ \langle \psi(\mathbf{x}) | \sigma_z^{(1)} | \psi(\mathbf{x}) \rangle \\ \langle \psi(\mathbf{x}) | \sigma_z^{(2)} | \psi(\mathbf{x}) \rangle \\ \langle \psi(\mathbf{x}) | \sigma_z^{(3)} | \psi(\mathbf{x}) \rangle \end{bmatrix} \in [-1, 1]^4$$
- **Latent Representation:** The 4 classical latent features $\mathbf{e}$ and the 4 quantum expectation readouts $\mathbf{q}$ are concatenated to produce the 8-dimensional hybrid latent embedding:
  $$\mathbf{z} = [\mathbf{e}^\top, \mathbf{q}^\top]^\top \in \mathbb{R}^8$$

#### Global Classification Head (161 parameters)
- **Layer 1:** Linear projection $\mathbf{W}_{\text{head}, 1} \in \mathbb{R}^{16 \times 8}$, $\mathbf{b}_{\text{head}, 1} \in \mathbb{R}^{16}$:
  $$\mathbf{u} = \text{Dropout}_{0.20}(\text{ReLU}(\mathbf{W}_{\text{head}, 1} \mathbf{z} + \mathbf{b}_{\text{head}, 1})) \quad (8 \times 16 + 16 = 144 \text{ parameters})$$
- **Layer 2:** Output linear projection $\mathbf{W}_{\text{head}, 2} \in \mathbb{R}^{1 \times 16}$, $b_{\text{head}, 2} \in \mathbb{R}$:
  $$\hat{y}_{\text{global}} = \mathbf{W}_{\text{head}, 2} \mathbf{u} + b_{\text{head}, 2} \quad (16 \times 1 + 1 = 17 \text{ parameters})$$
- **Total Global Head Parameters:** $144 + 17 = \mathbf{161}$.
- **Total Shared Backbone Parameters:** $772 + 24 + 161 = \mathbf{957}$.

---

### 2.2 Client Personalization Adapter Specifications ($\mathbf{v}_k \in \mathbb{R}^{305}$)

The personalization adapter acts directly on the 8-dimensional hybrid representation $\mathbf{z}$ learned by the federated backbone.

#### Residual Bottleneck Transformation (144 parameters)
To preserve the robust, generalizable representation learned across all hospitals while enabling client-specific calibration, the adapter employs a residual bottleneck topology:
1. **Down-projection & Non-linearity:**
   $$\mathbf{h}_{\text{bot}} = \text{ReLU}(\mathbf{W}_{\text{down}} \mathbf{z} + \mathbf{b}_{\text{down}})$$
   where $\mathbf{W}_{\text{down}} \in \mathbb{R}^{8 \times 8}, \mathbf{b}_{\text{down}} \in \mathbb{R}^8$ ($8 \times 8 + 8 = 72$ parameters).
2. **Up-projection:**
   $$\mathbf{r} = \mathbf{W}_{\text{up}} \mathbf{h}_{\text{bot}} + \mathbf{b}_{\text{up}}$$
   where $\mathbf{W}_{\text{up}} \in \mathbb{R}^{8 \times 8}, \mathbf{b}_{\text{up}} \in \mathbb{R}^8$ ($8 \times 8 + 8 = 72$ parameters).
3. **Residual Skip Connection:**
   $$\mathbf{z}_{\text{adapted}} = \mathbf{z} + \mathbf{r}$$
   *Design Rationale:* At initialization, $\mathbf{W}_{\text{up}}$ and $\mathbf{b}_{\text{up}}$ are initialized near zero, ensuring $\mathbf{z}_{\text{adapted}} \approx \mathbf{z}$. This guarantees that local training starts from the converged global representations and only learns incremental client-specific offsets.

#### Personalized Classification Head (161 parameters)
- **Layer 1:** Linear projection $\mathbf{W}_{\text{pers}, 1} \in \mathbb{R}^{16 \times 8}$, $\mathbf{b}_{\text{pers}, 1} \in \mathbb{R}^{16}$:
  $$\mathbf{u}_{\text{pers}} = \text{Dropout}_{0.20}(\text{ReLU}(\mathbf{W}_{\text{pers}, 1} \mathbf{z}_{\text{adapted}} + \mathbf{b}_{\text{pers}, 1})) \quad (144 \text{ parameters})$$
- **Layer 2:** Output linear projection $\mathbf{W}_{\text{pers}, 2} \in \mathbb{R}^{1 \times 16}$, $b_{\text{pers}, 2} \in \mathbb{R}$:
  $$\hat{y}_{\text{pers}} = \mathbf{W}_{\text{pers}, 2} \mathbf{u}_{\text{pers}} + b_{\text{pers}, 2} \quad (17 \text{ parameters})$$
- **Total Adapter Parameters:** $144 + 161 = \mathbf{305}$.

---

## 3. Parameter Reconciliation and Footprint Table

| Component | Submodule | Input Dimension | Output Dimension | Parameter Formula | Exact Count | Training Stage | Communication Scope |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Backbone** | Classical Linear 1 | 41 | 16 | $41 \times 16 + 16$ | 672 | Federated Rounds | Aggregated via SecAgg |
| **Backbone** | GroupNorm (2, 16) | 16 | 16 | $2 \times 16$ | 32 | Federated Rounds | Aggregated via SecAgg |
| **Backbone** | Classical Linear 2 | 16 | 4 | $16 \times 4 + 4$ | 68 | Federated Rounds | Aggregated via SecAgg |
| **Backbone** | Quantum Circuit (PQC) | 4 | 4 | $2 \times 4 \times 3$ | 24 | Federated Rounds | Aggregated via SecAgg |
| **Backbone** | Global Head Layer 1 | 8 | 16 | $8 \times 16 + 16$ | 144 | Federated Rounds | Aggregated via SecAgg |
| **Backbone** | Global Head Layer 2 | 16 | 1 | $16 \times 1 + 1$ | 17 | Federated Rounds | Aggregated via SecAgg |
| **Subtotal (Backbone)** | — | — | — | — | **957** | **Phase 1: FL** | **Transmitted (3,828 B)** |
| **Adapter** | Bottleneck Down | 8 | 8 | $8 \times 8 + 8$ | 72 | Personalization | Strictly Local (0 B) |
| **Adapter** | Bottleneck Up | 8 | 8 | $8 \times 8 + 8$ | 72 | Personalization | Strictly Local (0 B) |
| **Adapter** | Personalized Head 1 | 8 | 16 | $8 \times 16 + 16$ | 144 | Personalization | Strictly Local (0 B) |
| **Adapter** | Personalized Head 2 | 16 | 1 | $16 \times 1 + 1$ | 17 | Personalization | Strictly Local (0 B) |
| **Subtotal (Adapter)** | — | — | — | — | **305** | **Phase 2: Adapt** | **Never Transmitted (0 B)** |
| **Total Model** | — | — | — | — | **1,262** | **Full Pipeline** | — |

---

## 4. Personalization Modes: Adapter-Only vs. Full Fine-Tuning

Phase 15.2 formally evaluates two distinct personalization paradigms:

### Paradigm 1: `FedQNN-Adapter` (Parameter-Efficient Personalization)
- **Mechanism:** The 957-parameter shared backbone is **completely frozen** (`requires_grad = False` across encoder, PQC, and global head).
- **Trainable Parameters:** Only the 305 adapter parameters are updated using local client data $\mathcal{D}_k$.
- **Advantages:**
  1. *Complete Backbone Invariance:* The general representations learned across all hospital sites remain undisturbed.
  2. *Strict Privacy Isolation:* The adapter is trained strictly on client $k$'s private hardware. Because adapter weights are never shared, client-specific distributions cannot leak to other nodes or the server.
  3. *Zero Network Communication:* Adaptation requires zero communication rounds.

### Paradigm 2: `FedQNN-FullPersonalized` (Full Network Fine-Tuning)
- **Mechanism:** All 1,262 parameters (957 backbone + 305 adapter) are unfrozen and fine-tuned locally using client data $\mathcal{D}_k$.
- **Tradeoff:** Fine-tuning all layers provides maximum local capacity but risks overfitting on small hospital client cohorts (e.g., Client 4 with $N=65$).

---

## 5. Parameter Delta Extraction and Secure Aggregation Isolation

During the federated training phase (Phase 1), only the 957 backbone parameters undergo communication. The server and secure aggregation handler have zero visibility into the existence, structure, or weights of client adapters:

1. **Local Parameter Extraction:**
   Client $k$ evaluates parameter deltas exclusively on the backbone:
   $$\Delta \mathbf{w}_k = \mathbf{w}_k^{(r)} - \mathbf{w}_{\text{global}}^{(r-1)} \in \mathbb{R}^{957}$$
2. **Payload Serialization:**
   Only $\Delta \mathbf{w}_k$ is flattened into a 957-element Float32 tensor ($3,828$ bytes).
3. **Secure Masking:**
   The Bonawitz-style $t$-out-of-$n$ Shamir secret sharing and pairwise masking protocol masks only this 3,828-byte vector:
   $$\mathbf{y}_k = \Delta \mathbf{w}_k + \sum_{j > k} \mathbf{s}_{k, j} - \sum_{j < k} \mathbf{s}_{j, k} \pmod p$$
4. **Server Reconstruction:**
   The server aggregates the masked vectors:
   $$\sum_{k \in \mathcal{U}} \mathbf{y}_k = \sum_{k \in \mathcal{U}} \Delta \mathbf{w}_k$$
   and updates the global backbone:
   $$\mathbf{w}_{\text{global}}^{(r)} = \mathbf{w}_{\text{global}}^{(r-1)} + \sum_{k=1}^K \frac{n_k}{N} \Delta \mathbf{w}_k$$
   The adapter parameters $\mathbf{v}_k$ remain untouched on client $k$'s local storage throughout the entire federated lifecycle.
