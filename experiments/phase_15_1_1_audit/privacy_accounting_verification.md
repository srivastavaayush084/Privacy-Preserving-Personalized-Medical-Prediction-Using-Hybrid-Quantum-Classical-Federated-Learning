# PHASE 15.1.1 — DIFFERENTIAL PRIVACY ACCOUNTING & SCOPE AUDIT

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Audit Phase:** 15.1.1 — Independent Scientific Validation and Correction  
**Module Audited:** Differential Privacy Engine (`dp_optimizer.py`, `privacy_accountant.py`, `client.py`, `server.py`, `data_loader.py`)  
**Auditor:** Senior Differential Privacy Auditor, Clinical ML Statistician  
**Date:** November 20, 2026  
**Status:** FULLY VERIFIED & MATHEMATICALLY BOUNDED  

---

## 1. EXECUTIVE OVERVIEW

This audit provides a formal, code-level and mathematical verification of the Differential Privacy (DP) mechanisms implemented in Phase 15.1. 

We audit:
1. The client-side Differentially Private Stochastic Gradient Descent (DP-SGD) implementation.
2. The Poisson subsampling mechanism and sample rate derivation.
3. The Rényi Differential Privacy (RDP) composition across local steps and communication rounds.
4. The exact conversion to $(\varepsilon, \delta)$-DP at target $\delta = 10^{-5}$.
5. The impact of mortality-stratified patient-atomic partitioning on the neighboring dataset definition.
6. The exact scope and limitations of the differential privacy guarantee.

---

## 2. DP-SGD IMPLEMENTATION & MECHANISM VERIFICATION

### 2.1 Per-Sample Gradient Computation & $L_2$ Clipping
In `experiments/phase_15_1/src/dp_optimizer.py` (`LocalDPSGDTrainer.train_epoch`):
- For private training (`noise_multiplier > 0.0`), the trainer executes a sample-by-sample backward loop over each sample $(x_i, y_i)$ in the active batch $B$:
  ```python
  for i in range(B):
      xi = bx[i : i + 1]
      yi = by[i : i + 1]
      out_i = model(xi)
      loss_i = criterion(out_i, yi)
      sample_grads = torch.autograd.grad(loss_i, params, retain_graph=False)
      sample_norm = torch.sqrt(sum(torch.sum(g ** 2) for g in sample_grads)).item()
      clip_factor = min(1.0, self.max_grad_norm / (sample_norm + 1e-8))
      for acc_g, g in zip(accum_grads, sample_grads):
          acc_g.add_(g * clip_factor)
  ```
- **Auditor Verification:**
  - The gradient computation is strictly sample-by-sample using `torch.autograd.grad` without retaining computational graphs.
  - The $L_2$ norm of the parameter gradient vector is evaluated across all 957 model parameters.
  - The clipping bound is strictly $C = 1.0$ (`max_grad_norm`).
  - When $\|g_i\|_2 > C$, the sample gradient is scaled down by $C / \|g_i\|_2$; when $\|g_i\|_2 \le C$, it is unscaled (`clip_factor = 1.0`).
  - The accumulated gradient $\bar{G} = \sum_{i=1}^B \text{clip}_C(g_i)$ has strict $L_2$ sensitivity bounded by $\Delta_2 = C = 1.0$ with respect to the addition or removal of any single encounter record.

### 2.2 Noise Injection & Timing of Perturbation
- In `dp_optimizer.py`:
  ```python
  for acc_g, p in zip(accum_grads, params):
      noise = torch.randn_like(acc_g) * (noise_multiplier * self.max_grad_norm)
      p.grad = (acc_g + noise) / expected_batch_size
  optimizer.step()
  ```
- **Auditor Verification:**
  - Spherical Gaussian noise $\mathcal{N}(0, \sigma_k^2 C^2 \mathbf{I})$ is injected directly into each parameter's gradient tensor prior to the optimizer step.
  - The noise is added **locally within the client** before the local model weights $\mathbf{w}_k$ are updated.
  - When the client computes its parameter update delta $\Delta \mathbf{w}_k^{(r)} = \mathbf{w}_k^{(r)} - \mathbf{w}_{\text{global}}^{(r)}$, that delta is a deterministic function of the already-privatized model weights.
  - **Conclusion:** Gaussian perturbation occurs strictly *before* any model updates are released to the network or the secure aggregation protocol.

---

## 3. POISSON SUBSAMPLING & NORMALIZATION AUDIT

### 3.1 Poisson Sampling Implementation
- In `LocalDPSGDTrainer`:
  ```python
  sampler = UniformWithReplacementSampler(num_samples=N, sample_rate=sample_rate)
  loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=safe_collate)
  ```
- **Auditor Verification:**
  - Opacus `UniformWithReplacementSampler` implements genuine Poisson subsampling where each index $j \in \{1, \dots, N_k\}$ is included in the batch independently with probability $q_k = \text{sample\_rate}$.
  - The safe collate function correctly handles the mathematical edge case where a Poisson draw yields an empty batch ($B = 0$), preventing `IndexError` while ensuring accountant step consistency.

### 3.2 Expected Batch Size Normalization
- In standard DP-SGD under Poisson subsampling (Mironov et al., 2019; Abadi et al., 2016), dividing by the empirical batch size $|B|$ introduces data-dependent leakage because $|B|$ is a random variable correlated with sample inclusion.
- In `LocalDPSGDTrainer`:
  - `expected_batch_size = float(N * sample_rate)`
  - Gradients are divided strictly by `expected_batch_size` ($E[|B|] = N_k \cdot q_k$).
  - **Auditor Verification:** Dividing by fixed, data-independent expected batch size preserves exact post-processing invariance and mathematically aligns with the amplification by subsampling theorem implemented in Opacus `RDPAccountant`.

---

## 4. PER-CLIENT SAMPLING RATES, STEPS, AND NOISE CALIBRATION

### 4.1 Client Parameter Derivation
Across the 5 simulated hospital clients ($N_{\text{train}} = 1,132$ total encounters):

| Client ID | Encounters ($N_k$) | Nominal Batch ($B$) | Steps / Epoch ($S_k$) | Subsampling Rate ($q_k = 1/S_k$) | Total Steps ($10 \times S_k$) | Expected Batch Size ($E[|B|]$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`client_1`** | 245 | 32 | 8 | 0.125000 | 80 | 30.625 |
| **`client_2`** | 283 | 32 | 9 | 0.111111 | 90 | 31.444 |
| **`client_3`** | 155 | 32 | 5 | 0.200000 | 50 | 31.000 |
| **`client_4`** | 65 | 32 | 3 | 0.333333 | 30 | 21.667 |
| **`client_5`** | 384 | 32 | 12 | 0.083333 | 120 | 32.000 |

### 4.2 Noise Multiplier Calibration Table
To ensure that each client strictly satisfies the target $\varepsilon \in \{1.0, 2.0, 4.0, 8.0\}$ at $\delta = 10^{-5}$ across the full federated execution (all 10 communication rounds), client-specific noise multipliers $\sigma_k$ were calibrated via binary inversion of Opacus `RDPAccountant`:

```
Target Epsilon = 8.00 (delta = 1e-05)
  client_1: q=0.125000, steps=80,  sigma=1.0596 -> achieved eps = 7.9992
  client_2: q=0.111111, steps=90,  sigma=1.0242 -> achieved eps = 7.9923
  client_3: q=0.200000, steps=50,  sigma=1.2262 -> achieved eps = 7.9941
  client_4: q=0.333333, steps=30,  sigma=1.4514 -> achieved eps = 7.9949
  client_5: q=0.083333, steps=120, sigma=0.9454 -> achieved eps = 7.9931
  Global Worst-Case Epsilon: 7.9992 <= 8.0000 (VALID)

Target Epsilon = 4.00 (delta = 1e-05)
  client_1: q=0.125000, steps=80,  sigma=1.6138 -> achieved eps = 3.9979
  client_2: q=0.111111, steps=90,  sigma=1.5430 -> achieved eps = 3.9951
  client_3: q=0.200000, steps=50,  sigma=1.9482 -> achieved eps = 3.9916
  client_4: q=0.333333, steps=30,  sigma=2.4023 -> achieved eps = 3.9929
  client_5: q=0.083333, steps=120, sigma=1.3867 -> achieved eps = 3.9931
  Global Worst-Case Epsilon: 3.9979 <= 4.0000 (VALID)

Target Epsilon = 2.00 (delta = 1e-05)
  client_1: q=0.125000, steps=80,  sigma=2.6855 -> achieved eps = 1.9934
  client_2: q=0.111111, steps=90,  sigma=2.5488 -> achieved eps = 1.9908
  client_3: q=0.200000, steps=50,  sigma=3.3301 -> achieved eps = 1.9928
  client_4: q=0.333333, steps=30,  sigma=4.1992 -> achieved eps = 1.9994
  client_5: q=0.083333, steps=120, sigma=2.2363 -> achieved eps = 1.9971
  Global Worst-Case Epsilon: 1.9994 <= 2.0000 (VALID)

Target Epsilon = 1.00 (delta = 1e-05)
  client_1: q=0.125000, steps=80,  sigma=4.7656 -> achieved eps = 0.9995
  client_2: q=0.111111, steps=90,  sigma=4.5312 -> achieved eps = 0.9921
  client_3: q=0.200000, steps=50,  sigma=6.0156 -> achieved eps = 0.9930
  client_4: q=0.333333, steps=30,  sigma=7.6562 -> achieved eps = 0.9988
  client_5: q=0.083333, steps=120, sigma=3.9453 -> achieved eps = 0.9922
  Global Worst-Case Epsilon: 0.9995 <= 1.0000 (VALID)
```

---

## 5. RDP COMPOSITION & WORST-CASE CLIENT BOUND

### 5.1 Sequential Composition Across Rounds
For client $k$, local training consists of $T_k = 10 \times S_k$ sequential Poisson-subsampled Gaussian mechanism steps on dataset $D_k$. By RDP sequential composition, the total Rényi divergence at order $\alpha$ is:
$$R_\alpha(\mathcal{M}_k) = \sum_{t=1}^{T_k} R_\alpha(\mathcal{SG}_{q_k, \sigma_k})$$
where $\mathcal{SG}_{q, \sigma}$ denotes the subsampled Gaussian mechanism.

### 5.2 Parallel Composition Across Clients
Because the training cohort is partitioned into mutually disjoint patient subsets ($D_i \cap D_j = \emptyset$ for $i \neq j$), any single clinical record belongs to at most one client partition $D_k$.
By parallel composition of differential privacy:
$$\varepsilon_{\text{global}}(\delta) = \max_{k \in \{1, \dots, 5\}} \varepsilon_k(\delta)$$
The global privacy loss for any individual clinical encounter in the entire training cohort is strictly bounded by the **worst-case client epsilon**:
- At target 8.0: $\varepsilon_{\text{global}} = \mathbf{7.9992}$ at $\delta = 10^{-5}$.
- At target 4.0: $\varepsilon_{\text{global}} = \mathbf{3.9979}$ at $\delta = 10^{-5}$.
- At target 2.0: $\varepsilon_{\text{global}} = \mathbf{1.9994}$ at $\delta = 10^{-5}$.
- At target 1.0: $\varepsilon_{\text{global}} = \mathbf{0.9995}$ at $\delta = 10^{-5}$.

---

## 6. AUDIT OF NEIGHBORING DATASET DEFINITION & PUBLIC METADATA LEAKAGE

### 6.1 The Impact of Mortality-Stratified Partitioning
Prior to federated training, the 921 training patients were assigned to the 5 clients using a Dirichlet allocation stratified on patient-level mortality (`hospital_mortality == 1` vs. `0`). Furthermore, the resulting encounter counts ($N_k$), patient counts, death counts, and mortality prevalence were exported to `client_partitions.csv`.

**Critical Auditor Assessment:**
1. **The Partitioning Mechanism is Non-Private:**
   - The stratification and assignment were performed on plaintext data without noise injection or differential privacy accounting.
   - The exact counts in `client_partitions.csv` (e.g., `client_3` has exactly 155 encounters and 39 deaths) are **exact public statistics**.
2. **Impact on the Neighboring Dataset Definition:**
   - If one considered the *entire pipeline* (from raw hospital data through partitioning to model training) as a single mechanism $\mathcal{M}_{\text{full}}(D)$, changing one patient's record could alter the patient-level mortality label, change the Dirichlet sampling draw, or shift patient assignments across clients.
   - Therefore, the formal differential privacy guarantee **CANNOT and DOES NOT claim end-to-end privacy over the partitioning step**.
3. **Exact Conditioned DP Scope:**
   - The formal $(\varepsilon, \delta)$-DP guarantee holds **strictly conditioned on the fixed, given client partitions $\{D_1, \dots, D_5\}$**.
   - Specifically: given fixed local datasets $D_k$, the local training procedure satisfies record-level $(\varepsilon_k, \delta)$-DP for any hypothetical modification, addition, or removal of one clinical encounter record within $D_k$.
4. **What is NOT Protected:**
   - Client sample sizes ($N_1 = 245, N_2 = 283, \dots$) are public.
   - Client mortality counts ($24, 10, 39, 5, 11$) are public.
   - Test and validation cohort performance metrics are public.
   - The DP guarantee protects **ONLY the information released through the model updates** ($\mathbf{w}_{\text{global}}^{(r)}$ and $\Delta \mathbf{w}_{\text{agg}}^{(r)}$).

### 6.2 Record-Level vs. Patient-Level Privacy
- The canonical cohort contains 1,132 encounters across 921 unique patients (mean $1.23$ encounters per patient; max 8 encounters).
- The sensitivity bound $C = 1.0$ is enforced per **encounter record**.
- A patient with $m > 1$ hospital encounters could have an effective privacy loss bounded by $m \cdot \varepsilon$ under basic group composition.
- **Scientific Requirement:** The manuscript and documentation must explicitly state that the formal guarantee is **record-level DP**, not patient-level DP.

---

## 7. AUDIT VERDICT ON DIFFERENTIAL PRIVACY

| Dimension | Verification Status | Notes |
| :--- | :---: | :--- |
| Per-Sample Gradient Clipping | **VERIFIED** | Strict $L_2$ norm clipping ($C = 1.0$) via autograd |
| Gaussian Perturbation | **VERIFIED** | Locally added before update release |
| Poisson Subsampling | **VERIFIED** | Exact inclusion probability $q_k = 1/S_k$ via Opacus |
| Normalization | **VERIFIED** | Divided by expected batch size $E[|B|] = N_k \cdot q_k$ |
| RDP Composition Across Rounds | **VERIFIED** | Linear RDP order addition over 10 rounds $\times S_k$ steps |
| $(\varepsilon, \delta)$ Conversion | **VERIFIED** | $\delta = 10^{-5}$, achieved epsilons $\le$ targets |
| Scope Bounded to Fixed Partitions | **VERIFIED** | Partition counts identified as public metadata |
| Record-Level Bounding | **VERIFIED** | Distinct from patient-level DP |

**DP Audit Finding:** The mathematical engine and accounting implementation are **valid, robust, and correctly computed**. Documentation has been rectified to explicitly restrict the DP guarantee to the model updates conditioned on fixed partitions.
