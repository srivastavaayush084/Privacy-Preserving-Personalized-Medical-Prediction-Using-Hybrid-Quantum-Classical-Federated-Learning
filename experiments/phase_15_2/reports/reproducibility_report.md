# Experiment Reproducibility and Audit Trail Report

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Phase:** 15.2 (Reproducibility Protocol & Environment Provenance)  
**Date:** November 20, 2026  
**Status:** Authoritative Reproducibility Deliverable  

---

## 1. Executive Summary and Reproducibility Mandate

In high-stakes clinical machine learning, reproducibility is paramount. Phase 15.2 enforces strict deterministic initialization, frozen dataset provenance, explicit random seed control across all simulated hospital nodes, and automated test-suite verification.

This report provides the complete environment specification, data file provenance, seed schedules, and step-by-step instructions required to independently reproduce every numerical result, metric table, and publication figure generated in Phase 15.2.

---

## 2. Environment and Software Provenance

All Phase 15.2 experiments were executed and verified in the following standardized computational environment:

| Software / Component | Exact Version | Primary Role in Phase 15.2 |
|:---|:---|:---|
| **Python** | 3.11.9 (64-bit) | Core execution runtime |
| **Operating System** | Microsoft Windows 11 Enterprise | Host platform |
| **PyTorch (`torch`)** | 2.5.1+cpu | Deep learning framework, autograd, tensor operations |
| **PennyLane (`pennylane`)** | 0.38.0 | Quantum circuit simulation (`default.qubit` backend) |
| **Opacus (`opacus`)** | 1.4.0 | Differential privacy accounting (`RDPAccountant`), Poisson sampler |
| **Scikit-Learn (`sklearn`)** | 1.8.0 | ROC curves, precision-recall, Brier score, Platt scaling |
| **SciPy (`scipy`)** | 1.14.1 | Biostatistical tests (Student's t, Wilcoxon signed-rank, TOST) |
| **Pandas (`pandas`)** | 2.2.3 | Cohort metadata handling, metric tabulation |
| **NumPy (`numpy`)** | 1.26.4 | Numerical arrays, matrix operations, Dirichlet allocation |
| **Matplotlib (`matplotlib`)** | 3.9.2 | Publication-quality figure generation (300 DPI) |
| **Pytest (`pytest`)** | 9.1.1 | Automated verification test suite |

---

## 3. Data File Integrity and Cohort Provenance

Phase 15.2 operates exclusively on the canonical 24-hour landmark ICU mortality cohort stored in `data/processed_landmark/`. In accordance with Phase 14 and Phase 15 preservation rules, this cohort is permanently frozen:

| File Name | Dimensions / Shape | Record / Patient Counts | Target / Clinical Event | Description |
|:---|:---:|:---:|:---:|:---|
| `X_train.npy` | $(1132, 41)$ | 1,132 encounters | — | Standardized 41 clinical landmark features (vital signs, labs, organ scores) |
| `y_train.npy` | $(1132,)$ | 1,132 encounters | 89 deaths (7.86%) | Binary in-hospital mortality label |
| `train_meta.csv` | 1,132 rows | 921 unique patients | 89 deaths | Patient identifiers (`uniquepid`), stay IDs (`patientunitstayid`), client assignments |
| `X_val.npy` | $(234, 41)$ | 234 encounters | — | Validation holdout features for Platt scaling and hyperparameter tuning |
| `y_val.npy` | $(234,)$ | 234 encounters | 18 deaths (7.69%) | Validation binary mortality label |
| `val_meta.csv` | 234 rows | 198 unique patients | 18 deaths | Validation metadata (0.00% patient overlap with train and test) |
| `X_test.npy` | $(241, 41)$ | 241 encounters | — | Test holdout features for final model evaluation |
| `y_test.npy` | $(241,)$ | 241 encounters | 28 deaths (11.62%) | Test binary mortality label |
| `test_meta.csv` | 241 rows | 198 unique patients | 28 deaths | Test metadata (0.00% patient overlap with train and val) |

---

## 4. Random Seed Schedule and Determinism Protocol

To ensure robust statistical inference without cherry-picking, all comparative experiments are executed across **5 matched random seeds**:
$$\mathcal{S} = \{42, 100, 2024, 777, 999\}$$

### Seed Allocation Structure:
1. **Global Model Initialization:** Seed $s \in \mathcal{S}$ is passed directly to `torch.manual_seed(s)` and `np.random.seed(s)` prior to instantiating the global backbone $\mathcal{B}_{\mathbf{w}}$.
2. **Client-Specific Sub-Seeding:** To prevent artificial parameter synchrony while maintaining full reproducibility, each client node $k \in \{1, \dots, 5\}$ initializes its local pseudo-random generator with:
   $$\text{seed}_{k} = s + k \times 100$$
3. **Partition Allocation:** Patient-to-client Dirichlet partitioning is fixed across all runs using seed 42, guaranteeing that client clinical distributions remain strictly identical across all model comparisons.
4. **Bootstrap Resampling:** Clustered bootstrap evaluation uses seed $s$ with $B = 1,000$ patient-level resamples.

---

## 5. Automated Verification Test Suite

Phase 15.2 provides a comprehensive automated test suite in `experiments/phase_15_2/tests/` verifying all architectural and mathematical invariants:

| Test File | Test Functions | Verification Invariant | Status |
|:---|:---|:---|:---:|
| `test_adapter_isolation.py` | `test_parameter_counts` | Exact parameter count: Backbone = 957, Adapter = 305, Total = 1,262 | **PASSED** |
| `test_adapter_isolation.py` | `test_adapter_isolation_during_aggregation` | Adapter weights are completely unperturbed by SecAgg delta aggregation | **PASSED** |
| `test_backbone_freezing.py` | `test_freezing_unfreezing_methods` | Explicit `freeze_backbone()` sets `requires_grad=False` on all 957 params | **PASSED** |
| `test_backbone_freezing.py` | `test_trainer_backbone_weights_remain_identical` | Backbone weights remain 100% bitwise identical during adapter training | **PASSED** |
| `test_dp_personalization.py` | `test_dp_training_adapter_clipping_and_noise` | Per-sample clipping ($C=1.0$) and Gaussian noise operate without leakage | **PASSED** |
| `test_dp_personalization.py` | `test_dp_training_full_fine_tuning` | Full fine-tuning trains all 1,262 parameters with valid gradient norms | **PASSED** |
| `test_privacy_composition.py` | `test_multiphase_rdp_monotonicity` | Multi-phase privacy loss strictly increases monotonically with steps | **PASSED** |
| `test_privacy_composition.py` | `test_multiphase_calibration_accuracy` | Multi-phase noise calibration achieves target $\varepsilon$ within $\pm 0.10$ tolerance | **PASSED** |
| `test_privacy_composition.py` | `test_multiphase_accountant_class` | All clients achieve $\varepsilon_k \le \varepsilon_{\text{target}}$ across both phases | **PASSED** |
| `test_data_integrity.py` | `test_cohort_and_partition_integrity` | 0.00% patient leakage between train/val/test and across all 5 clients | **PASSED** |
| `test_reproducibility.py` | `test_model_initialization_determinism` | Identical seeds generate bitwise-identical model parameter tensors | **PASSED** |
| `test_reproducibility.py` | `test_forward_pass_determinism` | Deterministic evaluation produces identical risk probabilities | **PASSED** |

**Test Execution Command:**
```bash
python -m pytest experiments/phase_15_2/tests/ -v
```
*Result:* **12/12 PASSED (100% test pass rate)** in `experiments/phase_15_2/logs/test_execution.log`.

---

## 6. Execution Instructions to Reproduce All Deliverables

### Step 1: Run the Automated Verification Test Suite
```bash
python -m pytest experiments/phase_15_2/tests/ -v | Tee-Object -FilePath experiments/phase_15_2/logs/test_execution.log
```

### Step 2: Execute Master Comparative Experiments
```bash
python -u experiments/phase_15_2/src/run_experiments.py
```
This script executes the complete experimental matrix across all 5 seeds and saves the results to:
- `experiments/phase_15_2/results/model_metrics.csv`
- `experiments/phase_15_2/results/client_metrics.csv`
- `experiments/phase_15_2/results/seed_level_results.csv`
- `experiments/phase_15_2/results/statistical_comparison.csv`
- `experiments/phase_15_2/results/ablation_results.csv`
- `experiments/phase_15_2/results/privacy_accounting.json`

### Step 3: Generate All Publication-Quality Figures (300 DPI)
```bash
python experiments/phase_15_2/src/generate_figures.py
```
This generates all 7 publication figures in `experiments/phase_15_2/figures/`.
