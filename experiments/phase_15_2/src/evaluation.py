"""
Clinical Evaluation and Metrics Module for Phase 15.2.
Computes:
1. Discrimination: AUROC, AUPRC.
2. Calibration: Raw Brier score, Platt-scaled Brier, Brier Skill Score (BSS) against null baseline (0.102684),
   Expected Calibration Error (ECE, 10 bins), Calibration Slope and Intercept.
3. Decision Metrics: Sensitivity, Specificity, Precision, Recall, F1 score.
4. Patient-Clustered Bootstrap Confidence Intervals (1,000 resamples).
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score
)
from sklearn.linear_model import LogisticRegression

NULL_BRIER_BASELINE = 0.102684  # Phase 15.1 canonical test-set null baseline


def compute_brier_skill_score(brier: float, brier_null: float = NULL_BRIER_BASELINE) -> float:
    """Computes Brier Skill Score: BSS = 1 - (Brier / Brier_null)."""
    if brier_null <= 0.0:
        return 0.0
    return float(1.0 - (brier / brier_null))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Calculates Expected Calibration Error with equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_prob, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    ece = 0.0
    total_samples = len(y_true)

    for i in range(n_bins):
        mask = bin_indices == i
        if np.any(mask):
            bin_size = np.sum(mask)
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (bin_size / total_samples) * np.abs(bin_acc - bin_conf)

    return float(ece)


def compute_calibration_slope_intercept(
    y_true: np.ndarray,
    y_prob: np.ndarray
) -> Tuple[float, float]:
    """Fits logistic calibration curve logit(P(Y=1)) = beta_0 + beta_1 * logit(p)."""
    eps = 1e-6
    clipped_probs = np.clip(y_prob, eps, 1.0 - eps)
    logits = np.log(clipped_probs / (1.0 - clipped_probs)).reshape(-1, 1)

    if len(np.unique(y_true)) < 2:
        return 1.0, 0.0

    lr = LogisticRegression(C=1e9, solver="lbfgs")
    lr.fit(logits, y_true)
    slope = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])
    return slope, intercept


def fit_platt_scaling(
    val_probs: np.ndarray,
    val_targets: np.ndarray
) -> Tuple[float, float]:
    """Fits Platt scaling transformation parameters (a, b) on validation predictions."""
    eps = 1e-6
    clipped = np.clip(val_probs, eps, 1.0 - eps)
    val_logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    lr = LogisticRegression(C=1e9, solver="lbfgs")
    lr.fit(val_logits, val_targets)
    a = float(lr.coef_[0][0])
    b = float(lr.intercept_[0])
    return a, b


def apply_platt_scaling(test_probs: np.ndarray, a: float, b: float) -> np.ndarray:
    """Applies fitted Platt parameters to test probabilities."""
    eps = 1e-6
    clipped = np.clip(test_probs, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped))
    scaled_logits = a * logits + b
    return 1.0 / (1.0 + np.exp(-scaled_logits))


def compute_operating_point_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: Optional[float] = None
) -> Dict[str, float]:
    """Computes binary classification metrics at given or Youden-optimal threshold."""
    if threshold is None:
        # Find threshold maximizing Youden's J statistic = sens + spec - 1
        best_j = -1.0
        best_t = 0.5
        for t in np.linspace(0.05, 0.95, 91):
            preds = (y_prob >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            j = sens + spec - 1.0
            if j > best_j:
                best_j = j
                best_t = t
        threshold = best_t

    preds = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, preds, zero_division=0))

    return {
        "threshold": float(threshold),
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    val_probs: Optional[np.ndarray] = None,
    val_true: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Computes full evaluation battery for predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(np.float64)

    has_both_classes = len(np.unique(y_true)) > 1
    auroc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.50
    auprc = float(average_precision_score(y_true, y_prob)) if has_both_classes else float(np.mean(y_true))
    raw_brier = float(brier_score_loss(y_true, y_prob))
    bss = compute_brier_skill_score(raw_brier)
    ece = compute_ece(y_true, y_prob)
    slope, intercept = compute_calibration_slope_intercept(y_true, y_prob)

    # Platt scaling if validation set provided
    if val_probs is not None and val_true is not None:
        a_val, b_val = fit_platt_scaling(val_probs, val_true)
        platt_probs = apply_platt_scaling(y_prob, a_val, b_val)
        platt_brier = float(brier_score_loss(y_true, platt_probs))
        platt_bss = compute_brier_skill_score(platt_brier)
        platt_ece = compute_ece(y_true, platt_probs)
    else:
        platt_brier = raw_brier
        platt_bss = bss
        platt_ece = ece
        a_val, b_val = 1.0, 0.0

    op_metrics = compute_operating_point_metrics(y_true, y_prob)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier_score": raw_brier,
        "platt_brier": platt_brier,
        "brier_skill_score": bss,
        "platt_brier_skill_score": platt_bss,
        "ece": ece,
        "platt_ece": platt_ece,
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "platt_a": a_val,
        "platt_b": b_val,
        "decision_threshold": op_metrics["threshold"],
        "sensitivity": op_metrics["sensitivity"],
        "specificity": op_metrics["specificity"],
        "precision": op_metrics["precision"],
        "f1": op_metrics["f1"]
    }


def patient_clustered_bootstrap_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    n_replicates: int = 1000,
    seed: int = 42
) -> Dict[str, Tuple[float, float]]:
    """Generates 95% patient-clustered bootstrap confidence intervals."""
    rng = np.random.RandomState(seed)
    unique_pids = np.unique(patient_ids)
    n_pids = len(unique_pids)

    # Group sample indices by patient id
    pid_to_indices = {}
    for idx, pid in enumerate(patient_ids):
        pid_to_indices.setdefault(pid, []).append(idx)

    boot_aurocs = []
    boot_auprcs = []
    boot_briers = []

    for _ in range(n_replicates):
        resampled_pids = rng.choice(unique_pids, size=n_pids, replace=True)
        resampled_indices = []
        for pid in resampled_pids:
            resampled_indices.extend(pid_to_indices[pid])

        b_y = y_true[resampled_indices]
        b_p = y_prob[resampled_indices]

        if len(np.unique(b_y)) > 1:
            boot_aurocs.append(float(roc_auc_score(b_y, b_p)))
            boot_auprcs.append(float(average_precision_score(b_y, b_p)))
        boot_briers.append(float(brier_score_loss(b_y, b_p)))

    def get_ci(arr):
        if len(arr) == 0:
            return (0.0, 0.0)
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    return {
        "auroc_ci": get_ci(boot_aurocs),
        "auprc_ci": get_ci(boot_auprcs),
        "brier_ci": get_ci(boot_briers)
    }
