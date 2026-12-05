"""
Comprehensive Clinical Model Evaluation Suite for Phase 15.1.
Computes AUROC, AUPRC, raw Brier score, Platt-calibrated Brier score,
Expected Calibration Error (ECE, 10 bins), discrimination/classification metrics,
and patient-clustered bootstrap 95% Confidence Intervals (1,000 resamples).
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
import torch
import torch.nn as nn


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_bins: int = 10
) -> float:
    """Calculates Expected Calibration Error (ECE) with equal-width binning."""
    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    N = len(y_true)

    for i in range(num_bins):
        low = bin_boundaries[i]
        high = bin_boundaries[i + 1]
        mask = (y_prob >= low) & (y_prob < high if i < num_bins - 1 else y_prob <= high)
        n_bin = np.sum(mask)
        if n_bin > 0:
            avg_confidence = np.mean(y_prob[mask])
            avg_accuracy = np.mean(y_true[mask])
            ece += (n_bin / N) * np.abs(avg_accuracy - avg_confidence)

    return float(ece)


def fit_platt_scaling(
    val_probs: np.ndarray,
    val_true: np.ndarray
) -> LogisticRegression:
    """Fits univariate Platt logistic calibration on validation set."""
    # Logit transform with clipping
    eps = 1e-7
    clipped_probs = np.clip(val_probs, eps, 1.0 - eps)
    logits = np.log(clipped_probs / (1.0 - clipped_probs)).reshape(-1, 1)

    platt = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    platt.fit(logits, val_true)
    return platt


def apply_platt_scaling(
    platt: LogisticRegression,
    probs: np.ndarray
) -> np.ndarray:
    """Applies fitted Platt calibration to probabilities."""
    eps = 1e-7
    clipped_probs = np.clip(probs, eps, 1.0 - eps)
    logits = np.log(clipped_probs / (1.0 - clipped_probs)).reshape(-1, 1)
    cal_probs = platt.predict_proba(logits)[:, 1]
    return cal_probs


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    platt_model: Optional[LogisticRegression] = None
) -> Dict[str, Any]:
    """Computes comprehensive discrimination, calibration, and classification metrics."""
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    raw_brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_expected_calibration_error(y_true, y_prob, num_bins=10)

    # Platt calibrated metrics
    if platt_model is not None:
        cal_probs = apply_platt_scaling(platt_model, y_prob)
        platt_brier = float(brier_score_loss(y_true, cal_probs))
        platt_ece = compute_expected_calibration_error(y_true, cal_probs, num_bins=10)
    else:
        cal_probs = y_prob
        platt_brier = raw_brier
        platt_ece = ece

    # Classification at threshold
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier_score": raw_brier,
        "platt_brier": platt_brier,
        "ece": ece,
        "platt_ece": platt_ece,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "recall": sensitivity,
        "f1": f1,
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }


def patient_clustered_bootstrap_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    pids: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """Computes 95% Confidence Intervals using patient-clustered bootstrap resampling."""
    rng = np.random.RandomState(seed)
    unique_pids = np.unique(pids)
    n_pids = len(unique_pids)

    # Pre-build index map per patient
    pid_to_indices = {pid: np.where(pids == pid)[0] for pid in unique_pids}

    boot_aurocs = []
    boot_auprcs = []
    boot_briers = []

    for _ in range(n_bootstraps):
        sampled_pids = rng.choice(unique_pids, size=n_pids, replace=True)
        sampled_indices = np.concatenate([pid_to_indices[pid] for pid in sampled_pids])

        b_y_true = y_true[sampled_indices]
        b_y_prob = y_prob[sampled_indices]

        # Only evaluate if both classes are present in the bootstrap sample
        if len(np.unique(b_y_true)) > 1:
            boot_aurocs.append(roc_auc_score(b_y_true, b_y_prob))
            boot_auprcs.append(average_precision_score(b_y_true, b_y_prob))
            boot_briers.append(brier_score_loss(b_y_true, b_y_prob))

    def get_ci(arr):
        if not arr:
            return {"point": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
        point = float(np.mean(arr))
        lower = float(np.percentile(arr, 2.5))
        upper = float(np.percentile(arr, 97.5))
        return {"point": round(point, 4), "ci_lower": round(lower, 4), "ci_upper": round(upper, 4)}

    return {
        "auroc": get_ci(boot_aurocs),
        "auprc": get_ci(boot_auprcs),
        "brier_score": get_ci(boot_briers)
    }


def predict_model_probs(
    model: nn.Module,
    X: np.ndarray,
    device: str = "cpu"
) -> np.ndarray:
    """Predicts sigmoid probabilities from model."""
    model.eval()
    dev = torch.device(device)
    with torch.no_grad():
        x_tensor = torch.tensor(X, dtype=torch.float32, device=dev)
        logits = model(x_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()
    return probs
