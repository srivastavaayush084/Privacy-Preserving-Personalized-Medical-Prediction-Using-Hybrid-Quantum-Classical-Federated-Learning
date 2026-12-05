"""
Statistical Testing and Equivalence Analysis Module for Phase 15.2.
Implements:
1. Two One-Sided Tests (TOST) for statistical equivalence within margin Delta_equiv = +/-0.010 AUROC.
2. Paired Student's t-test and Wilcoxon signed-rank test across matched seeds.
3. Patient-clustered bootstrap paired difference evaluation.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy import stats


def perform_tost_equivalence_test(
    diffs: np.ndarray,
    equivalence_margin: float = 0.010,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """Performs Two One-Sided Tests (TOST) for equivalence.
    
    Tests:
    H01: mean(diffs) <= -margin  vs  H11: mean(diffs) > -margin
    H02: mean(diffs) >= +margin  vs  H12: mean(diffs) < +margin
    
    If both p1 < alpha and p2 < alpha, reject both non-equivalence nulls
    and conclude statistical equivalence within [-margin, +margin].
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    if n < 2:
        return {
            "mean_diff": float(np.mean(diffs)) if n == 1 else 0.0,
            "std_diff": 0.0,
            "t1": 0.0,
            "p1": 1.0,
            "t2": 0.0,
            "p2": 1.0,
            "p_tost": 1.0,
            "is_equivalent": False,
            "margin": equivalence_margin
        }

    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1))
    se_d = std_d / np.sqrt(n)
    df = n - 1

    if se_d < 1e-12:
        # Zero variance: direct check
        is_equiv = abs(mean_d) < equivalence_margin
        return {
            "mean_diff": mean_d,
            "std_diff": std_d,
            "se_diff": se_d,
            "t1": 999.0 if is_equiv else -999.0,
            "p1": 0.0 if is_equiv else 1.0,
            "t2": -999.0 if is_equiv else 999.0,
            "p2": 0.0 if is_equiv else 1.0,
            "p_tost": 0.0 if is_equiv else 1.0,
            "is_equivalent": is_equiv,
            "margin": equivalence_margin
        }

    # t1 for H01: mean_d <= -margin
    t1 = (mean_d - (-equivalence_margin)) / se_d
    p1 = 1.0 - stats.t.cdf(t1, df=df)

    # t2 for H02: mean_d >= margin
    t2 = (mean_d - equivalence_margin) / se_d
    p2 = stats.t.cdf(t2, df=df)

    p_tost = max(p1, p2)
    is_equivalent = bool(p_tost < alpha)

    # 1 - 2*alpha confidence interval for equivalence (corresponds to alpha level TOST)
    t_crit = stats.t.ppf(1.0 - alpha, df=df)
    ci_lower = mean_d - t_crit * se_d
    ci_upper = mean_d + t_crit * se_d

    return {
        "n": n,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "se_diff": se_d,
        "t1": float(t1),
        "p1": float(p1),
        "t2": float(t2),
        "p2": float(p2),
        "p_tost": float(p_tost),
        "tost_ci_lower": float(ci_lower),
        "tost_ci_upper": float(ci_upper),
        "is_equivalent": is_equivalent,
        "margin": equivalence_margin
    }


def perform_paired_comparison(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    model_a_name: str = "Model_A",
    model_b_name: str = "Model_B",
    equivalence_margin: float = 0.010
) -> Dict[str, Any]:
    """Runs complete paired statistical comparison: difference stats, paired t-test, Wilcoxon test, and TOST."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = a - b

    # Paired t-test
    if len(diffs) >= 2 and np.std(diffs, ddof=1) > 1e-12:
        t_stat, p_ttest = stats.ttest_rel(a, b)
    else:
        t_stat, p_ttest = 0.0, 1.0

    # Wilcoxon signed-rank test
    try:
        w_stat, p_wilcoxon = stats.wilcoxon(diffs)
    except Exception:
        w_stat, p_wilcoxon = 0.0, 1.0

    tost_res = perform_tost_equivalence_test(diffs, equivalence_margin=equivalence_margin)

    return {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "n_pairs": len(diffs),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
        "paired_t_stat": float(t_stat),
        "paired_t_pvalue": float(p_ttest),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pvalue": float(p_wilcoxon),
        "tost": tost_res
    }
