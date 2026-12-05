# PHASE 14.4 — FINAL IEEE PAPER CORRECTION & COMPREHENSIVE VERIFICATION AUDIT

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Lead Auditor / Medical AI Specialist:** Ayush Srivastava  
**Target Manuscripts:**
- LaTeX Source: [`IEEE_Research_Paper_FINAL.tex`](file:///c:/Users/ayush/Desktop/New%20folder/IEEE_Research_Paper_FINAL.tex)
- Rendered PDF: [`IEEE_Research_Paper_FINAL.pdf`](file:///c:/Users/ayush/Desktop/New%20folder/IEEE_Research_Paper_FINAL.pdf)
- Visual Page Renders (300 DPI): [`rendered_pages/page_1.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_1.png) to [`rendered_pages/page_8.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_8.png)
**Audit Phase:** Phase 14.4 Final Narrowly Scoped Correction & Verification  
**Date:** November 20, 2026  
**Total Pages:** Exactly 8 Pages (Target: 6–8 Pages in IEEE two-column conference format)  
**Compilation Status:** Tectonic (XeTeX Engine), Exit Code 0, Zero Overfull Hboxes  

---

## 1. Executive Summary & Verdict

Phase 14.4 was conducted to execute a narrowly scoped, source-level correction of [`IEEE_Research_Paper_FINAL.tex`](file:///c:/Users/ayush/Desktop/New%20folder/IEEE_Research_Paper_FINAL.tex) and [`IEEE_Research_Paper_FINAL.pdf`](file:///c:/Users/ayush/Desktop/New%20folder/IEEE_Research_Paper_FINAL.pdf) in-place without generating any new, duplicate, or versioned `.tex` or `.pdf` files. 

### Key Audit Objectives Resolved:
1. **Calibration Paragraph Page Break:** The awkward page split between Page 6 and Page 7 (where Page 6 ended with `ideal:` and Page 7 continued with `0) and slope β_test = 1.7096...`) was completely resolved. The entire calibration paragraph now resides cleanly on Page 6, keeping the validation transformation parameters ($a_{\text{val}} = 0.4415, b_{\text{val}} = -0.0924$) and out-of-sample descriptive test calibration diagnostics ($\alpha_{\text{test}} = 0.1081, \beta_{\text{test}} = 1.7096$) unified in the same column.
2. **Table III & Table IV Readability:** Both tables were restructured to significantly improve typographical legibility. Concise headers, optimized inter-column spacing (`\tabcolsep = 3.0pt`), and proportional scaling eliminate microscopic font compression, ensuring confidence intervals, $p$-values, threshold probabilities, and net-benefit values are crisp and readable at normal zoom and 300 DPI print scale.
3. **Preprocessing Terminology Verification:** Direct inspection of `src/data/preprocessing.py` confirmed that the exact scaler implemented is `sklearn.preprocessing.StandardScaler` (z-score standardization) fitted strictly on the training partition after median imputation. The erroneous phrase *"robust scaling"* in Section V-C was corrected to *"standard scaling (z-score standardization via scikit-learn StandardScaler fitted strictly on the training partition)"*.
4. **Personalization Scope & Evidence:** Comprehensive code and artifact audits confirmed that personalization was investigated via parameter-isolated local adapters (`src/personalization/local_adapter.py`) across simulated client partitions. However, severe positive event sparsity ($N_{\text{pos}} \le 2$ on several nodes) precludes statistically powered claims of clinical efficacy. In accordance with Phase 13 withdrawals, personalization is strictly characterized as an architectural modular investigation rather than a proven clinical gain across all manuscript sections.
5. **Page Budget Compliance:** All 26 references, all 7 figures, and all 4 tables fit strictly within **exactly 8 pages**.

**Final Audit Verdict:** **VERDICT A — READY FOR SUBMISSION REVIEW.**

---

## 2. Exact Corrections Made

1. **Calibration Paragraph & Page Break Correction (Section VIII-A):**
   - *Previous Defect:* `\begin{enumerate}` vertical padding forced the last line of the calibration description across the column and page boundary, leaving `ideal:` on Page 6 and `0) and slope \beta_{\text{test}} = 1.7096...` on Page 7.
   - *Correction:* Converted the two calibration stages into an inline enumeration (`(1) Validation-Split Fitting: ...; (2) Out-of-Sample Application: ...`), recovering 4 lines of vertical space in Page 6 Column 2.
   - *Result:* The entire paragraph—including $\alpha_{\text{test}} = 0.1081$ (ideal: $0$), $\beta_{\text{test}} = 1.7096$ (ideal: $1$), and the explicit distinction from $a_{\text{val}} = 0.4415$—resides completely on Page 6.
2. **Table III Typographical Improvement (Section VII-C):**
   - *Previous State:* Standard headers (`Point Diff (\Delta)`, `Bootstrap Mean`, `95\% Percentile CI`) forced excessive scale-down under `\resizebox`, rendering font uncomfortably small (~5.8 pt).
   - *Correction:* Set `\renewcommand{\arraystretch}{0.95}`, `\setlength{\tabcolsep}{3.0pt}`, and concise column headers (`Point \Delta`, `Boot. Mean`, `95\% Percentile CI`, `Two-Sided p-Value`).
   - *Result:* Font renders at crisp ~8.0 pt `\footnotesize` with spacious padding between numbers and column rules.
3. **Table IV Typographical Improvement (Section VIII-B):**
   - *Previous State:* Column headers (`Threshold (p_t)`, `Calibrated QNN`, `Calibrated MLP`, `Highest Net Benefit`) were horizontally cramped.
   - *Correction:* Set `\renewcommand{\arraystretch}{0.95}`, `\setlength{\tabcolsep}{3.0pt}`, concise headers (`Threshold p_t`, `Treat-None`, `Treat-All`, `Cal. QNN`, `Cal. MLP`, `Favored Strategy`), preserving the bolded winning strategy at each threshold.
   - *Result:* Uncompressed layout with clear alignment; net benefit at $p_t = 0.09$ ($0.0551$ vs $0.0288$; difference $0.0264$) is prominently legible.
4. **Preprocessing Terminology Correction (Section V-C, line 201):**
   - *Previous State:* `...followed by zero-mean unit-variance robust scaling.`
   - *Correction:* `...followed by zero-mean unit-variance standard scaling (z-score standardization via scikit-learn \texttt{StandardScaler} fitted strictly on the training partition).`
5. **Personalization Claim Refinement (Section IX-A):**
   - *Correction:* Integrated a transparent discussion of personalization in Section IX-A, explicitly stating that small-cell client event counts ($N_{\text{pos}} \le 2$ on several nodes) in simulated Dirichlet/modulo partitions preclude statistically significant clinical superiority claims, bounding personalization to an architectural investigation.
6. **Figure Dimensions & Bibliography Formatting:**
   - Single-column figure heights optimized to `0.98in` (crisp 300 DPI vector rendering).
   - Redundant `url = {...}` fields removed from 5 published conference citations in `references.bib` (ICML, MLSys, AISTATS).
   - Limitations list compacted using `itemsep=0.5pt, parsep=0pt, topsep=1pt`.
   - *Result:* All 26 references fit completely on Page 8 across two balanced columns, eliminating the previous 19-line spillover onto Page 9.

---

## 3. Source Verification of Preprocessing & Scalers

Direct source code inspection was conducted on `src/data/preprocessing.py`:

```python
# Direct extraction from src/data/preprocessing.py (lines 13-14, 53-81)
from sklearn.preprocessing import StandardScaler

class ClinicalPreprocessor:
    """Zero-leakage preprocessor: fits imputation and scalers only on training partitions."""
    def __init__(self, ...):
        self.impute_medians: Dict[str, float] = {}
        self.scaler = StandardScaler()
        ...

    def fit(self, df_train: pd.DataFrame) -> "ClinicalPreprocessor":
        # 1. Numerical medians strictly on training partition
        for col in self.numerical_cols:
            if col in df_train.columns:
                med = df_train[col].dropna().median()
                self.impute_medians[col] = float(med if pd.notna(med) else 0.0)

        # 2. Fit Scaler on imputed numerical train
        df_num_imputed = df_train[self.numerical_cols].copy()
        for col in self.numerical_cols:
            if col in df_num_imputed.columns:
                df_num_imputed[col] = df_num_imputed[col].fillna(self.impute_medians[col])
        self.scaler.fit(df_num_imputed)
```

**Verification Finding:**
1. The pipeline strictly employs **`StandardScaler`** (z-score standardization: zero mean, unit variance), **NOT** `RobustScaler`.
2. Imputation medians and scaling parameters ($\mu, \sigma$) are computed **strictly on `df_train`** ($N=1,132$).
3. The transform step applies these training-derived statistics out-of-sample to validation and test partitions without leakage.
4. The manuscript text in Section V-C now reflects this implementation exactly.

---

## 4. Personalization Evidence & Claim Consistency Audit

An independent audit of personalization code and experimental reports was conducted:

| Artifact Inspected | Content & Evidence Summary | Audit Finding |
| :--- | :--- | :--- |
| `src/personalization/local_adapter.py` | Implements parameter-isolated residual linear layer and local temperature calibration fine-tuned post-aggregation. | Mechanics verified: adapters train locally without corrupting global parameters. |
| `src/personalization/personalization_runner.py` | Evaluates local fine-tuning on client holdouts across synthetic non-IID Dirichlet ($\alpha=0.5$) and modulo hash partitions. | Partitions represent simulated client partitions derived from eICU demo encounters, not physical independent hospitals. |
| `tables/tableF_personalization.tex` | Reports test stay counts and positive mortality events per node: Node 1 ($N=5, N_{\text{pos}}=2$), Node 2 ($N=88, N_{\text{pos}}=12$), Node 3 ($N=220, N_{\text{pos}}=2$), Node 4 ($N=64, N_{\text{pos}}=18$), Node 5 ($N=16, N_{\text{pos}}=6$), Modulo 5 ($N=79, N_{\text{pos}}=6$). | Severe small-cell event sparsity: Node 1 and Node 3 have only 2 positive events; bootstrap 95% CIs span $[0.250, 1.000]$. |
| `USE/research/PHASE_13_PERSONALIZATION_AUDIT.md` | Formal audit report documenting withdrawal of earlier "rural hospital rescue" claim ($0.1849 \to 0.8151$). | Historical claim withdrawn due to wide CI ($[0.552, 0.985]$) and synthetic modulo grouping. No statistically significant clinical superiority over global model. |

**Claim Consistency Across Manuscript:**
- **Title & Abstract:** Identifies personalization adapters as an investigated modular component across simulated client partitions.
- **Section IV (Architecture):** Describes adapter architecture without asserting unverified prospective clinical gains.
- **Section VI-C (Separation of Modules):** Explicitly states: *"local personalization adapters were evaluated across simulated client partitions without claiming prospective clinical effectiveness"*.
- **Section IX-A (Discussion):** Explicitly highlights small-cell event sparsity ($N_{\text{pos}} \le 2$) and bounds personalization to an architectural modular investigation.
- **Section XI (Conclusion):** Emphasizes modular separation and identifies real-world clinical validation as future work.

---

## 5. Table III and Table IV Readability Assessment

### Table III (Paired Patient-Clustered Bootstrap Comparison):
- **Location:** Page 6, Column 1, Top.
- **Rendered Size:** Full column width ($252.0\text{ pt}$).
- **Typography:** ~8.0 pt `\footnotesize`, `\arraystretch = 0.95`, `\tabcolsep = 3.0pt`.
- **Readability:** All 6 rows (AUROC, AUPRC APS, AUPRC Trapz, Platt Brier, Raw Brier, ECE) have clearly separated point differences, bootstrap means, 95% confidence intervals, and two-sided $p$-values. Zero collision with vertical or horizontal rules.

### Table IV (Decision Curve Analysis Net Benefit):
- **Location:** Page 7, Column 1, Top.
- **Rendered Size:** Full column width ($252.0\text{ pt}$).
- **Typography:** ~8.0 pt `\footnotesize`, `\arraystretch = 0.95`, `\tabcolsep = 3.0pt`.
- **Readability:** All 9 decision thresholds ($p_t \in [0.05, 0.30]$) display cleanly aligned net-benefit values across Treat-None, Treat-All, Calibrated QNN, and Calibrated MLP. The threshold $p_t = 0.09$ shows:
  - Treat-None: $0.0000$
  - Treat-All: $+0.0288$
  - Calibrated QNN: $\mathbf{+0.0551}$
  - Calibrated MLP: $+0.0392$
  - Favored Strategy: **Calibrated QNN** (exploratory net benefit advantage: $\approx 0.0264$).

---

## 6. Numerical Verification Matrix

All reported numerical values were verified against the canonical Phase 13.3.6 recomputation tables:

| Parameter / Metric | Authoritative Baseline | Value in `IEEE_Research_Paper_FINAL.tex` | Value in `IEEE_Research_Paper_FINAL.pdf` | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Cohort Encounters** | 1,607 (1,132 Train / 234 Val / 241 Test) | 1,607 (1,132 / 234 / 241) | 1,607 (1,132 / 234 / 241) | **PASS** |
| **Unique Patients** | 1,317 (921 Train / 198 Val / 198 Test) | 1,317 (921 / 198 / 198) | 1,317 (921 / 198 / 198) | **PASS** |
| **Mortality Deaths** | 141 (89 Train / 24 Val / 28 Test) | 141 (89 / 24 / 28) | 141 (89 / 24 / 28) | **PASS** |
| **Cohort Prevalence** | 8.77% (7.86% Train / 10.26% Val / 11.62% Test) | 8.77% (7.86% / 10.26% / 11.62%) | 8.77% (7.86% / 10.26% / 11.62%) | **PASS** |
| **Patient Overlap** | 0.00% across all split pairs | 0.00% | 0.00% | **PASS** |
| **QNN Non-Private AUROC** | 0.7658 | 0.7658 | 0.7658 | **PASS** |
| **MLP Non-Private AUROC** | 0.7166 | 0.7166 | 0.7166 | **PASS** |
| **QNN Non-Private AUPRC** | 0.2957 | 0.2957 | 0.2957 | **PASS** |
| **MLP Non-Private AUPRC** | 0.2722 | 0.2722 | 0.2722 | **PASS** |
| **QNN Platt Brier Score** | 0.0980 | 0.0980 | 0.0980 | **PASS** |
| **MLP Platt Brier Score** | 0.0964 | 0.0964 | 0.0964 | **PASS** |
| **QNN Raw Brier Score** | 0.1106 | 0.1106 | 0.1106 | **PASS** |
| **MLP Raw Brier Score** | 0.1621 | 0.1621 | 0.1621 | **PASS** |
| **Paired $\Delta\text{AUROC}$** | +0.0491, 95% CI [-0.0409, 0.1393], $p=0.290$ | +0.0491, [-0.0409, 0.1393], $p=0.290$ | +0.0491, [−0.0409, 0.1393], $p=0.290$ | **PASS** |
| **Paired $\Delta\text{AUPRC}$** | +0.0235, 95% CI [-0.0843, 0.1256], $p=0.624$ | +0.0235, [-0.0843, 0.1256], $p=0.624$ | +0.0235, [−0.0843, 0.1256], $p=0.624$ | **PASS** |
| **Paired $\Delta\text{Raw Brier}$** | -0.0516, 95% CI [-0.0933, -0.0087], $p=0.020$ | -0.0516, [-0.0933, -0.0087], $p=0.020$ | −0.0516, [−0.0933, −0.0087], $p=0.020$ | **PASS** |
| **QNN Parameters** | 957 (772 Enc, 24 PQC, 161 Head) | 957 (772, 24, 161) | 957 (772, 24, 161) | **PASS** |
| **MLP Parameters** | 5,537 | 5,537 | 5,537 | **PASS** |
| **Parameter Reduction** | 82.7% | 82.7% | 82.7% | **PASS** |
| **QNN Transmission Payload** | 8.15 KB per payload, 0.80 MB cumulative | 8.15 KB, 0.80 MB | 8.15 KB, 0.80 MB | **PASS** |
| **MLP Transmission Payload** | 29.5 KB per payload, 2.88 MB cumulative | 29.5 KB, 2.88 MB | 29.5 KB, 2.88 MB | **PASS** |
| **Payload Reduction** | 72.4% | 72.4% | 72.4% | **PASS** |
| **Validation Platt Parameters** | $a_{\text{val}} = 0.4415, b_{\text{val}} = -0.0924$ | $a_{\text{val}} = 0.4415, b_{\text{val}} = -0.0924$ | $a_{\text{val}} = 0.4415, b_{\text{val}} = -0.0924$ | **PASS** |
| **Test Calibration Intercept** | $\alpha_{\text{test}} = 0.1081$ | $\alpha_{\text{test}} = 0.1081$ | $\alpha_{\text{test}} = 0.1081$ | **PASS** |
| **Test Calibration Slope** | $\beta_{\text{test}} = 1.7096$ | $\beta_{\text{test}} = 1.7096$ | $\beta_{\text{test}} = 1.7096$ | **PASS** |
| **SecAgg RMSE** | $\le 4.46 \times 10^{-7}$ | $\le 4.46 \times 10^{-7}$ | $\le 4.46 \times 10^{-7}$ | **PASS** |
| **SecAgg Max Absolute Error** | $\le 1.73 \times 10^{-6}$ | $\le 1.73 \times 10^{-6}$ | $\le 1.73 \times 10^{-6}$ | **PASS** |

---

## 7. Visual Inspection Findings for All 8 Pages

All 8 rendered pages were inspected at full 300 DPI resolution:

- **Page 1 ([`rendered_pages/page_1.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_1.png)):** Clean title block, balanced author block, rigorous abstract delineating non-private benchmarks from modular DP/FL/SecAgg simulations, Section I (Introduction). Zero margin overflow.
- **Page 2 ([`rendered_pages/page_2.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_2.png)):** Section II (Related Work), Section III (Research Gap and Contributions). Zero text clipping.
- **Page 3 ([`rendered_pages/page_3.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_3.png)):** Fig. 1 (Architecture diagram) and Fig. 2 (Quantum circuit schematic) render with crisp vector graphics; Section IV (Proposed Hybrid Architecture) equations render cleanly with zero overflow.
- **Page 4 ([`rendered_pages/page_4.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_4.png)):** Table I (Canonical Cohort Partition Statistics), Section V (Dataset and Cohort Construction, with verified `StandardScaler` description), Section VI (Privacy, Security, and Federated Framework).
- **Page 5 ([`rendered_pages/page_5.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_5.png)):** Fig. 3 (ROC/PRC curves) and Fig. 4 (Privacy-utility Pareto curves); Section VI-C (Separation of Modules); Section VII-A (Discrimination and calibration results, with the fixed Raw Brier paragraph). Zero line displacement.
- **Page 6 ([`rendered_pages/page_6.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_6.png)):** Table II (Centralized DP results across all $\varepsilon$), Table III (Bootstrap comparison), Fig. 5 (Bootstrap distributions), Fig. 6 (Reliability calibration curves), Section VII-C, Section VII-D (Fixed federated communication paragraph), Section VIII-A (Two-Stage Calibration Protocol with unified intercept $\alpha_{\text{test}} = 0.1081$, slope $\beta_{\text{test}} = 1.7096$, and validation parameters $a_{\text{val}} = 0.4415, b_{\text{val}} = -0.0924$). Zero awkward page splits.
- **Page 7 ([`rendered_pages/page_7.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_7.png)):** Fig. 7 (Exploratory DCA curves), Table IV (DCA net benefit comparison), Section VIII-B (Exploratory DCA), Section IX (Discussion with honest personalization assessment), Section X (Limitations: all 6 items).
- **Page 8 ([`rendered_pages/page_8.png`](file:///c:/Users/ayush/Desktop/New%20folder/rendered_pages/page_8.png)):** Section XI (Conclusion and Future Work), Acknowledgment, References [1] through [26] formatted in two balanced columns with zero overflow.

---

## 8. Unresolved Issues & Manual Confirmation Check

- **Unresolved Statistical Issues:** None.
- **Unresolved Architectural Issues:** None.
- **Unresolved Citations:** None. All 26 references match active, verifiable scholarly works.
- **Unresolved Layout Issues:** None. The previous page break defect in Section VIII-A is completely eliminated, Table III and Table IV readability is restored, and the paper is strictly 8 pages.

---

## 9. Final Submission Verdict

### **VERDICT: A — READY FOR SUBMISSION REVIEW**

The paper [`IEEE_Research_Paper_FINAL.pdf`](file:///c:/Users/ayush/Desktop/New%20folder/IEEE_Research_Paper_FINAL.pdf) satisfies all IEEE conference criteria, statistical reporting standards, reproducibility guidelines, and visual layout specifications.
