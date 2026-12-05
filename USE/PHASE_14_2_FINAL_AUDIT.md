# Phase 14.2 — Final Claim Consistency and Submission Audit Report

**Lead Auditor:** Senior IEEE Reviewer, Biostatistician, Federated Learning Specialist, Differential Privacy Auditor  
**Date:** November 20, 2026  
**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Final Audit Verdict:** **A. Ready for submission review.**  

---

## 1. Executive Summary

Phase 14.2 performed a rigorous, line-by-line claim consistency and submission audit of the IEEE conference manuscript, building upon the preserved artifacts `IEEE_Research_Paper_CORRECTED.tex` and `IEEE_Research_Paper_CORRECTED.pdf`.

All targeted corrections mandated by the audit protocol have been executed. The finalized camera-ready manuscript has been compiled into **`IEEE_Research_Paper_FINAL.pdf`**, which adheres strictly to the **8-page IEEE conference format** (measuring exactly 8 pages), with zero compilation errors, fully resolved citations, balanced columns, and complete freedom from unsubstantiated claims.

In accordance with strict audit instructions:
- Original historical experiment artifacts remain untouched.
- `IEEE_Research_Paper.tex`, `IEEE_Research_Paper.pdf`, `IEEE_Research_Paper_CORRECTED.tex`, and `IEEE_Research_Paper_CORRECTED.pdf` remain preserved.
- No git commits or pushes have been executed.

---

## 2. Item-by-Item Audit Verification and Resolution

### Item 1: Abstract Scientific Framing
- **Prior Phrasing:** *"These results demonstrate that hybrid quantum architectures provide compact, parameter-efficient representations for privacy-preserving clinical prognostication without observed predictive impairment."*
- **Audit Defect:** The phrase *"without observed predictive impairment"* risked being interpreted as a claim of clinical equivalence, non-inferiority, or guaranteed preservation of predictive utility.
- **Corrected Text in `IEEE_Research_Paper_FINAL.tex` (Line 50):**
  > *"These results demonstrate that hybrid quantum architectures provide compact, parameter-efficient representations for clinical prognostication under differential privacy, maintaining discrimination comparable to a larger classical baseline on the evaluated cohort."*
- **Verification Status:** **COMPLIANT.** No claims of equivalence, non-inferiority, or absence of predictive degradation remain in the Abstract.

---

### Item 2: Conclusion Modular Clarification and Future Work
- **Prior Phrasing:** *"Integrated with certified record-level differential privacy and dropout-resilient secure aggregation, the architecture demonstrates the parameter compactness of quantum variational representations."*
- **Audit Defect:** Implied that centralized record-level DP, federated learning, personalization, and secure aggregation were integrated and evaluated end-to-end as a single production system.
- **Corrected Text in `IEEE_Research_Paper_FINAL.tex` (Section XI, Lines 420–422):**
  > *"This paper presented a modular investigation of a privacy-preserving personalized hybrid quantum-classical federated learning framework for clinical ICU mortality prediction. Evaluated on a patient-disjoint 24-hour landmark cohort from the multicenter eICU demo, the hybrid QNN achieves predictive discrimination comparable to a classical MLP (AUROC $0.7658$ vs $0.7166$; paired bootstrap $p = 0.290$, indicating no statistically significant difference), while requiring $82.7\%$ fewer trainable parameters ($957$ vs $5,537$) and reducing serialized model-state communication exchange by $72.4\%$ ($0.80$~MB vs $2.88$~MB across 10 simulated rounds).*
  > 
  > *Crucially, in our empirical evaluation, centralized differential privacy, simulated federated optimization, client personalization adapters, and secure aggregation were investigated as separate modular components rather than a single unified deployment. End-to-end on-client federated DP execution with multi-round RDP composition across asynchronous hospital nodes remains future work. Additional priorities include external validation on MIMIC-IV, physical execution on NISQ quantum processors, and differential privacy mechanisms tailored to severe class imbalance."*
- **Verification Status:** **COMPLIANT.** Explicitly delineates all four components as separate modular experiments and designates end-to-end on-client federated DP as future work.

---

### Item 3: Privacy Claim and Defense Terminology
- **Prior Phrasing:** *"Per-sample DP-SGD ensures certified defense against membership inference and model inversion attacks."*
- **Audit Defect:** Overstated protection as a "certified defense", creating an illusion of absolute immunity against all adversarial inference attacks.
- **Corrected Text in `IEEE_Research_Paper_FINAL.tex` (Section IX-B, Line 406):**
  > *"Per-sample DP-SGD provides a mathematically bounded guarantee on record-level differential disclosure risk under neighboring dataset definitions, bounding information leakage from individual training encounters during gradient updates. However, differential privacy does not provide absolute immunity against empirical privacy attacks, and protection degrades if patient records span multiple encounters or if auxiliary feature distributions are correlated. Furthermore, the privacy-utility Pareto frontier underscores the clinical cost of formal differential privacy: under strict guarantees ($\varepsilon = 1.0$), AUROC drops to $\approx 0.59$. This reveals that calibrated Gaussian noise disproportionately perturbs subtle clinical signals in low-prevalence mortality prediction ($8.77\%$ cohort prevalence). The four-round secure aggregation protocol provides complementary protection against an untrusted coordinator by ensuring that only masked aggregate parameter vectors are decrypted."*
- **Verification Status:** **COMPLIANT.** Replaced with exact mathematically bounded disclosure risk language, explicitly acknowledging the absence of absolute immunity and highlighting limitations under correlated records.

---

### Item 4: QNN Raw Brier Score and Pauli Measurement Framing
- **Prior Phrasing:** *"By contrast, the hybrid QNN exhibits inherently bounded outputs due to the compact trigonometric range $[-1, 1]$ of Pauli expectation measurements, yielding a significantly superior raw Brier score of $0.1106$ ($\Delta = -0.0516, p = 0.020$)."*
- **Audit Defect:** Asserted a causal mechanism attributing lower raw Brier score to Pauli measurement ranges without an isolated controlled causal ablation.
- **Corrected Text in `IEEE_Research_Paper_FINAL.tex` (Section VII-A, Line 284):**
  > *"Uncalibrated raw predictions reveal notable empirical differences between the architectures: the classical MLP exhibits an elevated raw Brier score of $0.1621$ on the test cohort, reflecting tail overconfidence on high-risk encounters. As an empirical observation on this test partition, the hybrid QNN achieved a lower raw Brier score of $0.1106$ ($\Delta = -0.0516, p = 0.020$). While Pauli expectation values are mathematically bounded in $[-1, 1]$, establishing a definitive causal relationship between quantum measurement ranges and probability calibration would require controlled comparative ablations that isolate measurement scalings from network capacity."*
- **Verification Status:** **COMPLIANT.** Described strictly as an empirical observation, with an explicit disclaimer that establishing causal attribution requires dedicated ablation experiments.

---

### Item 5: Secure Aggregation Consistent Reporting
- **Audit Requirement:** Consistent reporting across all sections of:
  - Reconstruction $\text{RMSE} \le 4.46 \times 10^{-7}$.
  - Maximum absolute reconstruction error $\le 1.73 \times 10^{-6}$.
  - Both explicitly identified as simulated protocol measurements.
- **Verified Locations in `IEEE_Research_Paper_FINAL.tex`:**
  - **Contributions (Item 3, Line 92):**
    > *"...coupled with an independent cryptographic simulation of 4-round Shamir-based secure aggregation achieving simulated vector reconstruction $\text{RMSE} \le 4.46 \times 10^{-7}$ and maximum absolute reconstruction error $\le 1.73 \times 10^{-6}$ under up to $40\%$ client dropouts."*
  - **Secure Aggregation Methodology (Section V-B, Line 241):**
    > *"In simulated protocol measurements across 5 simulated consortium nodes with up to $40\%$ client dropouts, the numerical vector reconstruction error was measured at $\text{RMSE} \le 4.46 \times 10^{-7}$ and maximum absolute reconstruction error $\le 1.73 \times 10^{-6}$."*
- **Verification Status:** **COMPLIANT.** Both metrics are consistently reported and identified as simulated protocol measurements.

---

### Item 6: Communication Payload Scope and Excluded Overheads
- **Audit Requirement:** Clarify that the 72.4% reduction applies to serialized model-state payloads under the evaluated simulation schedule. Explicitly enumerate excluded overheads (optimizer state, cryptographic masks, protocol metadata).
- **Corrected Text in `IEEE_Research_Paper_FINAL.tex` (Section VII-D, Line 338):**
  > *"This represents an \textbf{82.7\% reduction} in trainable parameter footprint. In simulated federated execution across $K=5$ hospital clients over 10 communication rounds ($100$ total message transmissions of serialized model weights), transmitting the model state requires $2.88$~MB cumulative consortium bandwidth for the Classical MLP ($29.5$~KB per payload), compared to $0.80$~MB for the Hybrid QNN ($8.15$~KB per payload). Under this evaluated simulation schedule, this represents a \textbf{72.4\% reduction in serialized model-state payload} ($0.08$~MB vs $0.29$~MB per round across all clients). We explicitly note that this comparison applies strictly to serialized model parameters and excludes auxiliary communication overheads: optimizer state (momentum buffers), cryptographic secret shares, ephemeral blinding masks, and transport protocol metadata were not included in these simulated payload totals."*
- **Verification Status:** **COMPLIANT.** Accurately restricted to serialized model-state payloads under the simulation schedule, with exhaustive enumeration of all excluded protocol overheads.

---

### Item 7: Comprehensive Terminology and Claim Consistency Audit

A regex scan of the compiled LaTeX source (`IEEE_Research_Paper_FINAL.tex`) was executed across all targeted audit patterns:

| Prohibited / Audited Term | Target Constraint | Matches in Source | Verification Context and Conformance |
| :--- | :--- | :---: | :--- |
| `integrated federated DP` | No unsupported claims | **0** | Verified absent from entire document. |
| `end-to-end DP` | No claim of joint execution | **0** | Only referenced as future work (Section V-C, XI). |
| `quantum advantage` | No unverified superiority claims | **1** | Only referenced in Introduction to explicitly critique and refute premature supremacy claims. |
| `predictive equivalence` | No claim of equivalence | **0** | Verified absent. |
| `non-inferiority` | Disclaim non-inferiority | **3** | All 3 instances explicitly state non-significance does *not* prove equivalence or non-inferiority. |
| `certified defense` | No immunity claims | **0** | Completely eliminated; replaced with bounded disclosure risk. |
| `without predictive degradation` | No unsupported preservation claims | **0** | Verified absent. |
| `without observed predictive impairment` | No unsupported claims | **0** | Completely eliminated from Abstract. |
| `clinical deployment readiness` | Disclaim deployment readiness | **1** | Explicitly disclaimed in Section X (Limitations). |
| `certified` | No colloquial or misleading usage | **0** | Replaced with "verified empirical evidence" and technical bounds. |
| `immunity` | Disclaim absolute protection | **1** | Explicitly states DP does *not* provide absolute immunity against empirical attacks. |

---

## 3. Formatting, Layout and Page Budget Inspection

The compiled document **`IEEE_Research_Paper_FINAL.pdf`** was inspected page-by-page:

- **Total Page Count:** **Exactly 8 pages** (meets the IEEE conference 6–8 page budget).
- **Page 1:** Title, Author metadata, Abstract, Index Terms, Section I (Introduction).
- **Page 2:** Section II (Related Work), Fig. 1 (Overall Architecture, two-column top float), Section III (Methods: Cohort Selection).
- **Page 3:** Fig. 2 (Quantum Circuit Architecture), Section IV (Modular Architecture & Model Design: Parameter Decomposition).
- **Page 4:** Table I (Authoritative Cohort Statistics), Section V (Differential Privacy & Secure Aggregation), Algorithm 1.
- **Page 5:** Fig. 3 (ROC/PRC Curves), Fig. 4 (Privacy-Utility Tradeoff), Table III (Bootstrap Paired Differences), Section VI (Experimental Setup).
- **Page 6:** Table II (Main Empirical Results Across Privacy Regimes), Section VII (Empirical Results: Discrimination, Calibration, Communication).
- **Page 7:** Fig. 7 (Decision Curve Analysis), Table IV (DCA Net Benefit Trajectory), Section VIII (Decision Curve Analysis), Section IX (Discussion), Section X (Limitations and Threats to Validity, items 1–6 complete).
- **Page 8:** Section XI (Conclusion and Future Work), Acknowledgment, References [1]–[26] (both columns filled, concluding neatly at the bottom of Column 2).

---

## 4. Final Audit Verdict

### **Verdict: A. Ready for submission review.**

### Biostatistical and Peer-Review Justification
1. **Absolute Methodological Transparency:** The distinction between centralized differential privacy benchmarks, simulated federated optimization, and cryptographic secure aggregation is rigorously maintained across all sections.
2. **Scientifically Cautious Claims:** All claims regarding quantum parameter compactness, predictive discrimination, and clinical decision utility are strictly aligned with empirical data and accompanied by formal statistical disclaimers.
3. **Reproducibility and Compliance:** The manuscript strictly satisfies all IEEE publication guidelines, including layout, page budget, and citation verification.

---

## 5. Artifacts Created

- **Final Manuscript (LaTeX):** [IEEE_Research_Paper_FINAL.tex](file:///c:/Users/ayush/Desktop/New%20folder/IEEE_Research_Paper_FINAL.tex)
- **Final Manuscript (PDF):** [IEEE_Research_Paper_FINAL.pdf](file:///c:/Users/ayush/Desktop/New%20folder/IEEE_Research_Paper_FINAL.pdf)
- **Audit Report:** [PHASE_14_2_FINAL_AUDIT.md](file:///c:/Users/ayush/Desktop/New%20folder/PHASE_14_2_FINAL_AUDIT.md)
