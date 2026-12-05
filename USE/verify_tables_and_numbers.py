import fitz
import re

doc = fitz.open('IEEE_Research_Paper_FINAL.pdf')

# Check Page 6: Table III
p6_text = doc[5].get_text()
print("=== TABLE III AUDIT ===")
lines = [l.strip() for l in p6_text.splitlines() if l.strip()]
start_t3 = False
t3_lines = []
for l in lines:
    if "TABLE III" in l:
        start_t3 = True
    if start_t3:
        t3_lines.append(l)
        if "0.0765" in l or "0.252" in l:
            break
print("\n".join(t3_lines))

# Check Page 7: Table IV
p7_text = doc[6].get_text()
print("\n=== TABLE IV AUDIT ===")
lines7 = [l.strip() for l in p7_text.splitlines() if l.strip()]
start_t4 = False
t4_lines = []
for l in lines7:
    if "TABLE IV" in l:
        start_t4 = True
    if start_t4:
        t4_lines.append(l)
        if "Treat-None" in l and "0.30" in t4_lines[-2:]:
            break
        if "0.30" in l:
            t4_lines.append(lines7[lines7.index(l)+1])
            t4_lines.append(lines7[lines7.index(l)+2])
            break
print("\n".join(t4_lines[:25]))

# Verification of key numerical metrics across the whole paper
full_text = ""
for page in doc:
    full_text += page.get_text() + "\n"

checks = [
    ("QNN AUROC: 0.7658", "0.7658" in full_text),
    ("MLP AUROC: 0.7166", "0.7166" in full_text),
    ("QNN AUPRC: 0.2957", "0.2957" in full_text),
    ("MLP AUPRC: 0.2722", "0.2722" in full_text),
    ("QNN Platt Brier: 0.0980", "0.0980" in full_text),
    ("MLP Platt Brier: 0.0964", "0.0964" in full_text),
    ("Paired AUROC diff: +0.0491", "+0.0491" in full_text),
    ("AUROC 95% CI: [-0.0409, +0.1393]", "-0.0409" in full_text and "0.1393" in full_text),
    ("AUROC p-value: 0.290", "0.290" in full_text),
    ("Paired AUPRC diff: +0.0235", "+0.0235" in full_text),
    ("AUPRC 95% CI: [-0.0843, +0.1256]", "-0.0843" in full_text and "0.1256" in full_text),
    ("AUPRC p-value: 0.624", "0.624" in full_text),
    ("QNN parameters: 957", "957" in full_text),
    ("MLP parameters: 5,537", "5,537" in full_text),
    ("Parameter reduction: 82.7%", "82.7%" in full_text),
    ("Communication payload reduction: 72.4%", "72.4%" in full_text),
    ("Platt slope a_val: 0.4415", "0.4415" in full_text),
    ("Platt intercept b_val: -0.0924", "-0.0924" in full_text or "0.0924" in full_text),
    ("Test calibration intercept alpha_test: 0.1081", "0.1081" in full_text),
    ("Test calibration slope beta_test: 1.7096", "1.7096" in full_text),
    ("DCA threshold 0.09 QNN net benefit: 0.0551", "0.0551" in full_text),
    ("DCA threshold 0.09 Treat-All net benefit: 0.0288", "0.0288" in full_text),
    ("DCA threshold 0.09 net benefit diff: 0.0264", "0.0264" in full_text),
    ("Prevalence 8.77%", "8.77%" in full_text),
    ("StandardScaler mentioned", "StandardScaler" in full_text),
]

print("\n=== NUMERICAL & FACTUAL CHECKS ===")
all_pass = True
for name, passed in checks:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")
    if not passed:
        all_pass = False

print(f"\nOverall Numerical Status: {'ALL PASS' if all_pass else 'SOME FAILED'}")

doc.close()
