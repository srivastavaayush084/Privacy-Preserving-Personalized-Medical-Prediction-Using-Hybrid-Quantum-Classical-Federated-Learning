with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

bad_brier = r"""The uncalibrated models exhibit different raw Brier scores on the test cohort. The MLP obtains a score of .1621$, whereas the hybrid QNN obtains .1106$ (paired difference $-0.0516$,  = 0.020$). This is an empirical result on the evaluated test partition. Although Pauli expectation values are bounded in $[-1, 1]$, the present experiment does not establish that this measurement range causes the observed difference. Controlled ablation studies would be required to isolate the effect of measurement scaling from network capacity and other architectural factors."""

good_brier = r"""The uncalibrated models exhibit different raw Brier scores on the test cohort. The MLP obtains a score of $0.1621$, whereas the hybrid QNN obtains $0.1106$ (paired difference $-0.0516$, $p = 0.020$). This is an empirical result on the evaluated test partition. Although Pauli expectation values are bounded in $[-1, 1]$, the present experiment does not establish that this measurement range causes the observed difference. Controlled ablation studies would be required to isolate the effect of measurement scaling from network capacity and other architectural factors."""

if bad_brier in text:
    text = text.replace(bad_brier, good_brier)
    print("Replaced corrupted Brier paragraph successfully.")
else:
    print("bad_brier not found, looking with regex...")
    import re
    p = re.compile(r'The uncalibrated models exhibit different raw Brier scores on the test cohort\..*?architectural factors\.', re.DOTALL)
    text = p.sub(good_brier, text)
    print("Replaced via regex.")

with open('IEEE_Research_Paper_FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Check good_brier in text:", good_brier in text)
