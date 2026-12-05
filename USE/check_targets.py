with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

brier_target = r"""The uncalibrated models exhibit different raw Brier scores on the test cohort. The MLP obtains a score of $0.1621$, whereas the hybrid QNN obtains $0.1106$ (paired difference $-0.0516$, $p = 0.020$). This is an empirical result on the evaluated test partition. Although Pauli expectation values are bounded in $[-1, 1]$, the present experiment does not establish that this measurement range causes the observed difference. Controlled ablation studies would be required to isolate the effect of measurement scaling from network capacity and other architectural factors."""

comm_target = r"""The hybrid QNN contains 957 trainable parameters, compared with 5,537 for the classical MLP, corresponding to an 82.7\% reduction in parameter count. In the simulated federated communication experiment involving five clients and ten rounds, the serialized model-state payload was 8.15~KB per transmission for the QNN and 29.5~KB for the MLP. Across the evaluated schedule, cumulative payload was approximately 0.80~MB and 2.88~MB, respectively, representing a 72.4\% reduction for the QNN. These figures quantify serialized model-state payload only; optimizer states, cryptographic shares, masking data, transport metadata, and other protocol overheads were excluded."""

print("Brier target in text?", brier_target in text)
print("Comm target in text?", comm_target in text)

if brier_target not in text:
    print("Checking why Brier target not in text...")
if comm_target not in text:
    print("Checking why Comm target not in text...")
