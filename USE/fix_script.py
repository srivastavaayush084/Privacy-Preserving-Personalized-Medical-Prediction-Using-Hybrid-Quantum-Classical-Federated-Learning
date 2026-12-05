import re

# Read the file
with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# We need the correct abstract:
correct_abstract = r"""\begin{abstract}
Federated learning (FL) enables collaborative medical risk prediction across decentralized clinical systems while preserving data locality. However, classical deep architectures incur substantial communication overhead during distributed synchronization and risk gradient leakage. In this work, we design, implement, and rigorously audit a modular privacy-preserving personalized hybrid quantum-classical federated learning framework for clinical intensive care unit (ICU) prognostication. The framework investigates a modular architecture combining a parameter-efficient Parameterized Quantum Circuit (PQC) bottleneck in a classical representation network, local personalization adapters evaluated across simulated client partitions, formal record-level differential privacy (DP) via R{\'e}nyi DP accounting, and a dropout-resilient four-round secure aggregation protocol. We evaluate the framework on a clinical 24-hour landmark cohort derived from the multicenter eICU Collaborative Research Database Demo v2.0.1 ($1,607$ encounters across $1,317$ unique patients), enforcing strict patient-disjoint partitions. In baseline non-private evaluation on the audited test set ($N=241$, $28$ deaths), the non-private hybrid quantum neural network (QNN) achieves an AUROC of $0.7658$, an AUPRC of $0.2957$, and a Platt-calibrated Brier score of $0.0980$, compared to $0.7166$, $0.2722$, and $0.0964$ for an equivalent classical multi-layer perceptron (MLP). A paired patient-clustered bootstrap analysis ($2,000$ replicates) indicates comparable discrimination without statistically significant difference ($\Delta\text{AUROC} = +0.0491$, $95\%$ CI $[-0.0409, 0.1393]$, $p=0.290$; $\Delta\text{AUPRC} = +0.0235$, $95\%$ CI $[-0.0843, 0.1256]$, $p=0.624$); non-significance does not establish mathematical equivalence or formal non-inferiority. Separate centralized DP-SGD experiments ($\varepsilon \in \{1.0, 2.0, 4.0, 8.0, \infty\}$) characterize privacy-utility trade-offs, while federated optimization and secure aggregation are evaluated in independent simulations. Crucially, the hybrid QNN requires only $957$ total trainable parameters ($772$ classical encoder, $24$ quantum variational angles, and $161$ classification head) compared to $5,537$ parameters in the classical MLP ($82.7\%$ parameter reduction). In simulated 5-client federated training, this achieves a $72.4\%$ reduction in cumulative serialized model-state communication exchange ($0.80$~MB vs $2.88$~MB across 10 rounds; $8.15$~KB vs $29.5$~KB per transmission). Exploratory decision curve analysis demonstrates positive clinical net benefit over default strategies in the threshold range $p_t \in [0.09, 0.25]$. These results demonstrate that hybrid quantum architectures provide compact, parameter-efficient representations for clinical prognostication, achieving discrimination comparable to a larger classical baseline on the evaluated cohort while evaluating privacy and communication trade-offs in modular simulations.
\end{abstract}"""

# Replace the abstract in text
start_abs = text.find(r'\begin{abstract}')
end_abs = text.find(r'\end{abstract}')
if start_abs != -1 and end_abs != -1:
    text = text[:start_abs] + correct_abstract + text[end_abs + len(r'\end{abstract}'):]
    print("Abstract successfully updated.")
else:
    print("Error: abstract boundaries not found.")

# Let's verify Brier paragraph:
brier_target = r"""The uncalibrated models exhibit different raw Brier scores on the test cohort. The MLP obtains a score of $0.1621$, whereas the hybrid QNN obtains $0.1106$ (paired difference $-0.0516$, $p = 0.020$). This is an empirical result on the evaluated test partition. Although Pauli expectation values are bounded in $[-1, 1]$, the present experiment does not establish that this measurement range causes the observed difference. Controlled ablation studies would be required to isolate the effect of measurement scaling from network capacity and other architectural factors."""

# Let's verify Comm paragraph:
comm_target = r"""The hybrid QNN contains 957 trainable parameters, compared with 5,537 for the classical MLP, corresponding to an 82.7\% reduction in parameter count. In the simulated federated communication experiment involving five clients and ten rounds, the serialized model-state payload was 8.15~KB per transmission for the QNN and 29.5~KB for the MLP. Across the evaluated schedule, cumulative payload was approximately 0.80~MB and 2.88~MB, respectively, representing a 72.4\% reduction for the QNN. These figures quantify serialized model-state payload only; optimizer states, cryptographic shares, masking data, transport metadata, and other protocol overheads were excluded."""

with open('IEEE_Research_Paper_FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Saved updated IEEE_Research_Paper_FINAL.tex.")
