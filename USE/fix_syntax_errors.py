lines = open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8').readlines()

lines[92] = r"""    \item \textbf{Rigorous Patient-Clustered Bootstrap Audit:} Through $2,000$ patient-clustered paired bootstrap replicates, we evaluate predictive discrimination between QNN and MLP baselines ($\Delta\text{AUROC} = +0.0491$, $p = 0.290$; $\Delta\text{AUPRC} = +0.0235$, $p = 0.624$); no statistically significant difference was detected, though non-significance does not establish mathematical equivalence or formal non-inferiority.
"""

lines[245] = r"""We clarify the relationship between experimental components: Table~\ref{tab:main_results} presents centralized DP-SGD benchmarks to isolate the fundamental privacy-utility Pareto frontier. In separate modular experiments, federated learning (\textsf{FedAvg}/\textsf{FedProx}) was simulated across $K=5$ nodes to measure communication payloads and convergence, local personalization adapters were evaluated across simulated client partitions without claiming prospective clinical effectiveness, and secure aggregation was evaluated as an independent cryptographic protocol. Fully integrated on-client federated DP with multi-round RDP composition across asynchronous hospital nodes remains an active area for systems engineering.
"""

with open('IEEE_Research_Paper_FINAL.tex', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("Updated lines 93 and 246.")

# Check all lines for unbalanced $
unbalanced = []
for i, l in enumerate(lines, 1):
    clean_l = l.replace(r'\$', '')
    if clean_l.count('$') % 2 != 0:
        unbalanced.append((i, l))

print(f"Total unbalanced lines: {len(unbalanced)}")
for i, l in unbalanced:
    print(f"L{i}: {repr(l)}")
