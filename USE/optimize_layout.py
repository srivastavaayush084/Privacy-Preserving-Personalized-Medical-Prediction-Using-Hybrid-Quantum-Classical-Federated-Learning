import re

# 1. Update references.bib to remove redundant URL fields from published conference papers
with open('references.bib', 'r', encoding='utf-8') as f:
    bib = f.read()

# Remove url = {...} lines
bib_clean = re.sub(r'\s*url\s*=\s*\{[^}]+\},?', '', bib)
with open('references.bib', 'w', encoding='utf-8') as f:
    f.write(bib_clean)
print("Cleaned redundant URLs from references.bib.")

# 2. Update IEEE_Research_Paper_FINAL.tex
with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    tex = f.read()

# Streamline Section IX-A
old_disc = r"""Within differentiable architectures suitable for federated aggregation and per-sample differential privacy, the hybrid QNN achieves predictive discrimination comparable to a larger classical MLP with $82.7\%$ fewer parameters. The quantum circuit functions as an expressive, parameter-compact periodic projection layer. By evaluating Pauli-$Z$ and Pauli-$X$ expectations, the 4-qubit register maps 4 latent features into 8 non-linear observables using only 24 variational angles.

Regarding client personalization, local residual adapters were investigated across simulated non-IID client partitions. However, source-level statistical auditing established that small positive event counts in decentralized partitions (with several nodes containing $N_{\text{pos}} \le 2$) generate wide confidence intervals and uninformative point estimates. Personalization is therefore evaluated strictly as an architectural modular investigation, not as an empirically proven clinical efficacy gain."""

new_disc = r"""Within differentiable architectures suitable for federated aggregation and differential privacy, the hybrid QNN achieves predictive discrimination comparable to a larger classical MLP with $82.7\%$ fewer parameters. The quantum circuit functions as an expressive, parameter-compact periodic projection layer mapping 4 latent features into 8 non-linear observables via 24 variational angles. Furthermore, while client personalization adapters were investigated across simulated non-IID partitions, source-level empirical auditing established that small positive event counts ($N_{\text{pos}} \le 2$ on several nodes) generate wide confidence intervals and uninformative point estimates; personalization is therefore evaluated strictly as an architectural modular investigation rather than a demonstrated clinical performance gain."""

if old_disc in tex:
    tex = tex.replace(old_disc, new_disc)
    print("Streamlined Discussion.")
else:
    print("WARNING: old_disc not found.")

# Also let's check Limitations enumerate
old_lim = r"""\begin{enumerate}
    \item \textbf{Single-Cohort Scope:} Sourced from the eICU Demo; external validation on MIMIC-IV or full eICU remains future work.
    \item \textbf{Record vs. Patient DP:} Formal DP bounds apply per encounter ($|\mathcal{D} \Delta \mathcal{D}'| = 1$). While patient disjointness is preserved, multi-stay patients could weaken guarantees under lifetime definitions.
    \item \textbf{Simulated Cryptography:} Secure aggregation was evaluated algorithmically in simulation; WAN latency, packet drops, and TLS handshakes were not measured.
    \item \textbf{Modular vs. End-to-End Integration:} DP benchmarks were evaluated centrally to isolate privacy-utility trade-offs; distributed on-client DP-SGD across federated hospital nodes remains future work.
    \item \textbf{Statevector Simulation:} Quantum circuits were simulated using ideal statevector execution (PennyLane `\texttt{default.qubit}'); physical NISQ execution will face gate infidelities and decoherence.
    \item \textbf{Exploratory DCA:} DCA was evaluated retrospectively on test data; clinical deployment readiness or patient survival improvements cannot be inferred.
\end{enumerate}"""

new_lim = r"""\begin{enumerate}[itemsep=0.5pt,parsep=0pt,topsep=1pt]
    \item \textbf{Single-Cohort Scope:} Sourced from the eICU Demo; external validation on MIMIC-IV or full eICU remains future work.
    \item \textbf{Record vs. Patient DP:} Formal DP bounds apply per encounter ($|\mathcal{D} \Delta \mathcal{D}'| = 1$). While patient disjointness is preserved, multi-stay patients could weaken guarantees under lifetime definitions.
    \item \textbf{Simulated Cryptography:} Secure aggregation was evaluated algorithmically in simulation; WAN latency, packet drops, and TLS handshakes were not measured.
    \item \textbf{Modular vs. End-to-End Integration:} DP benchmarks were evaluated centrally to isolate privacy-utility trade-offs; distributed on-client DP-SGD across federated hospital nodes remains future work.
    \item \textbf{Statevector Simulation:} Quantum circuits were simulated using ideal statevector execution (PennyLane `\texttt{default.qubit}'); physical NISQ execution will face gate infidelities and decoherence.
    \item \textbf{Exploratory DCA:} DCA was evaluated retrospectively on test data; clinical deployment readiness or patient survival improvements cannot be inferred.
\end{enumerate}"""

if old_lim in tex:
    tex = tex.replace(old_lim, new_lim)
    print("Compacted Limitations list.")
else:
    print("WARNING: old_lim not found.")

with open('IEEE_Research_Paper_FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(tex)

print("Saved IEEE_Research_Paper_FINAL.tex.")
