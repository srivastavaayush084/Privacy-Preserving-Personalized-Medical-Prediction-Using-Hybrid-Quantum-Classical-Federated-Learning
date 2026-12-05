import re

with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Update Preprocessing terminology (Item 3)
old_prep = r"Missing continuous values were imputed using median statistics fitted strictly on the training partition to prevent out-of-sample data leakage, followed by zero-mean unit-variance robust scaling."
new_prep = r"Missing continuous values were imputed using median statistics fitted strictly on the training partition to prevent out-of-sample data leakage, followed by zero-mean unit-variance standard scaling (z-score standardization via scikit-learn \texttt{StandardScaler} fitted strictly on the training partition)."

if old_prep in text:
    text = text.replace(old_prep, new_prep)
    print("1. Preprocessing terminology updated.")
else:
    print("WARNING: Preprocessing text not found exactly.")

# 2. Update Table III (Item 2)
# Improve font size, readability, and spacing
old_tab3 = r"""\begin{table}[!t]
\centering
\renewcommand{\arraystretch}{0.90}
\caption{Paired Patient-Clustered Bootstrap Comparison ($B=2,000$ Replicates) Between Non-Private QNN and MLP Models}
\label{tab:bootstrap}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrc}
\toprule
Metric & Point Diff ($\Delta$) & Bootstrap Mean & 95\% Percentile CI & Two-Sided $p$-Value \\
\midrule
\textbf{AUROC}           & $+0.0491$ & $+0.0494$ & $[-0.0409, +0.1393]$ & $p = 0.290$ (NS) \\
\textbf{AUPRC (APS)}     & $+0.0235$ & $+0.0244$ & $[-0.0843, +0.1256]$ & $p = 0.624$ (NS) \\
\textbf{AUPRC (Trapz)}   & $+0.0198$ & $+0.0207$ & $[-0.0812, +0.1215]$ & $p = 0.648$ (NS) \\
\textbf{Platt Brier}     & $+0.0015$ & $+0.0015$ & $[-0.0042, +0.0082]$ & $p = 0.629$ (NS) \\
\textbf{Raw Brier}       & $-0.0516$ & $-0.0519$ & $[-0.0933, -0.0087]$ & $p = 0.020$ (Sig) \\
\textbf{ECE (10-bin)}    & $+0.0276$ & $+0.0281$ & $[-0.0210, +0.0765]$ & $p = 0.252$ (NS) \\
\bottomrule
\end{tabular}%
}
\end{table}"""

new_tab3 = r"""\begin{table}[!t]
\centering
\renewcommand{\arraystretch}{0.95}
\caption{Paired Patient-Clustered Bootstrap Comparison ($B=2,000$ Replicates) Between Non-Private QNN and MLP Models}
\label{tab:bootstrap}
\setlength{\tabcolsep}{3.0pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrc}
\toprule
Metric & Point $\Delta$ & Boot. Mean & 95\% Percentile CI & Two-Sided $p$-Value \\
\midrule
\textbf{AUROC}           & $+0.0491$ & $+0.0494$ & $[-0.0409, +0.1393]$ & $p = 0.290$ (NS) \\
\textbf{AUPRC (APS)}     & $+0.0235$ & $+0.0244$ & $[-0.0843, +0.1256]$ & $p = 0.624$ (NS) \\
\textbf{AUPRC (Trapz)}   & $+0.0198$ & $+0.0207$ & $[-0.0812, +0.1215]$ & $p = 0.648$ (NS) \\
\textbf{Platt Brier}     & $+0.0015$ & $+0.0015$ & $[-0.0042, +0.0082]$ & $p = 0.629$ (NS) \\
\textbf{Raw Brier}       & $-0.0516$ & $-0.0519$ & $[-0.0933, -0.0087]$ & $p = 0.020$ (Sig) \\
\textbf{ECE (10-bin)}    & $+0.0276$ & $+0.0281$ & $[-0.0210, +0.0765]$ & $p = 0.252$ (NS) \\
\bottomrule
\end{tabular}%
}
\end{table}"""

if old_tab3 in text:
    text = text.replace(old_tab3, new_tab3)
    print("2. Table III updated.")
else:
    print("WARNING: Table III not found exactly.")

# 3. Update Calibration Paragraph & Page Break (Item 1)
# Reformat the two stages from enumerate to inline items to eliminate the awkward split across pages
old_calib = r"""\section{Calibration and Decision Curve Analysis}
\subsection{Two-Stage Calibration Protocol}
Clinical risk scores must output well-calibrated posterior probabilities and demonstrated clinical usefulness to support triage decisions~\cite{steyerberg2010assessing,vancalster2016calibration}. We implemented a strict two-stage calibration protocol:
\begin{enumerate}
    \item \textbf{Validation-Split Fitting:} Platt scaling parameters~\cite{platt1999probabilistic} were fitted via logistic regression strictly on the independent validation split ($N=234, 24\text{ deaths}$), yielding slope $a_{\text{val}} = \mathbf{0.4415}$ and intercept $b_{\text{val}} = \mathbf{-0.0924}$ for QNN.
    \item \textbf{Out-of-Sample Application:} The fitted coefficients were frozen and applied out-of-sample to test logits: $\hat{p}_{\text{test}} = \sigma(0.4415 \cdot z_{\text{test}} - 0.0924)$.
\end{enumerate}

\begin{figure}[!b]
\centering
\includegraphics[width=0.68\columnwidth,height=1.06in,keepaspectratio]{figures/fig5_reliability_curves.png}
\caption{Reliability calibration curves on the test cohort comparing uncalibrated and validation Platt-scaled predictions against training and test prevalence baselines.}
\label{fig:calibration}
\end{figure}

Fig.~\ref{fig:calibration} displays the resulting reliability diagrams. Both calibrated models strictly outperform the training prevalence baseline (Brier: $0.1041$) and the oracle retrospective test prevalence baseline (Brier: $0.1027$), achieving Platt Brier scores of $0.0980$ (QNN) and $0.0964$ (MLP) with reduced expected calibration error (ECE)~\cite{guo2017calibration}.

To evaluate out-of-sample calibration quality, a descriptive Cox calibration regression was fitted on test predictions, yielding calibration intercept $\alpha_{\text{test}} = 0.1081$ (ideal: $0$) and slope $\beta_{\text{test}} = \mathbf{1.7096}$ (ideal: $1$). We emphasize that $\beta_{\text{test}} = 1.7096$ is an out-of-sample descriptive evaluation diagnostic, completely distinct from the validation transformation parameter $a_{\text{val}} = 0.4415$."""

new_calib = r"""\section{Calibration and Decision Curve Analysis}
\subsection{Two-Stage Calibration Protocol}
Clinical risk scores must output well-calibrated posterior probabilities and demonstrated clinical usefulness to support triage decisions~\cite{steyerberg2010assessing,vancalster2016calibration}. We implemented a strict two-stage calibration protocol: (1)~\textbf{Validation-Split Fitting:} Platt scaling parameters~\cite{platt1999probabilistic} were fitted via logistic regression strictly on the independent validation split ($N=234, 24\text{ deaths}$), yielding slope $a_{\text{val}} = \mathbf{0.4415}$ and intercept $b_{\text{val}} = \mathbf{-0.0924}$ for QNN; (2)~\textbf{Out-of-Sample Application:} The fitted transformation parameters were frozen and applied out-of-sample to test logits: $\hat{p}_{\text{test}} = \sigma(0.4415 \cdot z_{\text{test}} - 0.0924)$.

Fig.~\ref{fig:calibration} displays the resulting reliability diagrams. Both calibrated models outperform the training prevalence baseline ($0.1041$) and the oracle retrospective test prevalence baseline ($0.1027$), achieving Platt Brier scores of $0.0980$ (QNN) and $0.0964$ (MLP) with reduced expected calibration error (ECE)~\cite{guo2017calibration}.

To evaluate out-of-sample calibration quality, a descriptive Cox calibration regression was fitted on test predictions, yielding calibration intercept $\alpha_{\text{test}} = 0.1081$ (ideal: $0$) and slope $\beta_{\text{test}} = \mathbf{1.7096}$ (ideal: $1$). We emphasize that $\beta_{\text{test}} = 1.7096$ is an out-of-sample descriptive evaluation diagnostic, completely distinct from the validation transformation parameter $a_{\text{val}} = 0.4415$.

\begin{figure}[!b]
\centering
\includegraphics[width=0.68\columnwidth,height=1.06in,keepaspectratio]{figures/fig5_reliability_curves.png}
\caption{Reliability calibration curves on the test cohort comparing uncalibrated and validation Platt-scaled predictions against training and test prevalence baselines.}
\label{fig:calibration}
\end{figure}"""

if old_calib in text:
    text = text.replace(old_calib, new_calib)
    print("3. Calibration section & page break updated.")
else:
    print("WARNING: Calibration section not found exactly.")

# 4. Update Table IV (Item 2)
old_tab4 = r"""\begin{table}[!t]
\centering
\renewcommand{\arraystretch}{0.90}
\caption{Decision Curve Analysis: Net Benefit Comparison Across Threshold Probabilities $p_t$}
\label{tab:dca}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{crrrrr}
\toprule
Threshold ($p_t$) & Treat-None & Treat-All & Calibrated QNN & Calibrated MLP & Highest Net Benefit \\
\midrule
$0.05$ & $0.0000$ & $+0.0697$ & $+0.0697$ & $+0.0697$ & 3-Way Tie \\
$0.08$ & $0.0000$ & $+0.0393$ & $+0.0393$ & $+0.0390$ & QNN = Treat-All \\
$0.09$ & $0.0000$ & $+0.0288$ & \textbf{+0.0551} & $+0.0392$ & \textbf{Calibrated QNN} \\
$0.10$ & $0.0000$ & $+0.0180$ & \textbf{+0.0456} & $+0.0337$ & \textbf{Calibrated QNN} \\
$0.12$ & $0.0000$ & $-0.0043$ & \textbf{+0.0285} & $+0.0283$ & \textbf{Calibrated QNN} \\
$0.15$ & $0.0000$ & $-0.0398$ & $+0.0139$ & \textbf{+0.0222} & \textbf{Calibrated MLP} \\
$0.20$ & $0.0000$ & $-0.1048$ & $+0.0114$ & \textbf{+0.0207} & \textbf{Calibrated MLP} \\
$0.25$ & $0.0000$ & $-0.1784$ & $+0.0069$ & \textbf{+0.0111} & \textbf{Calibrated MLP} \\
$0.30$ & $0.0000$ & $-0.2626$ & $0.0000$ & $0.0000$ & QNN = MLP = Treat-None \\
\bottomrule
\end{tabular}%
}
\end{table}"""

new_tab4 = r"""\begin{table}[!t]
\centering
\renewcommand{\arraystretch}{0.95}
\caption{Decision Curve Analysis: Net Benefit Comparison Across Threshold Probabilities $p_t$}
\label{tab:dca}
\setlength{\tabcolsep}{3.0pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{crrrrc}
\toprule
Threshold $p_t$ & Treat-None & Treat-All & Cal. QNN & Cal. MLP & Favored Strategy \\
\midrule
$0.05$ & $0.0000$ & $+0.0697$ & $+0.0697$ & $+0.0697$ & 3-Way Tie \\
$0.08$ & $0.0000$ & $+0.0393$ & $+0.0393$ & $+0.0390$ & QNN = Treat-All \\
$0.09$ & $0.0000$ & $+0.0288$ & \textbf{+0.0551} & $+0.0392$ & \textbf{Calibrated QNN} \\
$0.10$ & $0.0000$ & $+0.0180$ & \textbf{+0.0456} & $+0.0337$ & \textbf{Calibrated QNN} \\
$0.12$ & $0.0000$ & $-0.0043$ & \textbf{+0.0285} & $+0.0283$ & \textbf{Calibrated QNN} \\
$0.15$ & $0.0000$ & $-0.0398$ & $+0.0139$ & \textbf{+0.0222} & \textbf{Calibrated MLP} \\
$0.20$ & $0.0000$ & $-0.1048$ & $+0.0114$ & \textbf{+0.0207} & \textbf{Calibrated MLP} \\
$0.25$ & $0.0000$ & $-0.1784$ & $+0.0069$ & \textbf{+0.0111} & \textbf{Calibrated MLP} \\
$0.30$ & $0.0000$ & $-0.2626$ & $0.0000$ & $0.0000$ & QNN = MLP = Treat-None \\
\bottomrule
\end{tabular}%
}
\end{table}"""

if old_tab4 in text:
    text = text.replace(old_tab4, new_tab4)
    print("4. Table IV updated.")
else:
    print("WARNING: Table IV not found exactly.")

# 5. Clarify personalization in Discussion (Item 4)
old_disc = r"""Within differentiable architectures suitable for federated aggregation and per-sample differential privacy, the hybrid QNN achieves predictive discrimination comparable to a larger classical MLP with $82.7\%$ fewer parameters. The quantum circuit functions as an expressive, parameter-compact periodic projection layer. By evaluating Pauli-$Z$ and Pauli-$X$ expectations, the 4-qubit register maps 4 latent features into 8 non-linear observables using only 24 variational angles."""

new_disc = r"""Within differentiable architectures suitable for federated aggregation and per-sample differential privacy, the hybrid QNN achieves predictive discrimination comparable to a larger classical MLP with $82.7\%$ fewer parameters. The quantum circuit functions as an expressive, parameter-compact periodic projection layer. By evaluating Pauli-$Z$ and Pauli-$X$ expectations, the 4-qubit register maps 4 latent features into 8 non-linear observables using only 24 variational angles.

Regarding client personalization, local residual adapters were investigated across simulated non-IID client partitions. However, source-level statistical auditing established that small positive event counts in decentralized partitions (with several nodes containing $N_{\text{pos}} \le 2$) generate wide confidence intervals and uninformative point estimates. Personalization is therefore evaluated strictly as an architectural modular investigation, not as an empirically proven clinical efficacy gain."""

if old_disc in text:
    text = text.replace(old_disc, new_disc)
    print("5. Discussion on personalization added.")
else:
    print("WARNING: Discussion text not found exactly.")

with open('IEEE_Research_Paper_FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Saved IEEE_Research_Paper_FINAL.tex.")
