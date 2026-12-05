"""
Publication Figure Generator for Phase 15.2:
Personalized Federated Hybrid Quantum-Classical Learning.
Generates 7 publication-quality figures (300 DPI) using exact Phase 15.2 experimental results:
- fig1_personalized_architecture.png
- fig2_global_vs_personalized_performance.png
- fig3_per_client_auroc_auprc.png
- fig4_client_heterogeneity_reduction.png
- fig5_privacy_utility_personalization.png
- fig6_adapter_training_curves.png
- fig7_parameter_communication_comparison.png
"""

import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines

# Plot styling configuration
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

OUTPUT_DIR = Path("experiments/phase_15_2/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("experiments/phase_15_2/results")


def generate_fig1_architecture():
    """Figure 1: Schematic of the Personalized Hybrid Quantum-Classical Federated Architecture."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.axis("off")

    # Colors
    c_backbone = "#E6F0FA"
    c_quantum = "#E8F5E9"
    c_adapter = "#FFF3E0"
    c_border_b = "#1976D2"
    c_border_q = "#388E3C"
    c_border_a = "#F57C00"

    # Title
    ax.text(0.5, 0.96, "Personalized Hybrid Quantum-Classical Federated Architecture",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#111827")
    ax.text(0.5, 0.91, "Shared Global Backbone (957 Params) + Client Personalization Adapter (305 Params)",
            ha="center", va="center", fontsize=10, style="italic", color="#4B5563")

    # Outer Box 1: Shared Backbone
    rect_bb = patches.FancyBboxPatch((0.04, 0.38), 0.58, 0.48, boxstyle="round,pad=0.02",
                                    facecolor=c_backbone, edgecolor=c_border_b, linewidth=1.5, linestyle="--")
    ax.add_patch(rect_bb)
    ax.text(0.33, 0.83, "Shared Federated Backbone (957 Parameters, SecAgg-Aggregated)",
            ha="center", va="center", fontsize=10, fontweight="bold", color=c_border_b)

    # Sub-boxes in backbone
    # 1. Classical Encoder
    rect_enc = patches.FancyBboxPatch((0.07, 0.44), 0.18, 0.32, boxstyle="round,pad=0.015",
                                     facecolor="#FFFFFF", edgecolor=c_border_b, linewidth=1.2)
    ax.add_patch(rect_enc)
    ax.text(0.16, 0.71, "Classical Encoder", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(0.16, 0.63, "Input: 41 Features\nLinear(41 -> 16)\nGroupNorm(2, 16)\nReLU\nLinear(16 -> 4)\nTanh",
            ha="center", va="center", fontsize=7.5, color="#374151")
    ax.text(0.16, 0.48, "772 Parameters", ha="center", va="center", fontsize=8, fontweight="bold", color="#1E40AF")

    # 2. Quantum Layer
    rect_q = patches.FancyBboxPatch((0.30, 0.44), 0.16, 0.32, boxstyle="round,pad=0.015",
                                   facecolor=c_quantum, edgecolor=c_border_q, linewidth=1.2)
    ax.add_patch(rect_q)
    ax.text(0.38, 0.71, "Parameterized\nQuantum Circuit", ha="center", va="center", fontsize=9, fontweight="bold", color="#1B5E20")
    ax.text(0.38, 0.59, "4 Qubits\nAngle Encoding\nDepth-2 Strongly\nEntangling Layers\nReadout: 4 Expect.",
            ha="center", va="center", fontsize=7.5, color="#1B5E20")
    ax.text(0.38, 0.48, "24 Parameters", ha="center", va="center", fontsize=8, fontweight="bold", color="#1B5E20")

    # 3. Global Head
    rect_gh = patches.FancyBboxPatch((0.50, 0.58), 0.10, 0.22, boxstyle="round,pad=0.015",
                                    facecolor="#FFFFFF", edgecolor="#6B7280", linewidth=1.0)
    ax.add_patch(rect_gh)
    ax.text(0.55, 0.75, "Global Head", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(0.55, 0.67, "Linear(8 -> 16)\nReLU + Dropout\nLinear(16 -> 1)", ha="center", va="center", fontsize=7)
    ax.text(0.55, 0.61, "161 Params", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#4B5563")

    # Latent connection indicator
    ax.annotate("", xy=(0.25, 0.60), xytext=(0.30, 0.60),
                arrowprops=dict(arrowstyle="<-", color="#1E40AF", lw=1.5))
    ax.annotate("", xy=(0.46, 0.69), xytext=(0.50, 0.69),
                arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.5))

    # Outer Box 2: Client Personalization Adapter
    rect_ad = patches.FancyBboxPatch((0.66, 0.20), 0.30, 0.66, boxstyle="round,pad=0.02",
                                    facecolor=c_adapter, edgecolor=c_border_a, linewidth=1.5)
    ax.add_patch(rect_ad)
    ax.text(0.81, 0.83, "Client Personalization Adapter\n(305 Params, Strictly Local)",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=c_border_a)

    # Sub-boxes in adapter
    # Bottleneck Residual
    rect_bot = patches.FancyBboxPatch((0.69, 0.49), 0.24, 0.27, boxstyle="round,pad=0.015",
                                     facecolor="#FFFFFF", edgecolor=c_border_a, linewidth=1.2)
    ax.add_patch(rect_bot)
    ax.text(0.81, 0.72, "Residual Bottleneck", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(0.81, 0.63, "Input: 8-dim Latent [enc, q]\nLinear(8 -> 8) + ReLU\nLinear(8 -> 8)\nResidual: z + h(z)",
            ha="center", va="center", fontsize=7.5, color="#374151")
    ax.text(0.81, 0.52, "144 Parameters", ha="center", va="center", fontsize=8, fontweight="bold", color=c_border_a)

    # Personalized Head
    rect_ph = patches.FancyBboxPatch((0.69, 0.24), 0.24, 0.22, boxstyle="round,pad=0.015",
                                    facecolor="#FFFFFF", edgecolor=c_border_a, linewidth=1.2)
    ax.add_patch(rect_ph)
    ax.text(0.81, 0.41, "Personalized Classifier", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(0.81, 0.33, "Linear(8 -> 16)\nReLU + Dropout(0.20)\nLinear(16 -> 1)", ha="center", va="center", fontsize=7.5)
    ax.text(0.81, 0.26, "161 Parameters", ha="center", va="center", fontsize=8, fontweight="bold", color=c_border_a)

    # Arrows connecting backbone latent to adapter
    ax.annotate("", xy=(0.69, 0.62), xytext=(0.46, 0.55),
                arrowprops=dict(arrowstyle="->", color=c_border_a, lw=2.0, connectionstyle="arc3,rad=-0.15"))
    ax.text(0.56, 0.50, "8-dim Latent Representation z", fontsize=8, fontweight="bold", color=c_border_a)

    # Privacy and Isolation Banners
    rect_iso = patches.FancyBboxPatch((0.04, 0.08), 0.92, 0.08, boxstyle="round,pad=0.01",
                                     facecolor="#FEF3C7", edgecolor="#D97706", linewidth=1.0)
    ax.add_patch(rect_iso)
    ax.text(0.50, 0.12, "Privacy & Isolation Guarantee: Adapter weights are updated locally via DP-SGD (C=1.0) and NEVER transmitted.\nOnly 957 backbone parameters undergo Secure Aggregation (t=3, n=5) over encrypted channels.",
            ha="center", va="center", fontsize=8, color="#78350F")

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig1_personalized_architecture.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"Generated {fig_path}")


def generate_fig2_performance():
    """Figure 2: Performance Comparison across Global, Personalized Adapter, and Full Personalization."""
    seed_file = RESULTS_DIR / "seed_level_results.csv"
    if not seed_file.exists():
        return
    df = pd.read_csv(seed_file)

    # Filter non-private models
    np_df = df[np.isinf(df["target_epsilon"]) | (df["target_epsilon"] >= 100)]
    models = ["Centralized_QNN", "Global_FedQNN", "FedQNN_Adapter", "FedQNN_FullPersonalized", "Global_FedMLP", "FedMLP_Adapter", "Local_Only_QNN"]
    labels = ["Centralized QNN", "Global FedQNN", "FedQNN-Adapter", "FedQNN-Full", "Global FedMLP", "FedMLP-Adapter", "Local-Only QNN"]

    aurocs = [np_df[np_df["model_family"] == m]["auroc"].to_numpy() for m in models]
    auprcs = [np_df[np_df["model_family"] == m]["auprc"].to_numpy() for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

    # AUROC Bar Chart with Error Bars (std)
    means_auroc = [np.mean(a) if len(a) > 0 else 0.0 for a in aurocs]
    stds_auroc = [np.std(a, ddof=1) if len(a) > 1 else 0.0 for a in aurocs]
    colors = ["#4A5568", "#2B6CB0", "#319795", "#38A169", "#D69E2E", "#DD6B20", "#E53E3E"]

    x = np.arange(len(models))
    bars1 = ax1.bar(x, means_auroc, yerr=stds_auroc, capsize=4, color=colors, alpha=0.85, edgecolor="#1A202C")
    ax1.set_ylabel("AUROC")
    ax1.set_title("(a) Discrimination: AUROC across Matched Seeds")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=35, ha="right")
    ax1.set_ylim([0.45, 0.85])
    ax1.axhline(0.50, color="gray", linestyle="--", alpha=0.6, label="Chance (0.50)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Add value annotations
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.015, f"{yval:.3f}", ha="center", va="bottom", fontsize=7.5)

    # AUPRC Bar Chart with Error Bars (std)
    means_auprc = [np.mean(a) if len(a) > 0 else 0.0 for a in auprcs]
    stds_auprc = [np.std(a, ddof=1) if len(a) > 1 else 0.0 for a in auprcs]
    bars2 = ax2.bar(x, means_auprc, yerr=stds_auprc, capsize=4, color=colors, alpha=0.85, edgecolor="#1A202C")
    ax2.set_ylabel("AUPRC")
    ax2.set_title("(b) Precision-Recall: AUPRC across Matched Seeds")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=35, ha="right")
    ax2.set_ylim([0.05, 0.50])
    ax2.axhline(28/241, color="red", linestyle="--", alpha=0.6, label=f"Prevalence ({28/241:.3f})")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right")

    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f"{yval:.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig2_global_vs_personalized_performance.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"Generated {fig_path}")


def generate_fig3_per_client():
    """Figure 3: Per-Client AUROC and AUPRC Across Hospital Sites."""
    client_file = RESULTS_DIR / "client_metrics.csv"
    if not client_file.exists():
        return
    df = pd.read_csv(client_file)

    # Filter non-private seed 42
    np_df = df[(np.isinf(df["target_epsilon"]) | (df["target_epsilon"] >= 100)) & (df["seed"] == 42)]
    clients = [f"client_{i}" for i in range(1, 6)]
    client_labels = [f"C1 (9.8%)\nN=245", f"C2 (3.5%)\nN=283", f"C3 (25.2%)\nN=155", f"C4 (7.7%)\nN=65", f"C5 (2.9%)\nN=384"]

    g_auroc = [np_df[(np_df["client_id"] == c) & (np_df["model_family"] == "Global_FedQNN")]["auroc"].values[0] for c in clients]
    a_auroc = [np_df[(np_df["client_id"] == c) & (np_df["model_family"] == "FedQNN_Adapter")]["auroc"].values[0] for c in clients]

    g_auprc = [np_df[(np_df["client_id"] == c) & (np_df["model_family"] == "Global_FedQNN")]["auprc"].values[0] for c in clients]
    a_auprc = [np_df[(np_df["client_id"] == c) & (np_df["model_family"] == "FedQNN_Adapter")]["auprc"].values[0] for c in clients]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    x = np.arange(len(clients))
    width = 0.35

    # AUROC
    ax1.bar(x - width/2, g_auroc, width, label="Global FedQNN", color="#2B6CB0", alpha=0.85, edgecolor="#1A202C")
    ax1.bar(x + width/2, a_auroc, width, label="FedQNN-Adapter", color="#319795", alpha=0.85, edgecolor="#1A202C")
    ax1.set_ylabel("AUROC")
    ax1.set_title("(a) Client-Specific AUROC (Heterogeneous Sites)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(client_labels)
    ax1.set_ylim([0.45, 0.85])
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right")

    # AUPRC
    ax2.bar(x - width/2, g_auprc, width, label="Global FedQNN", color="#2B6CB0", alpha=0.85, edgecolor="#1A202C")
    ax2.bar(x + width/2, a_auprc, width, label="FedQNN-Adapter", color="#319795", alpha=0.85, edgecolor="#1A202C")
    ax2.set_ylabel("AUPRC")
    ax2.set_title("(b) Client-Specific AUPRC (Heterogeneous Sites)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(client_labels)
    ax2.set_ylim([0.05, 0.50])
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig3_per_client_auroc_auprc.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"Generated {fig_path}")


def generate_fig4_heterogeneity_reduction():
    """Figure 4: Client Heterogeneity Reduction (Standard Deviation and Worst-Client Performance)."""
    client_file = RESULTS_DIR / "client_metrics.csv"
    if not client_file.exists():
        return
    df = pd.read_csv(client_file)

    # Compare Global vs FedQNN-Adapter across seeds
    summary_data = []
    for m in ["Global_FedQNN", "FedQNN_Adapter"]:
        sub = df[(df["model_family"] == m) & (np.isinf(df["target_epsilon"]) | (df["target_epsilon"] >= 100))]
        aurocs = sub["auroc"].to_numpy()
        briers = sub["brier_score"].to_numpy()
        summary_data.append({
            "model": "Global FedQNN" if m == "Global_FedQNN" else "FedQNN-Adapter",
            "auroc_std": np.std(aurocs, ddof=1),
            "worst_auroc": np.min(aurocs),
            "mean_auroc": np.mean(aurocs),
            "brier_std": np.std(briers, ddof=1)
        })

    sum_df = pd.DataFrame(summary_data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4), dpi=300)

    # Between-client AUROC Standard Deviation
    bars1 = ax1.bar(sum_df["model"], sum_df["auroc_std"], color=["#2B6CB0", "#319795"], alpha=0.85, width=0.45, edgecolor="#1A202C")
    ax1.set_ylabel("Between-Client AUROC Std. Dev.")
    ax1.set_title("(a) Inter-Client Performance Dispersion")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.001, f"{yval:.4f}", ha="center", va="bottom", fontsize=8.5)

    # Worst-Client AUROC
    bars2 = ax2.bar(sum_df["model"], sum_df["worst_auroc"], color=["#2B6CB0", "#319795"], alpha=0.85, width=0.45, edgecolor="#1A202C")
    ax2.set_ylabel("Worst-Client AUROC")
    ax2.set_title("(b) Worst-Site Robustness Floor")
    ax2.set_ylim([0.45, 0.75])
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.005, f"{yval:.3f}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig4_client_heterogeneity_reduction.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"Generated {fig_path}")


def generate_fig5_privacy_utility():
    """Figure 5: Privacy-Utility Tradeoff Curves (AUROC vs Epsilon)."""
    model_file = RESULTS_DIR / "model_metrics.csv"
    if not model_file.exists():
        return
    df = pd.read_csv(model_file)

    eps_order = [1.0, 2.0, 4.0, 8.0, 100.0]
    eps_labels = ["1.0", "2.0", "4.0", "8.0", r"$\infty$"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)

    # AUROC curve
    for m, label, color, marker in [
        ("Global_FedQNN", "Global FedQNN", "#2B6CB0", "o"),
        ("FedQNN_Adapter", "FedQNN-Adapter", "#319795", "s"),
        ("FedQNN_FullPersonalized", "FedQNN-Full", "#38A169", "^")
    ]:
        m_df = df[df["model_family"] == m]
        aurocs = []
        briers = []
        for e in [1.0, 2.0, 4.0, 8.0, float("inf")]:
            row = m_df[m_df["target_epsilon"] == e]
            if len(row) > 0:
                aurocs.append(row["auroc_mean"].values[0])
                briers.append(row["brier_score_mean"].values[0])
            else:
                aurocs.append(np.nan)
                briers.append(np.nan)

        x = np.arange(len(eps_order))
        ax1.plot(x, aurocs, label=label, color=color, marker=marker, linewidth=1.8, markersize=6)
        ax2.plot(x, briers, label=label, color=color, marker=marker, linewidth=1.8, markersize=6)

    ax1.set_xlabel(r"Target Privacy Bound $\epsilon$ ($\delta = 10^{-5}$)")
    ax1.set_ylabel("AUROC (Mean +/- SE across seeds)")
    ax1.set_title("(a) Privacy-Utility: AUROC vs Privacy Budget")
    ax1.set_xticks(np.arange(len(eps_order)))
    ax1.set_xticklabels(eps_labels)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right")

    ax2.set_xlabel(r"Target Privacy Bound $\epsilon$ ($\delta = 10^{-5}$)")
    ax2.set_ylabel("Raw Brier Score (Lower is Better)")
    ax2.set_title("(b) Calibration Error vs Privacy Budget")
    ax2.set_xticks(np.arange(len(eps_order)))
    ax2.set_xticklabels(eps_labels)
    ax2.axhline(0.102684, color="red", linestyle="--", alpha=0.6, label="Null Prevalence Baseline")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig5_privacy_utility_personalization.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"Generated {fig_path}")


def generate_fig6_adapter_ablations():
    """Figure 6: Personalization Ablations (Epochs and Bottleneck Dimension)."""
    abl_file = RESULTS_DIR / "ablation_results.csv"
    if not abl_file.exists():
        return
    df = pd.read_csv(abl_file)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)

    # 1. Adapter Epochs
    ep_df = df[df["ablation_type"] == "adapter_epochs"]
    if len(ep_df) > 0:
        ax1.plot(ep_df["parameter_value"], ep_df["auroc"], marker="o", color="#319795", linewidth=2.0, label="AUROC")
        ax1.set_xlabel("Local Adapter Training Epochs")
        ax1.set_ylabel("AUROC")
        ax1.set_title("(a) Performance vs Adapter Epochs")
        ax1.grid(True, linestyle=":", alpha=0.5)

    # 2. Bottleneck Dimension
    dim_df = df[df["ablation_type"] == "bottleneck_dimension"]
    if len(dim_df) > 0:
        ax2.bar([str(v) for v in dim_df["parameter_value"]], dim_df["auroc"], color="#319795", alpha=0.85, width=0.45, edgecolor="#1A202C")
        ax2.set_xlabel("Adapter Bottleneck Dimension")
        ax2.set_ylabel("AUROC")
        ax2.set_title("(b) Performance vs Bottleneck Capacity")
        ax2.set_ylim([0.45, 0.80])
        ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig6_adapter_training_curves.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"Generated {fig_path}")


def generate_fig7_parameter_communication():
    """Figure 7: Parameter and Communication Footprint Breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)

    # Parameter Breakdown
    labels = ["Encoder\n(772)", "Quantum\n(24)", "Global Head\n(161)", "Adapter Bottleneck\n(144)", "Personalized Head\n(161)"]
    sizes = [772, 24, 161, 144, 161]
    colors = ["#2B6CB0", "#38A169", "#4A5568", "#ED8936", "#DD6B20"]

    wedges, texts, autotexts = ax1.pie(
        sizes, labels=labels, autopct="%1.1f%%", startangle=140,
        colors=colors, textprops=dict(fontsize=8)
    )
    ax1.set_title("(a) Full Personalized Model (1,262 Parameters)")

    # Communication Payload Comparison (Per Round)
    comm_labels = ["Shared Backbone\n(Global FedQNN)", "Shared Backbone\n(FedQNN-Adapter)", "Client Adapter\n(Strictly Local)"]
    payloads = [3828, 3828, 0]  # Bytes
    colors_bar = ["#2B6CB0", "#319795", "#E53E3E"]

    bars = ax2.bar(comm_labels, payloads, color=colors_bar, alpha=0.85, width=0.45, edgecolor="#1A202C")
    ax2.set_ylabel("Communication Payload per Round (Bytes)")
    ax2.set_title("(b) Communication Footprint per Client")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.set_ylim([0, 4500])

    for bar in bars:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 100, f"{yval} B", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "fig7_parameter_communication_comparison.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"Generated {fig_path}")


def main():
    print("=== Generating Phase 15.2 Publication Figures ===")
    generate_fig1_architecture()
    generate_fig2_performance()
    generate_fig3_per_client()
    generate_fig4_heterogeneity_reduction()
    generate_fig5_privacy_utility()
    generate_fig6_adapter_ablations()
    generate_fig7_parameter_communication()
    print("=== Figure Generation Complete ===")


if __name__ == "__main__":
    main()
