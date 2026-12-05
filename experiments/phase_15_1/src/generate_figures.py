"""
Standalone Publication Figure Generator for Phase 15.1.
Loads existing results CSVs and renders 5 high-resolution, publication-ready figures.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

figures_dir = "experiments/phase_15_1/figures"
results_dir = "experiments/phase_15_1/results"
os.makedirs(figures_dir, exist_ok=True)

# Load CSVs
round_df = pd.read_csv(os.path.join(results_dir, "round_metrics.csv"))
model_df = pd.read_csv(os.path.join(results_dir, "model_metrics.csv"))
partition_df = pd.read_csv(os.path.join(results_dir, "client_partitions.csv"))
comm_df = pd.read_csv(os.path.join(results_dir, "communication_metrics.csv"))

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

# 1. Training Loss Trajectory
plt.figure(figsize=(7, 4.5), dpi=300)
colors = {
    "FedQNN_NonPrivate": "#1f77b4",
    "FedQNN_DP_eps_8": "#2ca02c",
    "FedQNN_DP_eps_4": "#ff7f0e",
    "FedQNN_DP_eps_2": "#d62728",
    "FedQNN_DP_eps_1": "#9467bd"
}
labels = {
    "FedQNN_NonPrivate": "FedQNN Non-Private (ε = ∞)",
    "FedQNN_DP_eps_8": "FedQNN DP (ε = 8.0)",
    "FedQNN_DP_eps_4": "FedQNN DP (ε = 4.0)",
    "FedQNN_DP_eps_2": "FedQNN DP (ε = 2.0)",
    "FedQNN_DP_eps_1": "FedQNN DP (ε = 1.0)"
}
for exp_key in ["FedQNN_NonPrivate", "FedQNN_DP_eps_8", "FedQNN_DP_eps_4", "FedQNN_DP_eps_2", "FedQNN_DP_eps_1"]:
    sub_df = round_df[round_df["experiment"] == exp_key]
    if len(sub_df) > 0:
        plt.plot(sub_df["round"], sub_df["train_loss"], marker="o", color=colors[exp_key], label=labels[exp_key], linewidth=1.8)
plt.title("Federated Hybrid QNN: Training Loss Trajectory Across Rounds", fontsize=11, fontweight="bold")
plt.xlabel("Communication Round", fontsize=10)
plt.ylabel("BCE Training Loss", fontsize=10)
plt.xticks(range(1, 11))
plt.legend(frameon=True, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "federated_training_loss.png"))
plt.close()

# 2. Validation AUROC Trajectory
plt.figure(figsize=(7, 4.5), dpi=300)
for exp_key in ["FedQNN_NonPrivate", "FedQNN_DP_eps_8", "FedQNN_DP_eps_4", "FedQNN_DP_eps_2", "FedQNN_DP_eps_1"]:
    sub_df = round_df[round_df["experiment"] == exp_key]
    if len(sub_df) > 0:
        plt.plot(sub_df["round"], sub_df["val_auroc"], marker="s", color=colors[exp_key], label=labels[exp_key], linewidth=1.8)
plt.title("Federated Hybrid QNN: Validation AUROC Across Rounds (N_val = 234)", fontsize=11, fontweight="bold")
plt.xlabel("Communication Round", fontsize=10)
plt.ylabel("Validation AUROC", fontsize=10)
plt.xticks(range(1, 11))
plt.ylim(0.48, 0.65)
plt.legend(frameon=True, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "validation_auroc_by_round.png"))
plt.close()

# 3. Privacy-Utility Curve
plt.figure(figsize=(7, 4.5), dpi=300)
fed_secagg_rows = model_df[(model_df["model_group"] == "Federated_QNN") & (model_df["secagg_enabled"] == True)].sort_values("target_eps_num")
cent_qnn_rows = model_df[model_df["model_group"] == "Centralized_QNN"].sort_values("target_eps_num")
cent_mlp_rows = model_df[model_df["model_group"] == "Centralized_MLP"].sort_values("target_eps_num")

eps_labels = ["1.0", "2.0", "4.0", "8.0", "∞"]
x_positions = np.arange(len(eps_labels))

plt.plot(x_positions, fed_secagg_rows["test_auroc"], marker="o", color="#1f77b4", label="Integrated FedQNN + DP + SecAgg", linewidth=2.0)
plt.plot(x_positions, cent_qnn_rows["test_auroc"], marker="^", linestyle="--", color="#2ca02c", label="Centralized DP-QNN (Phase 14)", linewidth=1.8)
plt.plot(x_positions, cent_mlp_rows["test_auroc"], marker="d", linestyle=":", color="#d62728", label="Centralized DP-MLP (Phase 14)", linewidth=1.8)

plt.xticks(x_positions, eps_labels)
plt.title("Privacy-Utility Tradeoff: Test AUROC vs Target Epsilon", fontsize=11, fontweight="bold")
plt.xlabel("Target Privacy Budget ε (δ = 10⁻⁵)", fontsize=10)
plt.ylabel("Test AUROC (N_test = 241)", fontsize=10)
plt.ylim(0.52, 0.82)
plt.legend(frameon=True, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "privacy_utility_curve.png"))
plt.close()

# 4. Client Cohort Metrics
fig, ax1 = plt.subplots(figsize=(7, 4.5), dpi=300)
cids = partition_df["client_id"]
x = np.arange(len(cids))
width = 0.35

rects1 = ax1.bar(x - width/2, partition_df["num_encounters"], width, label="Encounters", color="#4c72b0")
rects2 = ax1.bar(x + width/2, partition_df["num_unique_patients"], width, label="Unique Patients", color="#55a868")
ax1.set_ylabel("Count", fontsize=10)
ax1.set_xticks(x)
ax1.set_xticklabels(cids, fontsize=10)
ax1.set_title("Simulated Client Partitions: Cohort Size & Mortality Prevalence", fontsize=11, fontweight="bold")

ax2 = ax1.twinx()
mort_pct = partition_df["mortality_rate"] * 100.0
ax2.plot(x, mort_pct, color="#c44e52", marker="o", linewidth=2.0, label="Mortality %")
ax2.set_ylabel("Mortality Prevalence (%)", color="#c44e52", fontsize=10)
ax2.tick_params(axis="y", labelcolor="#c44e52")
ax2.grid(False)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, fontsize=9)
fig.tight_layout()
plt.savefig(os.path.join(figures_dir, "client_metrics.png"))
plt.close()

# 5. Communication Overhead Comparison
plt.figure(figsize=(6, 4.2), dpi=300)
comm_summary = comm_df.groupby("secagg_status").agg(
    upload_kb=("upload_kb_per_client", "mean"),
    download_kb=("download_kb_per_client", "mean")
).reset_index()

bar_x = np.arange(len(comm_summary))
b_width = 0.35
plt.bar(bar_x - b_width/2, comm_summary["upload_kb"], b_width, label="Upload per Client / Round (KB)", color="#3470a3")
plt.bar(bar_x + b_width/2, comm_summary["download_kb"], b_width, label="Download per Client / Round (KB)", color="#7293cb")
plt.xticks(bar_x, comm_summary["secagg_status"], fontsize=10)
plt.ylabel("Payload Size (KB)", fontsize=10)
plt.title("Per-Client Communication Footprint: Plaintext vs SecAgg", fontsize=11, fontweight="bold")
plt.legend(frameon=True, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "communication_comparison.png"))
plt.close()

print("All 5 figures generated successfully!")
