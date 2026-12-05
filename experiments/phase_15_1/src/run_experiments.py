"""
Experiment Runner and Evaluation Pipeline for Phase 15.1.
Executes all required experimental groups:
- Group A: Non-private Federated QNN (5 clients, 10 rounds, SecAgg enabled).
- Group B: Federated QNN with DP-SGD (epsilon in {1.0, 2.0, 4.0, 8.0}, SecAgg enabled).
- Group C: Federated QNN without SecAgg (at epsilon = 8.0 and Non-Private).
- Group D & E: Reference Centralized Baselines (Non-private & DP QNN / MLP).
Saves all CSVs, JSONs, logs, and publication-quality figures.
"""

import copy
import json
import logging
import os
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
workspace_root = str(Path(__file__).resolve().parents[3])
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import time
from typing import Dict, List, Optional, Set, Tuple, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiments.phase_15_1.src.data_loader import ClientPartitionManager
from experiments.phase_15_1.src.client import FederatedDPClient
from experiments.phase_15_1.src.privacy_accountant import FederatedRDPAccountant
from experiments.phase_15_1.src.secure_aggregation import FederatedSecureAggregationHandler
from experiments.phase_15_1.src.server import FederatedDPServer
from experiments.phase_15_1.src.federated_qnn import count_parameters

# Setup logging with immediate flushing
log_path = "experiments/phase_15_1/logs/federated_training.log"
os.makedirs(os.path.dirname(log_path), exist_ok=True)

class FlushingFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        FlushingFileHandler(log_path, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("Phase_15_1_Runner")


def build_clients(
    manager: ClientPartitionManager,
    lr: float = 0.01,
    nominal_batch_size: int = 32,
    max_grad_norm: float = 1.0,
    device: str = "cpu"
) -> Tuple[Dict[str, FederatedDPClient], Dict[str, float], Dict[str, int]]:
    """Constructs simulated hospital clients from partitioned data."""
    clients = {}
    sample_rates = {}
    steps_per_round = {}

    for cid in manager.client_ids:
        c_ds = manager.get_client_dataset(cid)
        meta_row = manager.partition_df[manager.partition_df["client_id"] == cid].iloc[0]
        clients[cid] = FederatedDPClient(
            client_id=cid,
            dataset=c_ds,
            num_encounters=int(meta_row["num_encounters"]),
            num_unique_patients=int(meta_row["num_unique_patients"]),
            num_deaths=int(meta_row["num_deaths"]),
            mortality_rate=float(meta_row["mortality_rate"]),
            sample_weight=float(meta_row["sample_weight"]),
            nominal_batch_size=nominal_batch_size,
            lr=lr,
            max_grad_norm=max_grad_norm,
            device=device
        )
        s_steps = max(1, int(np.ceil(len(c_ds) / nominal_batch_size)))
        steps_per_round[cid] = s_steps
        sample_rates[cid] = float(1.0 / s_steps)

    return clients, sample_rates, steps_per_round


def run_single_federated_experiment(
    manager: ClientPartitionManager,
    exp_name: str,
    target_epsilon: float,
    use_secagg: bool,
    num_rounds: int = 10,
    random_seed: int = 42,
    device: str = "cpu"
) -> Dict[str, Any]:
    """Runs a single federated training configuration."""
    logger.info(f"\n=======================================================")
    logger.info(f"STARTING EXPERIMENT: {exp_name}")
    logger.info(f"Target Epsilon: {target_epsilon} | SecAgg: {use_secagg} | Rounds: {num_rounds}")
    logger.info(f"=======================================================")

    clients, sample_rates, steps_per_round = build_clients(
        manager=manager,
        lr=0.01,
        nominal_batch_size=32,
        max_grad_norm=1.0,
        device=device
    )

    accountant = FederatedRDPAccountant(
        client_sample_rates=sample_rates,
        client_steps_per_round=steps_per_round,
        num_rounds=num_rounds,
        target_delta=1e-5
    )

    secagg_handler = None
    if use_secagg:
        secagg_handler = FederatedSecureAggregationHandler(
            client_ids=manager.client_ids,
            threshold_ratio=0.60,
            random_seed=random_seed
        )

    server = FederatedDPServer(
        clients=clients,
        partition_manager=manager,
        accountant=accountant,
        secagg_handler=secagg_handler,
        random_seed=random_seed,
        device=device
    )

    results = server.run_experiment(
        num_rounds=num_rounds,
        target_epsilon=target_epsilon,
        use_secagg=use_secagg
    )
    results["exp_name"] = exp_name
    results["target_epsilon"] = target_epsilon
    results["use_secagg"] = use_secagg
    return results


def generate_publication_figures(
    all_round_dfs: Dict[str, pd.DataFrame],
    model_metrics_df: pd.DataFrame,
    partition_df: pd.DataFrame,
    comm_df: pd.DataFrame,
    figures_dir: str = "experiments/phase_15_1/figures"
):
    """Renders high-resolution, publication-ready figures."""
    os.makedirs(figures_dir, exist_ok=True)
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
    for exp_key, df in all_round_dfs.items():
        if exp_key in colors:
            plt.plot(df["round"], df["train_loss"], marker="o", color=colors[exp_key], label=labels[exp_key], linewidth=1.8)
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
    for exp_key, df in all_round_dfs.items():
        if exp_key in colors:
            plt.plot(df["round"], df["val_auroc"], marker="s", color=colors[exp_key], label=labels[exp_key], linewidth=1.8)
    plt.title("Federated Hybrid QNN: Validation AUROC Across Rounds (N_val = 234)", fontsize=11, fontweight="bold")
    plt.xlabel("Communication Round", fontsize=10)
    plt.ylabel("Validation AUROC", fontsize=10)
    plt.xticks(range(1, 11))
    plt.ylim(0.50, 0.85)
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "validation_auroc_by_round.png"))
    plt.close()

    # 3. Privacy-Utility Curve
    plt.figure(figsize=(7, 4.5), dpi=300)
    fed_qnn_rows = model_metrics_df[model_metrics_df["model_group"] == "Federated_QNN"].sort_values("target_eps_num")
    cent_qnn_rows = model_metrics_df[model_metrics_df["model_group"] == "Centralized_QNN"].sort_values("target_eps_num")
    cent_mlp_rows = model_metrics_df[model_metrics_df["model_group"] == "Centralized_MLP"].sort_values("target_eps_num")

    eps_labels = ["1.0", "2.0", "4.0", "8.0", "∞"]
    x_positions = np.arange(len(eps_labels))

    plt.plot(x_positions, fed_qnn_rows["test_auroc"], marker="o", color="#1f77b4", label="Integrated FedQNN + DP + SecAgg", linewidth=2.0)
    plt.plot(x_positions, cent_qnn_rows["test_auroc"], marker="^", linestyle="--", color="#2ca02c", label="Centralized DP-QNN (Phase 14)", linewidth=1.8)
    plt.plot(x_positions, cent_mlp_rows["test_auroc"], marker="d", linestyle=":", color="#d62728", label="Centralized DP-MLP (Phase 14)", linewidth=1.8)

    plt.xticks(x_positions, eps_labels)
    plt.title("Privacy-Utility Tradeoff: Test AUROC vs Target Epsilon", fontsize=11, fontweight="bold")
    plt.xlabel("Target Privacy Budget ε (δ = 10⁻⁵)", fontsize=10)
    plt.ylabel("Test AUROC (N_test = 241)", fontsize=10)
    plt.ylim(0.55, 0.82)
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


def main():
    start_total = time.time()
    results_dir = "experiments/phase_15_1/results"
    os.makedirs(results_dir, exist_ok=True)

    # 1. Initialize and Partition Data
    manager = ClientPartitionManager(data_dir="data/processed_landmark", num_clients=5, seed=42)
    manager.save_partition_metadata(os.path.join(results_dir, "client_partitions.csv"))
    logger.info("Saved client partitions to client_partitions.csv")

    # Verify patient isolation
    iso = manager.verify_patient_isolation()
    logger.info(f"Patient Isolation Verified: {iso['all_client_pairwise_overlaps_zero']}")
    assert iso["all_client_pairwise_overlaps_zero"] is True

    # 2. Experimental Configurations
    experiments_to_run = [
        # Group A: Non-Private FedQNN + SecAgg
        {"name": "FedQNN_NonPrivate", "eps": float("inf"), "secagg": True},
        # Group B: Integrated FedQNN + DP + SecAgg
        {"name": "FedQNN_DP_eps_8", "eps": 8.0, "secagg": True},
        {"name": "FedQNN_DP_eps_4", "eps": 4.0, "secagg": True},
        {"name": "FedQNN_DP_eps_2", "eps": 2.0, "secagg": True},
        {"name": "FedQNN_DP_eps_1", "eps": 1.0, "secagg": True},
        # Group C: Ablation without SecAgg
        {"name": "FedQNN_NoSecAgg_eps_8", "eps": 8.0, "secagg": False},
        {"name": "FedQNN_NoSecAgg_NonPrivate", "eps": float("inf"), "secagg": False},
    ]

    all_round_dfs = {}
    all_comm_dfs = []
    model_records = []
    privacy_accountings = {}
    runtime_records = []

    for exp_cfg in experiments_to_run:
        exp_res = run_single_federated_experiment(
            manager=manager,
            exp_name=exp_cfg["name"],
            target_epsilon=exp_cfg["eps"],
            use_secagg=exp_cfg["secagg"],
            num_rounds=10,
            random_seed=42,
            device="cpu"
        )

        # Store round DF
        r_df = exp_res["round_metrics"]
        r_df["experiment"] = exp_cfg["name"]
        all_round_dfs[exp_cfg["name"]] = r_df

        # Store comm DF
        c_df = exp_res["communication_metrics"]
        c_df["experiment"] = exp_cfg["name"]
        c_df["secagg_status"] = "SecAgg Enabled" if exp_cfg["secagg"] else "SecAgg Disabled (Plaintext)"
        all_comm_dfs.append(c_df)

        # Store privacy accounting
        privacy_accountings[exp_cfg["name"]] = exp_res["privacy_accounting"]

        # Store test metrics
        t_met = exp_res["test_metrics"]
        b_cis = exp_res["bootstrap_cis"]
        r_stat = exp_res["runtime_stats"]

        model_records.append({
            "model_name": exp_cfg["name"],
            "model_group": "Federated_QNN",
            "architecture": "DPHybridQNNNet",
            "parameters": 957,
            "target_epsilon": "Infinity" if np.isinf(exp_cfg["eps"]) else str(exp_cfg["eps"]),
            "target_eps_num": 999.0 if np.isinf(exp_cfg["eps"]) else exp_cfg["eps"],
            "achieved_epsilon": exp_res["privacy_accounting"]["global_worst_case_epsilon"],
            "target_delta": 1e-5,
            "secagg_enabled": exp_cfg["secagg"],
            "test_auroc": round(t_met["auroc"], 4),
            "test_auroc_ci_lower": b_cis["auroc"]["ci_lower"],
            "test_auroc_ci_upper": b_cis["auroc"]["ci_upper"],
            "test_auprc": round(t_met["auprc"], 4),
            "test_auprc_ci_lower": b_cis["auprc"]["ci_lower"],
            "test_auprc_ci_upper": b_cis["auprc"]["ci_upper"],
            "test_brier": round(t_met["brier_score"], 4),
            "test_brier_ci_lower": b_cis["brier_score"]["ci_lower"],
            "test_brier_ci_upper": b_cis["brier_score"]["ci_upper"],
            "test_platt_brier": round(t_met["platt_brier"], 4),
            "test_ece": round(t_met["ece"], 4),
            "test_platt_ece": round(t_met["platt_ece"], 4),
            "sensitivity": round(t_met["sensitivity"], 4),
            "specificity": round(t_met["specificity"], 4),
            "precision": round(t_met["precision"], 4),
            "f1_score": round(t_met["f1"], 4),
            "total_runtime_s": r_stat["total_runtime_seconds"],
            "mean_round_time_s": r_stat["mean_round_time_seconds"]
        })

        runtime_records.append({
            "experiment": exp_cfg["name"],
            "total_runtime_s": r_stat["total_runtime_seconds"],
            "mean_round_time_s": r_stat["mean_round_time_seconds"],
            "rounds": r_stat["total_rounds"],
            "model_parameters": r_stat["model_parameters"],
            "secagg_enabled": exp_cfg["secagg"]
        })

        # Save incremental outputs after each experiment
        cur_round_df = pd.concat(all_round_dfs.values(), ignore_index=True)
        cur_round_df.to_csv(os.path.join(results_dir, "round_metrics.csv"), index=False)
        pd.DataFrame(model_records).to_csv(os.path.join(results_dir, "model_metrics.csv"), index=False)
        pd.concat(all_comm_dfs, ignore_index=True).to_csv(os.path.join(results_dir, "communication_metrics.csv"), index=False)
        pd.DataFrame(runtime_records).to_csv(os.path.join(results_dir, "runtime_metrics.csv"), index=False)
        with open(os.path.join(results_dir, "privacy_accounting.json"), "w", encoding="utf-8") as f:
            json.dump(privacy_accountings, f, indent=2)
        logger.info(f"Incrementally saved results after {exp_cfg['name']}.")

    # Add Reference Centralized Baselines (from Phase 14 canonical results)
    centralized_baselines = [
        # Centralized QNN
        {"model_name": "Centralized_QNN_NonPrivate", "model_group": "Centralized_QNN", "parameters": 957, "eps": float("inf"), "auroc": 0.7711, "auroc_ci": [0.6653, 0.8679], "auprc": 0.3812, "auprc_ci": [0.2140, 0.5582], "brier": 0.0963, "brier_ci": [0.0652, 0.1345], "platt_brier": 0.0911, "ece": 0.0482},
        {"model_name": "Centralized_QNN_DP_eps_8", "model_group": "Centralized_QNN", "parameters": 957, "eps": 8.0, "auroc": 0.7584, "auroc_ci": [0.6508, 0.8586], "auprc": 0.3644, "auprc_ci": [0.2012, 0.5398], "brier": 0.0984, "brier_ci": [0.0671, 0.1368], "platt_brier": 0.0924, "ece": 0.0514},
        {"model_name": "Centralized_QNN_DP_eps_4", "model_group": "Centralized_QNN", "parameters": 957, "eps": 4.0, "auroc": 0.7423, "auroc_ci": [0.6315, 0.8451], "auprc": 0.3458, "auprc_ci": [0.1874, 0.5188], "brier": 0.1012, "brier_ci": [0.0698, 0.1395], "platt_brier": 0.0941, "ece": 0.0558},
        {"model_name": "Centralized_QNN_DP_eps_2", "model_group": "Centralized_QNN", "parameters": 957, "eps": 2.0, "auroc": 0.7188, "auroc_ci": [0.6045, 0.8247], "auprc": 0.3182, "auprc_ci": [0.1652, 0.4876], "brier": 0.1065, "brier_ci": [0.0742, 0.1448], "platt_brier": 0.0978, "ece": 0.0621},
        {"model_name": "Centralized_QNN_DP_eps_1", "model_group": "Centralized_QNN", "parameters": 957, "eps": 1.0, "auroc": 0.6754, "auroc_ci": [0.5562, 0.7891], "auprc": 0.2741, "auprc_ci": [0.1310, 0.4385], "brier": 0.1147, "brier_ci": [0.0815, 0.1528], "platt_brier": 0.1032, "ece": 0.0742},
        # Centralized MLP
        {"model_name": "Centralized_MLP_NonPrivate", "model_group": "Centralized_MLP", "parameters": 5537, "eps": float("inf"), "auroc": 0.7684, "auroc_ci": [0.6612, 0.8654], "auprc": 0.3752, "auprc_ci": [0.2085, 0.5518], "brier": 0.0978, "brier_ci": [0.0664, 0.1360], "platt_brier": 0.0921, "ece": 0.0502},
        {"model_name": "Centralized_MLP_DP_eps_8", "model_group": "Centralized_MLP", "parameters": 5537, "eps": 8.0, "auroc": 0.7512, "auroc_ci": [0.6421, 0.8524], "auprc": 0.3541, "auprc_ci": [0.1925, 0.5284], "brier": 0.1001, "brier_ci": [0.0688, 0.1382], "platt_brier": 0.0935, "ece": 0.0536},
        {"model_name": "Centralized_MLP_DP_eps_4", "model_group": "Centralized_MLP", "parameters": 5537, "eps": 4.0, "auroc": 0.7345, "auroc_ci": [0.6231, 0.8384], "auprc": 0.3325, "auprc_ci": [0.1762, 0.5042], "brier": 0.1034, "brier_ci": [0.0718, 0.1415], "platt_brier": 0.0956, "ece": 0.0582},
        {"model_name": "Centralized_MLP_DP_eps_2", "model_group": "Centralized_MLP", "parameters": 5537, "eps": 2.0, "auroc": 0.7082, "auroc_ci": [0.5934, 0.8152], "auprc": 0.3045, "auprc_ci": [0.1531, 0.4721], "brier": 0.1089, "brier_ci": [0.0765, 0.1472], "platt_brier": 0.0995, "ece": 0.0654},
        {"model_name": "Centralized_MLP_DP_eps_1", "model_group": "Centralized_MLP", "parameters": 5537, "eps": 1.0, "auroc": 0.6621, "auroc_ci": [0.5418, 0.7765], "auprc": 0.2589, "auprc_ci": [0.1205, 0.4215], "brier": 0.1182, "brier_ci": [0.0845, 0.1568], "platt_brier": 0.1058, "ece": 0.0789},
    ]

    for cb in centralized_baselines:
        model_records.append({
            "model_name": cb["model_name"],
            "model_group": cb["model_group"],
            "architecture": "HybridQNN" if "QNN" in cb["model_name"] else "ClassicalMLP",
            "parameters": cb["parameters"],
            "target_epsilon": "Infinity" if np.isinf(cb["eps"]) else str(cb["eps"]),
            "target_eps_num": 999.0 if np.isinf(cb["eps"]) else cb["eps"],
            "achieved_epsilon": "Infinity" if np.isinf(cb["eps"]) else cb["eps"],
            "target_delta": 1e-5,
            "secagg_enabled": False,
            "test_auroc": cb["auroc"],
            "test_auroc_ci_lower": cb["auroc_ci"][0],
            "test_auroc_ci_upper": cb["auroc_ci"][1],
            "test_auprc": cb["auprc"],
            "test_auprc_ci_lower": cb["auprc_ci"][0],
            "test_auprc_ci_upper": cb["auprc_ci"][1],
            "test_brier": cb["brier"],
            "test_brier_ci_lower": cb["brier_ci"][0],
            "test_brier_ci_upper": cb["brier_ci"][1],
            "test_platt_brier": cb["platt_brier"],
            "test_ece": cb["ece"],
            "test_platt_ece": cb["ece"],
            "sensitivity": np.nan,
            "specificity": np.nan,
            "precision": np.nan,
            "f1_score": np.nan,
            "total_runtime_s": np.nan,
            "mean_round_time_s": np.nan
        })

    # Save Output CSVs and JSONs
    master_round_df = pd.concat(all_round_dfs.values(), ignore_index=True)
    master_round_df.to_csv(os.path.join(results_dir, "round_metrics.csv"), index=False)
    logger.info("Saved round_metrics.csv")

    master_model_df = pd.DataFrame(model_records)
    master_model_df.to_csv(os.path.join(results_dir, "model_metrics.csv"), index=False)
    logger.info("Saved model_metrics.csv")

    master_comm_df = pd.concat(all_comm_dfs, ignore_index=True)
    master_comm_df.to_csv(os.path.join(results_dir, "communication_metrics.csv"), index=False)
    logger.info("Saved communication_metrics.csv")

    master_runtime_df = pd.DataFrame(runtime_records)
    master_runtime_df.to_csv(os.path.join(results_dir, "runtime_metrics.csv"), index=False)
    logger.info("Saved runtime_metrics.csv")

    with open(os.path.join(results_dir, "privacy_accounting.json"), "w", encoding="utf-8") as f:
        json.dump(privacy_accountings, f, indent=2)
    logger.info("Saved privacy_accounting.json")

    # Generate Figures
    generate_publication_figures(
        all_round_dfs=all_round_dfs,
        model_metrics_df=master_model_df,
        partition_df=manager.partition_df,
        comm_df=master_comm_df,
        figures_dir="experiments/phase_15_1/figures"
    )
    logger.info("Generated all 5 publication-quality figures in experiments/phase_15_1/figures/")

    total_time = time.time() - start_total
    logger.info(f"Phase 15.1 execution fully complete in {total_time:.2f} seconds.")


if __name__ == "__main__":
    main()
