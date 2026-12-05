"""
Master Experiment Runner for Phase 15.2:
Personalized Federated Hybrid Quantum-Classical Learning.
Executes:
1. Multi-seed comparison across 5 matched seeds (42, 100, 2024, 777, 999):
   - Global FedQNN (non-private & DP eps in [1.0, 2.0, 4.0, 8.0])
   - FedQNN-Adapter (non-private & DP eps in [1.0, 2.0, 4.0, 8.0])
   - FedQNN-FullPersonalized (non-private & DP eps in [1.0, 2.0, 4.0, 8.0])
   - Global FedMLP & FedMLP-Adapter (non-private & DP eps=8.0)
   - Local-only QNN (no federation)
   - Centralized QNN (upper baseline)
2. Personalization ablations (adapter capacity, epochs, learning rate).
3. Statistical testing (paired t-test, Wilcoxon, TOST equivalence).
4. Full result export: model_metrics.csv, client_metrics.csv, seed_level_results.csv,
   ablation_results.csv, statistical_comparison.csv, privacy_accounting.json.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import copy
import json
import logging
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from experiments.phase_15_2.src.data_loader import ClientPartitionManager
from experiments.phase_15_2.src.personalized_qnn import (
    PersonalizedHybridQNNNet,
    ClientPersonalizationAdapter,
    count_personalized_parameters
)
from experiments.phase_15_2.src.personalized_mlp import PersonalizedClinicalMLP
from experiments.phase_15_2.src.personalized_client import PersonalizedClient
from experiments.phase_15_2.src.personalized_server import PersonalizedFederatedServer
from experiments.phase_15_2.src.privacy_accountant import MultiPhaseRDPAccountant
from experiments.phase_15_1.src.secure_aggregation import FederatedSecureAggregationHandler
from experiments.phase_15_2.src.evaluation import (
    evaluate_predictions,
    patient_clustered_bootstrap_cis
)
from experiments.phase_15_2.src.statistical_testing import perform_paired_comparison

# Setup logging
log_file = Path("experiments/phase_15_2/logs/experiment_run.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
    handlers=[
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def create_client_instances(
    partition_manager: ClientPartitionManager,
    model_type: str = "HybridQNN",
    lr: float = 0.01,
    seed: int = 42
) -> Dict[str, PersonalizedClient]:
    """Instantiates the 5 simulated hospital clients from partitioned data."""
    clients = {}
    for cid in partition_manager.client_ids:
        c_info = partition_manager.client_data[cid]
        c_X = torch.tensor(c_info["X"], dtype=torch.float32)
        c_y = torch.tensor(c_info["y"], dtype=torch.float32)
        dataset = TensorDataset(c_X, c_y)

        # Seed local client
        torch.manual_seed(seed + int(cid.split("_")[-1]) * 100)

        client = PersonalizedClient(
            client_id=cid,
            dataset=dataset,
            num_encounters=c_info["num_encounters"],
            num_unique_patients=c_info["num_unique_patients"],
            num_deaths=c_info["num_deaths"],
            mortality_rate=c_info["mortality_rate"],
            sample_weight=c_info["num_encounters"] / len(partition_manager.train_meta),
            model_type=model_type,
            lr=lr
        )
        clients[cid] = client
    return clients


def run_federated_personalized_experiment(
    partition_manager: ClientPartitionManager,
    model_type: str = "HybridQNN",
    personalization_mode: str = "adapter_only",  # "adapter_only", "full", or "none"
    target_epsilon: float = float("inf"),
    num_rounds: int = 10,
    adapter_epochs: int = 5,
    fed_lr: float = 0.01,
    adapter_lr: float = 0.01,
    use_secagg: bool = True,
    seed: int = 42
) -> Dict[str, Any]:
    """Runs a complete federated training + personalization experiment."""
    clients = create_client_instances(partition_manager, model_type=model_type, lr=fed_lr, seed=seed)

    # Calculate steps and sample rates for accountant
    client_sample_rates = {}
    client_steps_per_round = {}
    for cid, c in clients.items():
        n = c.num_encounters
        steps = max(1, int(np.ceil(n / 32)))
        client_steps_per_round[cid] = steps
        client_sample_rates[cid] = float(1.0 / steps)

    accountant = MultiPhaseRDPAccountant(
        client_sample_rates=client_sample_rates,
        client_steps_per_round=client_steps_per_round,
        num_rounds=num_rounds,
        adapter_epochs=adapter_epochs if personalization_mode != "none" else 0,
        target_delta=1e-5
    )

    # Calibrate noise multiplier
    if np.isinf(target_epsilon) or target_epsilon >= 100.0:
        sigma = 0.0
    else:
        sigma, _ = accountant.calibrate_uniform_sigma(target_epsilon)

    # SecAgg handler
    secagg = FederatedSecureAggregationHandler(
        client_ids=list(clients.keys()),
        threshold_ratio=0.60,
        random_seed=seed
    ) if use_secagg else None

    # Server
    server = PersonalizedFederatedServer(
        clients=clients,
        partition_manager=partition_manager,
        accountant=accountant,
        secagg_handler=secagg,
        model_type=model_type,
        random_seed=seed
    )

    # Phase 1: Federated training of shared backbone
    server.run_federated_phase(num_rounds=num_rounds, fed_sigma=sigma, use_secagg=use_secagg)

    # Phase 2: Personalization (if requested)
    if personalization_mode in ("adapter_only", "full"):
        server.run_personalization_phase(
            mode=personalization_mode,
            adapter_epochs=adapter_epochs,
            adapt_sigma=sigma,
            adapter_lr=adapter_lr
        )

    # Comprehensive evaluation
    eval_results = server.evaluate_all()
    eval_results["target_epsilon"] = target_epsilon
    eval_results["calibrated_sigma"] = sigma
    eval_results["seed"] = seed
    eval_results["model_type"] = model_type
    eval_results["personalization_mode"] = personalization_mode

    return eval_results


def run_local_only_baseline(
    partition_manager: ClientPartitionManager,
    epochs: int = 10,
    seed: int = 42
) -> Dict[str, Any]:
    """Trains a local QNN on each client partition in total isolation (no federation)."""
    clients = create_client_instances(partition_manager, model_type="HybridQNN", lr=0.01, seed=seed)
    client_evals = {}
    all_test_probs = []

    for cid, client in clients.items():
        # Train locally from scratch
        for _ in range(epochs):
            client.trainer.train_epoch(
                model=client.model,
                dataset=client.dataset,
                training_target="full",
                noise_multiplier=0.0,
                lr=0.01
            )
        c_probs = client.predict_probs(partition_manager.X_test, use_adapter=False)
        all_test_probs.append(c_probs)
        m = evaluate_predictions(partition_manager.y_test, c_probs)
        cis = patient_clustered_bootstrap_cis(partition_manager.y_test, c_probs, partition_manager.test_meta["uniquepid"].to_numpy(), seed=seed)
        m.update(cis)
        m["client_id"] = cid
        client_evals[cid] = m

    stacked = np.stack(all_test_probs, axis=0)
    macro_probs = np.mean(stacked, axis=0)
    macro_m = evaluate_predictions(partition_manager.y_test, macro_probs)
    cis = patient_clustered_bootstrap_cis(partition_manager.y_test, macro_probs, partition_manager.test_meta["uniquepid"].to_numpy(), seed=seed)
    macro_m.update(cis)

    return {
        "macro_metrics": macro_m,
        "client_metrics": client_evals
    }


def run_centralized_reference(
    partition_manager: ClientPartitionManager,
    epochs: int = 10,
    seed: int = 42
) -> Dict[str, Any]:
    """Trains reference QNN centrally on the pooled training cohort."""
    torch.manual_seed(seed)
    model = PersonalizedHybridQNNNet(input_dim=41, num_qubits=4, circuit_depth=2)
    model.unfreeze_backbone()

    X_train = torch.tensor(partition_manager.X_train, dtype=torch.float32)
    y_train = torch.tensor(partition_manager.y_train, dtype=torch.float32)
    dataset = TensorDataset(X_train, y_train)

    from experiments.phase_15_2.src.dp_personalized_trainer import DPPersonalizedTrainer
    trainer = DPPersonalizedTrainer(lr=0.01)

    for _ in range(epochs):
        trainer.train_epoch(
            model=model,
            dataset=dataset,
            training_target="backbone",
            noise_multiplier=0.0
        )

    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(partition_manager.X_test, dtype=torch.float32)
        logits = model(X_test_t, use_adapter=False)
        probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)

    metrics = evaluate_predictions(partition_manager.y_test, probs)
    cis = patient_clustered_bootstrap_cis(partition_manager.y_test, probs, partition_manager.test_meta["uniquepid"].to_numpy(), seed=seed)
    metrics.update(cis)
    return metrics


def main():
    logger.info("=== Starting Phase 15.2 Master Experiment Execution ===")
    start_total_time = time.time()

    data_dir = "data/processed_landmark"
    pm = ClientPartitionManager(data_dir=data_dir, num_clients=5, seed=42)

    seeds = [42, 100, 2024, 777, 999]
    eps_levels = [float("inf"), 8.0, 4.0, 2.0, 1.0]

    # Setup results directory and paths
    res_dir = Path("experiments/phase_15_2/results")
    res_dir.mkdir(parents=True, exist_ok=True)
    seed_file = res_dir / "seed_level_results.csv"
    client_file = res_dir / "client_metrics.csv"
    privacy_file = res_dir / "privacy_accounting.json"

    # Load existing progress if any
    all_seed_results = []
    completed_keys = set()
    if seed_file.exists():
        try:
            existing_df = pd.read_csv(seed_file)
            all_seed_results = existing_df.to_dict("records")
            for r in all_seed_results:
                eps_val = float(r["target_epsilon"]) if not np.isnan(float(r["target_epsilon"])) else float("inf")
                completed_keys.add((int(r["seed"]), str(r["model_family"]), eps_val))
            logger.info(f"Loaded {len(all_seed_results)} existing records from {seed_file}")
        except Exception as e:
            logger.warning(f"Could not read existing seed_level_results.csv: {e}")

    all_client_results = []
    if client_file.exists():
        try:
            existing_c_df = pd.read_csv(client_file)
            all_client_results = existing_c_df.to_dict("records")
        except Exception:
            pass

    privacy_records = {}
    if privacy_file.exists():
        try:
            with open(privacy_file, "r", encoding="utf-8") as f:
                privacy_records = json.load(f)
        except Exception:
            pass

    def save_seed_result(row_dict):
        all_seed_results.append(row_dict)
        pd.DataFrame(all_seed_results).to_csv(seed_file, index=False)
        eps_v = float(row_dict["target_epsilon"]) if not np.isnan(float(row_dict["target_epsilon"])) else float("inf")
        completed_keys.add((int(row_dict["seed"]), str(row_dict["model_family"]), eps_v))

    def save_client_result_rows(rows_list):
        all_client_results.extend(rows_list)
        pd.DataFrame(all_client_results).to_csv(client_file, index=False)

    def save_privacy_record(key, record):
        privacy_records[key] = record
        with open(privacy_file, "w", encoding="utf-8") as f:
            json.dump(privacy_records, f, indent=2)

    # 1. Main comparison across seeds
    for s_idx, seed in enumerate(seeds):
        logger.info(f"\n--- Running Seed {seed} ({s_idx+1}/{len(seeds)}) ---")

        # Centralized Reference
        if (seed, "Centralized_QNN", float("inf")) not in completed_keys:
            cent_res = run_centralized_reference(pm, epochs=10, seed=seed)
            save_seed_result({
                "seed": seed,
                "model_family": "Centralized_QNN",
                "personalization_mode": "none",
                "target_epsilon": float("inf"),
                "calibrated_sigma": 0.0,
                **cent_res
            })
        else:
            logger.info(f"Skipping completed: seed={seed}, Centralized_QNN")

        # Local-only QNN (No federation)
        if (seed, "Local_Only_QNN", float("inf")) not in completed_keys:
            local_res = run_local_only_baseline(pm, epochs=10, seed=seed)
            save_seed_result({
                "seed": seed,
                "model_family": "Local_Only_QNN",
                "personalization_mode": "none",
                "target_epsilon": float("inf"),
                "calibrated_sigma": 0.0,
                **local_res["macro_metrics"]
            })
        else:
            logger.info(f"Skipping completed: seed={seed}, Local_Only_QNN")

        # Global FedMLP & FedMLP-Adapter (eps=inf and eps=8.0)
        for eps in [float("inf"), 8.0]:
            # Global MLP
            if (seed, "Global_FedMLP", eps) not in completed_keys:
                res_g_mlp = run_federated_personalized_experiment(
                    pm, model_type="ClinicalMLP", personalization_mode="none",
                    target_epsilon=eps, num_rounds=10, seed=seed
                )
                save_seed_result({
                    "seed": seed,
                    "model_family": "Global_FedMLP",
                    "personalization_mode": "none",
                    "target_epsilon": eps,
                    "calibrated_sigma": res_g_mlp["calibrated_sigma"],
                    **res_g_mlp["global_backbone_metrics"]
                })
            else:
                logger.info(f"Skipping completed: seed={seed}, Global_FedMLP, eps={eps}")

            # FedMLP-Adapter
            if (seed, "FedMLP_Adapter", eps) not in completed_keys:
                res_a_mlp = run_federated_personalized_experiment(
                    pm, model_type="ClinicalMLP", personalization_mode="adapter_only",
                    target_epsilon=eps, num_rounds=10, adapter_epochs=5, seed=seed
                )
                save_seed_result({
                    "seed": seed,
                    "model_family": "FedMLP_Adapter",
                    "personalization_mode": "adapter_only",
                    "target_epsilon": eps,
                    "calibrated_sigma": res_a_mlp["calibrated_sigma"],
                    **res_a_mlp["macro_ensemble_metrics"]
                })
            else:
                logger.info(f"Skipping completed: seed={seed}, FedMLP_Adapter, eps={eps}")

        # Quantum Models across Privacy Levels
        for eps in eps_levels:
            logger.info(f"Seed {seed} | Running QNN experiments at epsilon={eps}")

            # Global FedQNN (Phase 15.1 baseline)
            if (seed, "Global_FedQNN", eps) not in completed_keys:
                res_global_qnn = run_federated_personalized_experiment(
                    pm, model_type="HybridQNN", personalization_mode="none",
                    target_epsilon=eps, num_rounds=10, seed=seed
                )
                save_seed_result({
                    "seed": seed,
                    "model_family": "Global_FedQNN",
                    "personalization_mode": "none",
                    "target_epsilon": eps,
                    "calibrated_sigma": res_global_qnn["calibrated_sigma"],
                    **res_global_qnn["global_backbone_metrics"]
                })
                if seed == 42:
                    c_rows = []
                    for cid, c_data in res_global_qnn["client_metrics"].items():
                        c_rows.append({
                            "seed": seed,
                            "model_family": "Global_FedQNN",
                            "target_epsilon": eps,
                            "client_id": cid,
                            "num_encounters": c_data["num_encounters"],
                            "mortality_rate": c_data["mortality_rate"],
                            "auroc": c_data["auroc"],
                            "auprc": c_data["auprc"],
                            "brier_score": c_data["brier_score"],
                            "brier_skill_score": c_data["brier_skill_score"],
                            "ece": c_data["ece"],
                            "calibration_slope": c_data["calibration_slope"],
                            "calibration_intercept": c_data["calibration_intercept"]
                        })
                    save_client_result_rows(c_rows)
            else:
                logger.info(f"Skipping completed: seed={seed}, Global_FedQNN, eps={eps}")

            # FedQNN-Adapter
            if (seed, "FedQNN_Adapter", eps) not in completed_keys:
                res_adapter_qnn = run_federated_personalized_experiment(
                    pm, model_type="HybridQNN", personalization_mode="adapter_only",
                    target_epsilon=eps, num_rounds=10, adapter_epochs=5, seed=seed
                )
                save_seed_result({
                    "seed": seed,
                    "model_family": "FedQNN_Adapter",
                    "personalization_mode": "adapter_only",
                    "target_epsilon": eps,
                    "calibrated_sigma": res_adapter_qnn["calibrated_sigma"],
                    **res_adapter_qnn["macro_ensemble_metrics"]
                })
                if seed == 42:
                    eps_str = "inf" if np.isinf(eps) else str(eps)
                    save_privacy_record(f"qnn_adapter_eps_{eps_str}", res_adapter_qnn["privacy_summary"])
                    c_rows = []
                    for cid, c_data in res_adapter_qnn["client_metrics"].items():
                        c_rows.append({
                            "seed": seed,
                            "model_family": "FedQNN_Adapter",
                            "target_epsilon": eps,
                            "client_id": cid,
                            "num_encounters": c_data["num_encounters"],
                            "mortality_rate": c_data["mortality_rate"],
                            "auroc": c_data["auroc"],
                            "auprc": c_data["auprc"],
                            "brier_score": c_data["brier_score"],
                            "brier_skill_score": c_data["brier_skill_score"],
                            "ece": c_data["ece"],
                            "calibration_slope": c_data["calibration_slope"],
                            "calibration_intercept": c_data["calibration_intercept"]
                        })
                    save_client_result_rows(c_rows)
            else:
                logger.info(f"Skipping completed: seed={seed}, FedQNN_Adapter, eps={eps}")

            # FedQNN-FullPersonalized
            if (seed, "FedQNN_FullPersonalized", eps) not in completed_keys:
                res_full_qnn = run_federated_personalized_experiment(
                    pm, model_type="HybridQNN", personalization_mode="full",
                    target_epsilon=eps, num_rounds=10, adapter_epochs=5, seed=seed
                )
                save_seed_result({
                    "seed": seed,
                    "model_family": "FedQNN_FullPersonalized",
                    "personalization_mode": "full",
                    "target_epsilon": eps,
                    "calibrated_sigma": res_full_qnn["calibrated_sigma"],
                    **res_full_qnn["macro_ensemble_metrics"]
                })
            else:
                logger.info(f"Skipping completed: seed={seed}, FedQNN_FullPersonalized, eps={eps}")

    seed_df = pd.DataFrame(all_seed_results)
    seed_df.to_csv("experiments/phase_15_2/results/seed_level_results.csv", index=False)
    logger.info("Saved seed_level_results.csv")

    client_df = pd.DataFrame(all_client_results)
    client_df.to_csv("experiments/phase_15_2/results/client_metrics.csv", index=False)
    logger.info("Saved client_metrics.csv")

    with open("experiments/phase_15_2/results/privacy_accounting.json", "w", encoding="utf-8") as f:
        json.dump(privacy_records, f, indent=2)
    logger.info("Saved privacy_accounting.json")

    # 2. Compute Aggregated Model Metrics across seeds
    metric_cols = ["auroc", "auprc", "brier_score", "platt_brier", "brier_skill_score", "ece", "calibration_slope", "calibration_intercept", "sensitivity", "specificity", "precision", "f1"]
    summary_rows = []

    grouped = seed_df.groupby(["model_family", "personalization_mode", "target_epsilon"])
    for (m_fam, p_mode, eps), grp in grouped:
        row = {
            "model_family": m_fam,
            "personalization_mode": p_mode,
            "target_epsilon": eps,
            "calibrated_sigma": float(grp["calibrated_sigma"].mean()),
            "n_seeds": len(grp)
        }
        for col in metric_cols:
            if col in grp.columns:
                vals = grp[col].to_numpy()
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[f"{col}_ci_lower"] = float(np.percentile(vals, 2.5)) if len(vals) > 1 else float(np.mean(vals))
                row[f"{col}_ci_upper"] = float(np.percentile(vals, 97.5)) if len(vals) > 1 else float(np.mean(vals))
        summary_rows.append(row)

    model_metrics_df = pd.DataFrame(summary_rows)
    model_metrics_df.to_csv("experiments/phase_15_2/results/model_metrics.csv", index=False)
    logger.info("Saved model_metrics.csv")

    # 3. Statistical Comparison and TOST Equivalence Testing
    stat_comparisons = []
    for eps in eps_levels:
        # Compare Global FedQNN vs FedQNN-Adapter
        g_vals = seed_df[(seed_df["model_family"] == "Global_FedQNN") & (seed_df["target_epsilon"] == eps)]["auroc"].to_numpy()
        a_vals = seed_df[(seed_df["model_family"] == "FedQNN_Adapter") & (seed_df["target_epsilon"] == eps)]["auroc"].to_numpy()
        f_vals = seed_df[(seed_df["model_family"] == "FedQNN_FullPersonalized") & (seed_df["target_epsilon"] == eps)]["auroc"].to_numpy()

        if len(g_vals) == len(a_vals) and len(g_vals) > 0:
            cmp_adapter = perform_paired_comparison(
                a_vals, g_vals,
                model_a_name=f"FedQNN_Adapter_eps_{eps}",
                model_b_name=f"Global_FedQNN_eps_{eps}",
                equivalence_margin=0.010
            )
            stat_comparisons.append({
                "target_epsilon": eps,
                "comparison": "FedQNN_Adapter vs Global_FedQNN",
                "mean_diff_auroc": cmp_adapter["mean_diff"],
                "std_diff_auroc": cmp_adapter["std_diff"],
                "paired_t_pvalue": cmp_adapter["paired_t_pvalue"],
                "wilcoxon_pvalue": cmp_adapter["wilcoxon_pvalue"],
                "tost_pvalue": cmp_adapter["tost"]["p_tost"],
                "is_equivalent_within_0_01": cmp_adapter["tost"]["is_equivalent"]
            })

        if len(g_vals) == len(f_vals) and len(g_vals) > 0:
            cmp_full = perform_paired_comparison(
                f_vals, g_vals,
                model_a_name=f"FedQNN_FullPersonalized_eps_{eps}",
                model_b_name=f"Global_FedQNN_eps_{eps}",
                equivalence_margin=0.010
            )
            stat_comparisons.append({
                "target_epsilon": eps,
                "comparison": "FedQNN_FullPersonalized vs Global_FedQNN",
                "mean_diff_auroc": cmp_full["mean_diff"],
                "std_diff_auroc": cmp_full["std_diff"],
                "paired_t_pvalue": cmp_full["paired_t_pvalue"],
                "wilcoxon_pvalue": cmp_full["wilcoxon_pvalue"],
                "tost_pvalue": cmp_full["tost"]["p_tost"],
                "is_equivalent_within_0_01": cmp_full["tost"]["is_equivalent"]
            })

    stat_df = pd.DataFrame(stat_comparisons)
    stat_df.to_csv("experiments/phase_15_2/results/statistical_comparison.csv", index=False)
    logger.info("Saved statistical_comparison.csv")

    # 4. Personalization Ablation Study (Seed 42)
    logger.info("\n--- Running Personalization Ablations (Seed 42) ---")
    ablation_records = []

    # (a) Adapter Capacity: Bottleneck dim 4, 8, 16
    for b_dim in [4, 8, 16]:
        # Custom client init with specific bottleneck
        clients_abl = {}
        for cid in pm.client_ids:
            c_info = pm.client_data[cid]
            dataset = TensorDataset(torch.tensor(c_info["X"], dtype=torch.float32), torch.tensor(c_info["y"], dtype=torch.float32))
            c = PersonalizedClient(
                client_id=cid,
                dataset=dataset,
                num_encounters=c_info["num_encounters"],
                num_unique_patients=c_info["num_unique_patients"],
                num_deaths=c_info["num_deaths"],
                mortality_rate=c_info["mortality_rate"],
                sample_weight=c_info["num_encounters"] / len(pm.train_meta),
                model_type="HybridQNN"
            )
            # Replace adapter with specific bottleneck dim
            c.model.adapter = ClientPersonalizationAdapter(latent_dim=8, bottleneck_dim=b_dim)
            clients_abl[cid] = c

        steps = {cid: max(1, int(np.ceil(c.num_encounters / 32))) for cid, c in clients_abl.items()}
        qs = {cid: float(1.0 / steps[cid]) for cid in clients_abl}
        acc = MultiPhaseRDPAccountant(qs, steps, num_rounds=10, adapter_epochs=5)
        srv = PersonalizedFederatedServer(clients_abl, pm, acc, random_seed=42)
        srv.run_federated_phase(num_rounds=10, fed_sigma=0.0, use_secagg=False)
        srv.run_personalization_phase(mode="adapter_only", adapter_epochs=5, adapt_sigma=0.0)
        res_abl = srv.evaluate_all()
        ablation_records.append({
            "ablation_type": "bottleneck_dimension",
            "parameter_value": b_dim,
            "adapter_params": sum(p.numel() for p in clients_abl["client_1"].model.adapter.parameters()),
            "auroc": res_abl["macro_ensemble_metrics"]["auroc"],
            "auprc": res_abl["macro_ensemble_metrics"]["auprc"],
            "brier_score": res_abl["macro_ensemble_metrics"]["brier_score"],
            "ece": res_abl["macro_ensemble_metrics"]["ece"]
        })

    # (b) Local Adapter Training Epochs: 1, 3, 5, 10
    for epochs in [1, 3, 5, 10]:
        res_ep = run_federated_personalized_experiment(
            pm, model_type="HybridQNN", personalization_mode="adapter_only",
            target_epsilon=float("inf"), num_rounds=10, adapter_epochs=epochs, seed=42
        )
        ablation_records.append({
            "ablation_type": "adapter_epochs",
            "parameter_value": epochs,
            "adapter_params": 305,
            "auroc": res_ep["macro_ensemble_metrics"]["auroc"],
            "auprc": res_ep["macro_ensemble_metrics"]["auprc"],
            "brier_score": res_ep["macro_ensemble_metrics"]["brier_score"],
            "ece": res_ep["macro_ensemble_metrics"]["ece"]
        })

    # (c) Adapter Learning Rate: 0.005, 0.01, 0.02
    for lr_val in [0.005, 0.01, 0.02]:
        res_lr = run_federated_personalized_experiment(
            pm, model_type="HybridQNN", personalization_mode="adapter_only",
            target_epsilon=float("inf"), num_rounds=10, adapter_epochs=5, adapter_lr=lr_val, seed=42
        )
        ablation_records.append({
            "ablation_type": "adapter_learning_rate",
            "parameter_value": lr_val,
            "adapter_params": 305,
            "auroc": res_lr["macro_ensemble_metrics"]["auroc"],
            "auprc": res_lr["macro_ensemble_metrics"]["auprc"],
            "brier_score": res_lr["macro_ensemble_metrics"]["brier_score"],
            "ece": res_lr["macro_ensemble_metrics"]["ece"]
        })

    ablation_df = pd.DataFrame(ablation_records)
    ablation_df.to_csv("experiments/phase_15_2/results/ablation_results.csv", index=False)
    logger.info("Saved ablation_results.csv")

    total_duration = time.time() - start_total_time
    logger.info(f"=== Phase 15.2 Master Experiments Complete in {total_duration:.1f}s ===")


if __name__ == "__main__":
    main()
