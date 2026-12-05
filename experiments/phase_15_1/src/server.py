"""
Federated Server Module for Phase 15.1.
Implements FederatedDPServer orchestrating multi-round federated learning with
DP-SGD, Rényi differential privacy accounting, secure aggregation, and
rigorous validation/test evaluation on canonical holdouts.
"""

import copy
import logging
import time
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from experiments.phase_15_1.src.federated_qnn import (
    DPHybridQNNNet,
    apply_param_deltas,
    count_parameters
)
from experiments.phase_15_1.src.client import FederatedDPClient
from experiments.phase_15_1.src.data_loader import ClientPartitionManager
from experiments.phase_15_1.src.privacy_accountant import FederatedRDPAccountant
from experiments.phase_15_1.src.secure_aggregation import FederatedSecureAggregationHandler
from experiments.phase_15_1.src.evaluation import (
    predict_model_probs,
    fit_platt_scaling,
    evaluate_predictions,
    patient_clustered_bootstrap_cis
)

logger = logging.getLogger(__name__)


class FederatedDPServer:
    """Central server orchestrating federated learning rounds."""

    def __init__(
        self,
        clients: Dict[str, FederatedDPClient],
        partition_manager: ClientPartitionManager,
        accountant: FederatedRDPAccountant,
        secagg_handler: Optional[FederatedSecureAggregationHandler] = None,
        random_seed: int = 42,
        device: str = "cpu"
    ):
        self.clients = clients
        self.partition_manager = partition_manager
        self.accountant = accountant
        self.secagg_handler = secagg_handler
        self.seed = random_seed
        self.device = torch.device(device)

        # Canonical centralized validation and test holdouts
        self.X_val = partition_manager.X_val
        self.y_val = partition_manager.y_val
        self.val_pids = partition_manager.val_meta["uniquepid"].to_numpy()

        self.X_test = partition_manager.X_test
        self.y_test = partition_manager.y_test
        self.test_pids = partition_manager.test_meta["uniquepid"].to_numpy()

        # Global model instance (957 parameters)
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        self.global_model = DPHybridQNNNet(input_dim=41, num_qubits=4, circuit_depth=2).to(self.device)

        # Compute client sample weights: w_k = n_k / N_train
        total_encounters = sum(c.num_encounters for c in clients.values())
        self.client_weights = {
            cid: c.num_encounters / total_encounters for cid, c in clients.items()
        }

    def run_experiment(
        self,
        num_rounds: int = 10,
        target_epsilon: float = float("inf"),
        use_secagg: bool = True,
        dropout_schedule: Optional[Dict[int, Set[str]]] = None
    ) -> Dict[str, Any]:
        """Executes full multi-round federated training experiment.
        
        Args:
            num_rounds: Total communication rounds (default 10).
            target_epsilon: Target differential privacy epsilon. If inf, non-private.
            use_secagg: If True, uses SecureAggregationV2 protocol; else plaintext FedAvg.
            dropout_schedule: Optional mapping from round index (1-based) to set of dropped client IDs.
            
        Returns:
            Dict containing round_metrics, test_metrics, privacy_summary, communication_stats, and runtime_stats.
        """
        start_time = time.time()
        logger.info(f"Starting federated experiment: rounds={num_rounds}, target_eps={target_epsilon}, secagg={use_secagg}")

        # Calibrate noise multiplier per client for target epsilon across all rounds
        if np.isinf(target_epsilon) or target_epsilon >= 100.0:
            client_sigmas = {cid: 0.0 for cid in self.clients.keys()}
        else:
            client_sigmas = self.accountant.calibrate_per_client_sigmas(target_epsilon)

        round_records = []
        comm_records = []
        round_times = []

        for r in range(1, num_rounds + 1):
            r_start = time.time()
            dropped_cids = (dropout_schedule or {}).get(r, set())
            active_cids = [cid for cid in self.clients.keys() if cid not in dropped_cids]

            logger.info(f"--- Round {r}/{num_rounds} | Active clients: {len(active_cids)}/{len(self.clients)} ---")

            # 1. Broadcast global weights to all clients
            global_state = copy.deepcopy(self.global_model.state_dict())
            for cid in self.clients.keys():
                self.clients[cid].set_parameters(global_state)

            # 2. Local client DP-SGD training
            client_deltas = {}
            client_losses = []
            for cid in active_cids:
                client = self.clients[cid]
                sigma = client_sigmas[cid]
                q = self.accountant.client_sample_rates[cid]

                # Train 1 epoch
                train_out = client.train_round(
                    noise_multiplier=sigma,
                    sample_rate=q
                )
                client_losses.append(train_out["epoch_loss"])

                # Record steps in RDP accountant
                self.accountant.record_client_round_steps(
                    client_id=cid,
                    steps=train_out["steps"],
                    sigma=sigma
                )

                # Compute parameter deltas Delta w_k
                client_deltas[cid] = client.compute_deltas()

            avg_train_loss = float(np.mean(client_losses)) if client_losses else 0.0

            # 3. Model Aggregation (Secure Aggregation vs Plaintext FedAvg)
            secagg_metrics = {}
            if use_secagg and self.secagg_handler is not None:
                agg_delta, secagg_metrics = self.secagg_handler.execute_round_aggregation(
                    client_deltas=client_deltas,
                    client_weights=self.client_weights,
                    dropped_client_ids=dropped_cids
                )
            else:
                # Plaintext FedAvg
                weight_sum = sum(self.client_weights[cid] for cid in active_cids)
                agg_delta = {}
                first_delta = next(iter(client_deltas.values()))
                for k, v in first_delta.items():
                    if v.dtype in (torch.float32, torch.float64):
                        agg_delta[k] = torch.zeros_like(v)
                    else:
                        agg_delta[k] = v.clone()

                for cid in active_cids:
                    w_norm = self.client_weights[cid] / weight_sum
                    for k, v in client_deltas[cid].items():
                        if v.dtype in (torch.float32, torch.float64):
                            agg_delta[k] += v * w_norm

                raw_bytes = sum(v.numel() * 4 for v in agg_delta.values() if v.dtype in (torch.float32, torch.float64))
                secagg_metrics = {
                    "reconstruction_rmse": 0.0,
                    "max_abs_error": 0.0,
                    "surviving_clients": len(active_cids),
                    "dropped_clients": len(dropped_cids),
                    "raw_update_bytes_per_client": raw_bytes,
                    "secagg_upload_bytes_per_client": raw_bytes,
                    "secagg_download_bytes_per_client": raw_bytes,
                    "secagg_overhead_percent": 0.0
                }

            # 4. Update global model weights
            apply_param_deltas(self.global_model, agg_delta)

            # 5. Validation evaluation on centralized validation set (N=234)
            val_probs = predict_model_probs(self.global_model, self.X_val, device=str(self.device))
            val_eval = evaluate_predictions(self.y_val, val_probs)

            # Current privacy expenditure
            cur_worst_eps = self.accountant.get_worst_case_epsilon()

            r_elapsed = time.time() - r_start
            round_times.append(r_elapsed)

            record = {
                "round": r,
                "train_loss": round(avg_train_loss, 4),
                "val_auroc": round(val_eval["auroc"], 4),
                "val_auprc": round(val_eval["auprc"], 4),
                "val_brier": round(val_eval["brier_score"], 4),
                "val_ece": round(val_eval["ece"], 4),
                "achieved_epsilon": round(float(cur_worst_eps), 4) if not np.isinf(cur_worst_eps) else "Infinity",
                "round_time_seconds": round(r_elapsed, 2),
                "reconstruction_rmse": secagg_metrics.get("reconstruction_rmse", 0.0),
                "max_abs_error": secagg_metrics.get("max_abs_error", 0.0)
            }
            round_records.append(record)

            comm_record = {
                "round": r,
                "active_clients": len(active_cids),
                "upload_bytes_total": secagg_metrics["secagg_upload_bytes_per_client"] * len(active_cids),
                "download_bytes_total": secagg_metrics["secagg_download_bytes_per_client"] * len(active_cids),
                "upload_kb_per_client": round(secagg_metrics["secagg_upload_bytes_per_client"] / 1024.0, 3),
                "download_kb_per_client": round(secagg_metrics["secagg_download_bytes_per_client"] / 1024.0, 3),
                "reconstruction_rmse": secagg_metrics["reconstruction_rmse"]
            }
            comm_records.append(comm_record)

            logger.info(
                f"Round {r} complete in {r_elapsed:.1f}s | Train Loss: {avg_train_loss:.4f} | "
                f"Val AUROC: {val_eval['auroc']:.4f} | Val AUPRC: {val_eval['auprc']:.4f} | "
                f"Epsilon: {record['achieved_epsilon']}"
            )

        total_elapsed = time.time() - start_time

        # 6. Final Evaluation on Validation and Test Sets
        val_probs_final = predict_model_probs(self.global_model, self.X_val, device=str(self.device))
        test_probs_final = predict_model_probs(self.global_model, self.X_test, device=str(self.device))

        # Fit Platt calibration on validation set
        platt_calibrator = fit_platt_scaling(val_probs_final, self.y_val)

        # Evaluate on Test set with Platt calibration
        test_eval = evaluate_predictions(
            y_true=self.y_test,
            y_prob=test_probs_final,
            threshold=0.5,
            platt_model=platt_calibrator
        )

        # Compute Patient-Clustered Bootstrap CIs on Test set
        bootstrap_cis = patient_clustered_bootstrap_cis(
            y_true=self.y_test,
            y_prob=test_probs_final,
            pids=self.test_pids,
            n_bootstraps=1000,
            seed=self.seed
        )

        privacy_summary = self.accountant.get_full_accounting_summary()

        return {
            "round_metrics": pd.DataFrame(round_records),
            "communication_metrics": pd.DataFrame(comm_records),
            "test_metrics": test_eval,
            "bootstrap_cis": bootstrap_cis,
            "privacy_accounting": privacy_summary,
            "runtime_stats": {
                "total_runtime_seconds": round(total_elapsed, 2),
                "mean_round_time_seconds": round(float(np.mean(round_times)), 2),
                "total_rounds": num_rounds,
                "model_parameters": count_parameters(self.global_model)["total_params"]
            },
            "final_model": self.global_model
        }
