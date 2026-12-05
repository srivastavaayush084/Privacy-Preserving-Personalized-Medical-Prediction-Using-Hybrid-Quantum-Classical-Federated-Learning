"""
Personalized Federated Server Module for Phase 15.2.
Orchestrates:
1. Multi-round federated training of shared backbone via Secure Aggregation.
2. Distribution of converged global backbone to simulated hospital nodes.
3. Client-specific local personalization (Adapter-only or Full-personalized).
4. Comprehensive multi-level evaluation: global backbone, per-client personalized models,
   pooled test set, macro/sample-weighted averages, and client heterogeneity metrics.
"""

import copy
import logging
import time
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from experiments.phase_15_2.src.personalized_qnn import (
    DPHybridQNNNet,
    PersonalizedHybridQNNNet,
    apply_backbone_deltas,
    count_personalized_parameters
)
from experiments.phase_15_2.src.personalized_mlp import (
    ClinicalMLPBackbone,
    PersonalizedClinicalMLP
)
from experiments.phase_15_2.src.personalized_client import PersonalizedClient
from experiments.phase_15_2.src.data_loader import ClientPartitionManager
from experiments.phase_15_2.src.privacy_accountant import MultiPhaseRDPAccountant
from experiments.phase_15_1.src.secure_aggregation import FederatedSecureAggregationHandler
from experiments.phase_15_2.src.evaluation import (
    evaluate_predictions,
    patient_clustered_bootstrap_cis,
    fit_platt_scaling,
    apply_platt_scaling
)

logger = logging.getLogger(__name__)


class PersonalizedFederatedServer:
    """Coordinates federated learning, local personalization, and multi-tier clinical evaluation."""

    def __init__(
        self,
        clients: Dict[str, PersonalizedClient],
        partition_manager: ClientPartitionManager,
        accountant: MultiPhaseRDPAccountant,
        secagg_handler: Optional[FederatedSecureAggregationHandler] = None,
        model_type: str = "HybridQNN",
        random_seed: int = 42,
        device: str = "cpu"
    ):
        self.clients = clients
        self.partition_manager = partition_manager
        self.accountant = accountant
        self.secagg_handler = secagg_handler
        self.model_type = model_type
        self.seed = random_seed
        self.device = torch.device(device)

        # Canonical holdouts
        self.X_val = partition_manager.X_val
        self.y_val = partition_manager.y_val
        self.val_pids = partition_manager.val_meta["uniquepid"].to_numpy()

        self.X_test = partition_manager.X_test
        self.y_test = partition_manager.y_test
        self.test_pids = partition_manager.test_meta["uniquepid"].to_numpy()

        # Initialize global backbone
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        if model_type == "HybridQNN":
            self.global_backbone = DPHybridQNNNet(input_dim=41, num_qubits=4, circuit_depth=2).to(self.device)
        elif model_type == "ClinicalMLP":
            self.global_backbone = ClinicalMLPBackbone(input_dim=41, latent_dim=8).to(self.device)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        # Compute client sample weights w_k = n_k / N_train
        total_encounters = sum(c.num_encounters for c in clients.values())
        self.client_weights = {
            cid: c.num_encounters / total_encounters for cid, c in clients.items()
        }

    def predict_backbone_probs(self, X: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Computes probabilities using the global backbone."""
        self.global_backbone.eval()
        probs_list = []
        tensor_x = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                bx = tensor_x[i : i + batch_size].to(self.device)
                logits = self.global_backbone(bx)
                probs = torch.sigmoid(logits).cpu().numpy()
                probs_list.append(probs)

        if len(probs_list) == 0:
            return np.empty((0,), dtype=np.float64)
        return np.concatenate(probs_list).astype(np.float64)

    def run_federated_phase(
        self,
        num_rounds: int = 10,
        fed_sigma: float = 0.0,
        use_secagg: bool = True
    ) -> List[Dict[str, Any]]:
        """Executes multi-round federated training of the shared backbone."""
        round_history = []

        for r in range(1, num_rounds + 1):
            global_state = {k: v.clone().detach() for k, v in self.global_backbone.state_dict().items()}

            # 1. Broadcast global backbone to all clients
            for cid, client in self.clients.items():
                client.set_backbone_parameters(global_state)

            # 2. Local client training
            client_deltas = {}
            for cid, client in self.clients.items():
                train_stats = client.train_federated_round(
                    noise_multiplier=fed_sigma,
                    sample_rate=self.accountant.client_sample_rates[cid]
                )
                self.accountant.record_step(cid, "federated", fed_sigma)
                client_deltas[cid] = client.compute_backbone_deltas()

            # 3. Model aggregation (SecAgg or weighted FedAvg)
            if use_secagg and self.secagg_handler is not None:
                agg_deltas, secagg_stats = self.secagg_handler.execute_round_aggregation(
                    client_deltas=client_deltas,
                    client_weights=self.client_weights
                )
            else:
                agg_deltas = {}
                first_deltas = next(iter(client_deltas.values()))
                for param_name in first_deltas.keys():
                    weighted_sum = sum(
                        self.client_weights[cid] * client_deltas[cid][param_name]
                        for cid in self.clients.keys()
                    )
                    agg_deltas[param_name] = weighted_sum

            # 4. Apply deltas to global backbone
            apply_backbone_deltas(self.global_backbone, agg_deltas)

            # 5. Evaluate global backbone on validation set
            val_probs = self.predict_backbone_probs(self.X_val)
            val_metrics = evaluate_predictions(self.y_val, val_probs)

            round_stats = {
                "round": r,
                "fed_sigma": fed_sigma,
                "val_auroc": val_metrics["auroc"],
                "val_auprc": val_metrics["auprc"],
                "val_brier": val_metrics["brier_score"]
            }
            round_history.append(round_stats)

        # Distribute final converged backbone to all clients
        final_global_state = {k: v.clone().detach() for k, v in self.global_backbone.state_dict().items()}
        for client in self.clients.values():
            client.set_backbone_parameters(final_global_state)

        return round_history

    def run_personalization_phase(
        self,
        mode: str = "adapter_only",
        adapter_epochs: int = 5,
        adapt_sigma: float = 0.0,
        adapter_lr: float = 0.01
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Executes client-specific local personalization on each client."""
        client_training_histories = {}

        for cid, client in self.clients.items():
            stats_list = client.train_personalization(
                mode=mode,
                noise_multiplier=adapt_sigma,
                sample_rate=self.accountant.client_sample_rates[cid],
                epochs=adapter_epochs,
                lr=adapter_lr
            )
            for _ in range(adapter_epochs * self.accountant.client_steps_per_round[cid]):
                self.accountant.record_step(cid, "personalization", adapt_sigma)
            client_training_histories[cid] = stats_list

        return client_training_histories

    def evaluate_all(self, compute_bootstrap: bool = False, n_bootstrap: int = 200) -> Dict[str, Any]:
        """Performs full multi-level clinical evaluation."""
        # 1. Global backbone evaluation on test cohort
        val_probs_global = self.predict_backbone_probs(self.X_val)
        test_probs_global = self.predict_backbone_probs(self.X_test)
        global_metrics = evaluate_predictions(
            self.y_test,
            test_probs_global,
            val_probs=val_probs_global,
            val_true=self.y_val
        )
        if compute_bootstrap:
            global_cis = patient_clustered_bootstrap_cis(
                self.y_test,
                test_probs_global,
                self.test_pids,
                n_replicates=n_bootstrap,
                seed=self.seed
            )
            global_metrics.update(global_cis)
        else:
            global_metrics["auroc_ci"] = (global_metrics["auroc"], global_metrics["auroc"])
            global_metrics["auprc_ci"] = (global_metrics["auprc"], global_metrics["auprc"])
            global_metrics["brier_ci"] = (global_metrics["brier_score"], global_metrics["brier_score"])

        # 2. Per-client personalized evaluations on test cohort
        client_evaluations = {}
        all_client_probs = []

        for cid, client in self.clients.items():
            c_val_probs = client.predict_probs(self.X_val, use_adapter=True)
            c_test_probs = client.predict_probs(self.X_test, use_adapter=True)
            all_client_probs.append(c_test_probs)

            c_metrics = evaluate_predictions(
                self.y_test,
                c_test_probs,
                val_probs=c_val_probs,
                val_true=self.y_val
            )
            if compute_bootstrap:
                c_cis = patient_clustered_bootstrap_cis(
                    self.y_test,
                    c_test_probs,
                    self.test_pids,
                    n_replicates=n_bootstrap,
                    seed=self.seed
                )
                c_metrics.update(c_cis)
            else:
                c_metrics["auroc_ci"] = (c_metrics["auroc"], c_metrics["auroc"])
                c_metrics["auprc_ci"] = (c_metrics["auprc"], c_metrics["auprc"])
                c_metrics["brier_ci"] = (c_metrics["brier_score"], c_metrics["brier_score"])
            c_metrics["client_id"] = cid
            c_metrics["num_encounters"] = client.num_encounters
            c_metrics["mortality_rate"] = client.mortality_rate
            client_evaluations[cid] = c_metrics

        # 3. Ensemble / Macro and Weighted averages across clients
        client_ids = list(self.clients.keys())
        stacked_probs = np.stack(all_client_probs, axis=0)  # [num_clients, N_test]
        macro_ensemble_probs = np.mean(stacked_probs, axis=0)
        weighted_ensemble_probs = np.sum(
            [self.client_weights[cid] * stacked_probs[i] for i, cid in enumerate(client_ids)],
            axis=0
        )

        macro_ensemble_metrics = evaluate_predictions(self.y_test, macro_ensemble_probs)
        if compute_bootstrap:
            macro_cis = patient_clustered_bootstrap_cis(self.y_test, macro_ensemble_probs, self.test_pids, n_replicates=n_bootstrap, seed=self.seed)
            macro_ensemble_metrics.update(macro_cis)
        else:
            macro_ensemble_metrics["auroc_ci"] = (macro_ensemble_metrics["auroc"], macro_ensemble_metrics["auroc"])
            macro_ensemble_metrics["auprc_ci"] = (macro_ensemble_metrics["auprc"], macro_ensemble_metrics["auprc"])
            macro_ensemble_metrics["brier_ci"] = (macro_ensemble_metrics["brier_score"], macro_ensemble_metrics["brier_score"])

        weighted_ensemble_metrics = evaluate_predictions(self.y_test, weighted_ensemble_probs)
        if compute_bootstrap:
            weighted_cis = patient_clustered_bootstrap_cis(self.y_test, weighted_ensemble_probs, self.test_pids, n_replicates=n_bootstrap, seed=self.seed)
            weighted_ensemble_metrics.update(weighted_cis)
        else:
            weighted_ensemble_metrics["auroc_ci"] = (weighted_ensemble_metrics["auroc"], weighted_ensemble_metrics["auroc"])
            weighted_ensemble_metrics["auprc_ci"] = (weighted_ensemble_metrics["auprc"], weighted_ensemble_metrics["auprc"])
            weighted_ensemble_metrics["brier_ci"] = (weighted_ensemble_metrics["brier_score"], weighted_ensemble_metrics["brier_score"])

        # Between-client heterogeneity statistics on individual test metrics
        individual_aurocs = [client_evaluations[cid]["auroc"] for cid in client_ids]
        individual_auprcs = [client_evaluations[cid]["auprc"] for cid in client_ids]
        individual_briers = [client_evaluations[cid]["brier_score"] for cid in client_ids]

        heterogeneity_stats = {
            "auroc_mean": float(np.mean(individual_aurocs)),
            "auroc_std": float(np.std(individual_aurocs, ddof=1)),
            "auroc_min": float(np.min(individual_aurocs)),
            "auroc_max": float(np.max(individual_aurocs)),
            "auprc_mean": float(np.mean(individual_auprcs)),
            "auprc_std": float(np.std(individual_auprcs, ddof=1)),
            "brier_mean": float(np.mean(individual_briers)),
            "brier_std": float(np.std(individual_briers, ddof=1))
        }

        return {
            "global_backbone_metrics": global_metrics,
            "client_metrics": client_evaluations,
            "macro_ensemble_metrics": macro_ensemble_metrics,
            "weighted_ensemble_metrics": weighted_ensemble_metrics,
            "heterogeneity_stats": heterogeneity_stats,
            "privacy_summary": self.accountant.get_summary()
        }
