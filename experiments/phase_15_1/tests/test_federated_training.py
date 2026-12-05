"""
Integration test for Federated Training Pipeline (Phase 15.1).
Executes a 1-round smoke test of the integrated pipeline:
5 clients + DPHybridQNNNet (957 params) + DP-SGD + RDP Accountant + Secure Aggregation.
"""

import pytest
import numpy as np
import torch

from experiments.phase_15_1.src.data_loader import ClientPartitionManager
from experiments.phase_15_1.src.client import FederatedDPClient
from experiments.phase_15_1.src.privacy_accountant import FederatedRDPAccountant
from experiments.phase_15_1.src.secure_aggregation import FederatedSecureAggregationHandler
from experiments.phase_15_1.src.server import FederatedDPServer
from experiments.phase_15_1.src.federated_qnn import count_parameters


def test_federated_integration_one_round():
    """Executes 1 round of integrated federated training with DP and SecAgg."""
    manager = ClientPartitionManager(data_dir="data/processed_landmark", num_clients=5, seed=42)

    # Instantiate clients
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
            nominal_batch_size=32,
            lr=0.01,
            max_grad_norm=1.0
        )
        s_steps = max(1, int(np.ceil(len(c_ds) / 32)))
        steps_per_round[cid] = s_steps
        sample_rates[cid] = 1.0 / s_steps

    # Instantiate Accountant
    accountant = FederatedRDPAccountant(
        client_sample_rates=sample_rates,
        client_steps_per_round=steps_per_round,
        num_rounds=1,
        target_delta=1e-5
    )

    # Instantiate SecAgg
    secagg = FederatedSecureAggregationHandler(
        client_ids=manager.client_ids,
        threshold_ratio=0.60,
        random_seed=42
    )

    # Instantiate Server
    server = FederatedDPServer(
        clients=clients,
        partition_manager=manager,
        accountant=accountant,
        secagg_handler=secagg,
        random_seed=42
    )

    # Run 1 round with target_epsilon = 8.0
    results = server.run_experiment(
        num_rounds=1,
        target_epsilon=8.0,
        use_secagg=True
    )

    # Verifications
    assert len(results["round_metrics"]) == 1
    assert "val_auroc" in results["round_metrics"].columns
    assert "reconstruction_rmse" in results["round_metrics"].columns
    assert results["round_metrics"].iloc[0]["reconstruction_rmse"] < 5e-6

    test_metrics = results["test_metrics"]
    assert "auroc" in test_metrics
    assert "brier_score" in test_metrics
    assert "platt_brier" in test_metrics
    assert 0.0 <= test_metrics["auroc"] <= 1.0

    runtime_stats = results["runtime_stats"]
    assert runtime_stats["model_parameters"] == 957
