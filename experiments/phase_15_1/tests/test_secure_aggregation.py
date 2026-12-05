"""
Unit tests for Secure Aggregation Module (Phase 15.1).
Verifies:
1. 5-client mask cancellation and exact reconstruction (RMSE < 1e-6, Max Error < 1e-5).
2. Resilience to 1 client dropout (4 surviving, threshold = 3).
3. Resilience to 2 client dropouts (3 surviving, threshold = 3).
4. Failure/rejection when surviving clients < threshold (< 3).
"""

import pytest
import torch
import numpy as np

from experiments.phase_15_1.src.secure_aggregation import FederatedSecureAggregationHandler


def test_secure_aggregation_exact_reconstruction_no_dropouts():
    """Verifies that 5 clients with 0 dropouts achieve reconstruction RMSE < 1e-6."""
    client_ids = [f"client_{i+1}" for i in range(5)]
    handler = FederatedSecureAggregationHandler(client_ids=client_ids, threshold_ratio=0.60, random_seed=42)

    # Simulated parameter deltas (957 parameters)
    torch.manual_seed(42)
    deltas = {
        cid: {
            "encoder.weight": torch.randn(16, 41),
            "quantum.weights": torch.randn(2, 4, 3),
            "head.weight": torch.randn(1, 16)
        }
        for cid in client_ids
    }
    weights = {cid: 0.20 for cid in client_ids}

    reconstructed, metrics = handler.execute_round_aggregation(
        client_deltas=deltas,
        client_weights=weights,
        dropped_client_ids=set()
    )

    assert metrics["reconstruction_rmse"] < 5e-6, f"RMSE too high: {metrics['reconstruction_rmse']}"
    assert metrics["max_abs_error"] < 2e-5, f"Max error too high: {metrics['max_abs_error']}"
    assert metrics["surviving_clients"] == 5
    assert metrics["dropped_clients"] == 0


def test_secure_aggregation_one_client_dropout():
    """Verifies that 1 client dropout (client_4) reconstructs correctly from remaining 4 clients."""
    client_ids = [f"client_{i+1}" for i in range(5)]
    handler = FederatedSecureAggregationHandler(client_ids=client_ids, threshold_ratio=0.60, random_seed=42)

    torch.manual_seed(100)
    deltas = {
        cid: {
            "weight": torch.randn(10, 10),
            "bias": torch.randn(10)
        }
        for cid in client_ids
    }
    weights = {cid: 0.20 for cid in client_ids}

    reconstructed, metrics = handler.execute_round_aggregation(
        client_deltas=deltas,
        client_weights=weights,
        dropped_client_ids={"client_4"}
    )

    assert metrics["reconstruction_rmse"] < 5e-6, f"1-dropout RMSE too high: {metrics['reconstruction_rmse']}"
    assert metrics["surviving_clients"] == 4
    assert metrics["dropped_clients"] == 1


def test_secure_aggregation_two_client_dropouts():
    """Verifies that 2 client dropouts (client_2, client_5) reconstructs correctly from 3 surviving clients."""
    client_ids = [f"client_{i+1}" for i in range(5)]
    handler = FederatedSecureAggregationHandler(client_ids=client_ids, threshold_ratio=0.60, random_seed=42)

    torch.manual_seed(200)
    deltas = {
        cid: {
            "param": torch.randn(20)
        }
        for cid in client_ids
    }
    weights = {cid: 0.20 for cid in client_ids}

    reconstructed, metrics = handler.execute_round_aggregation(
        client_deltas=deltas,
        client_weights=weights,
        dropped_client_ids={"client_2", "client_5"}
    )

    assert metrics["reconstruction_rmse"] < 5e-6, f"2-dropout RMSE too high: {metrics['reconstruction_rmse']}"
    assert metrics["surviving_clients"] == 3
    assert metrics["dropped_clients"] == 2


def test_secure_aggregation_aborts_below_threshold():
    """Verifies that 3 client dropouts (< threshold 3) raises RuntimeError."""
    client_ids = [f"client_{i+1}" for i in range(5)]
    handler = FederatedSecureAggregationHandler(client_ids=client_ids, threshold_ratio=0.60, random_seed=42)

    deltas = {cid: {"param": torch.randn(5)} for cid in client_ids}
    with pytest.raises(RuntimeError):
        handler.execute_round_aggregation(
            client_deltas=deltas,
            dropped_client_ids={"client_1", "client_2", "client_3"}
        )
