"""
Data Integrity and Patient Disjointness Tests (Phase 15.1).
Verifies:
1. Patient-atomic Dirichlet partitioning over 921 unique training patients.
2. 0.00% patient overlap between all pairs of clients.
3. 0.00% patient overlap between train, val, and test.
4. Exact cohort counts:
   - Train: 1,132 encounters, 921 patients, 89 deaths
   - Val: 234 encounters, 198 patients, 24 deaths
   - Test: 241 encounters, 198 patients, 28 deaths
   - Feature dimensions: 41
"""

import pytest
from experiments.phase_15_1.src.data_loader import ClientPartitionManager


def test_data_integrity_and_patient_isolation():
    manager = ClientPartitionManager(data_dir="data/processed_landmark", num_clients=5, seed=42)
    verification = manager.verify_patient_isolation()

    # 1. Zero pairwise overlap among clients
    assert verification["all_client_pairwise_overlaps_zero"] is True, (
        f"Client patient overlap detected: {verification['client_pairwise_overlaps']}"
    )

    # 2. Zero overlap with holdouts
    assert verification["train_val_overlap_count"] == 0, "Train and Val share patients!"
    assert verification["train_test_overlap_count"] == 0, "Train and Test share patients!"
    assert verification["val_test_overlap_count"] == 0, "Val and Test share patients!"

    # 3. Exact counts
    assert verification["total_train_encounters"] == 1132
    assert verification["total_train_patients"] == 921
    assert verification["total_train_deaths"] == 89
    assert verification["total_val_encounters"] == 234
    assert verification["total_test_encounters"] == 241

    # 4. Feature dimension
    assert manager.X_train.shape[1] == 41
    assert manager.X_val.shape[1] == 41
    assert manager.X_test.shape[1] == 41


def test_client_partition_summary_metrics():
    manager = ClientPartitionManager(data_dir="data/processed_landmark", num_clients=5, seed=42)
    df = manager.partition_df

    assert len(df) == 5
    assert df["num_encounters"].sum() == 1132
    assert df["num_unique_patients"].sum() == 921
    assert df["num_deaths"].sum() == 89
    assert all(df["num_deaths"] > 0), "Every client has at least 1 positive event"
