"""
Test 5: Data Integrity and Patient Disjointness Test.
Verifies:
1. Exact encounter and patient counts.
2. 0.00% patient overlap between simulated clients.
3. 0.00% patient overlap between training clients and validation/test holdouts.
"""

import pytest
import numpy as np
from experiments.phase_15_2.src.data_loader import ClientPartitionManager


def test_cohort_and_partition_integrity():
    pm = ClientPartitionManager(data_dir="data/processed_landmark", num_clients=5, seed=42)

    # 1. Total counts
    assert len(pm.X_train) == 1132, f"Expected 1132 train encounters, got {len(pm.X_train)}"
    assert len(pm.X_val) == 234, f"Expected 234 val encounters, got {len(pm.X_val)}"
    assert len(pm.X_test) == 241, f"Expected 241 test encounters, got {len(pm.X_test)}"

    train_pids = set(pm.train_meta["uniquepid"].unique())
    val_pids = set(pm.val_meta["uniquepid"].unique())
    test_pids = set(pm.test_meta["uniquepid"].unique())

    assert len(train_pids) == 921, f"Expected 921 unique train patients, got {len(train_pids)}"
    assert len(val_pids) == 198, f"Expected 198 unique val patients, got {len(val_pids)}"
    assert len(test_pids) == 198, f"Expected 198 unique test patients, got {len(test_pids)}"

    # 2. Zero patient leakage between splits
    assert len(train_pids.intersection(val_pids)) == 0, "Patient leakage between train and val!"
    assert len(train_pids.intersection(test_pids)) == 0, "Patient leakage between train and test!"
    assert len(val_pids.intersection(test_pids)) == 0, "Patient leakage between val and test!"

    # 3. Zero patient overlap across 5 clients
    client_pids = {}
    for cid in pm.client_ids:
        c_pids = set(pm.client_data[cid]["patient_ids"])
        client_pids[cid] = c_pids

    for i in range(len(pm.client_ids)):
        for j in range(i + 1, len(pm.client_ids)):
            c1 = pm.client_ids[i]
            c2 = pm.client_ids[j]
            overlap = client_pids[c1].intersection(client_pids[c2])
            assert len(overlap) == 0, f"Patient overlap found between {c1} and {c2}: {len(overlap)} patients"
