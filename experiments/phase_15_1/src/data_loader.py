"""
Data partitioning and loading module for Phase 15.1.
Enforces patient-atomic Dirichlet partitioning of the landmark training cohort
(N=1,132, 921 unique patients, 89 deaths) across 5 simulated hospital clients.
Validates zero patient overlap between clients and zero overlap with validation (N=234)
and test (N=241) holdouts.
"""

import os
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader


class ClientPartitionManager:
    """Manages patient-atomic non-IID partitioning of the landmark training cohort."""

    def __init__(
        self,
        data_dir: str = "data/processed_landmark",
        num_clients: int = 5,
        seed: int = 42
    ):
        self.data_dir = data_dir
        self.num_clients = num_clients
        self.seed = seed
        self.client_ids = [f"client_{i+1}" for i in range(num_clients)]

        # Load canonical datasets
        self.X_train = np.load(os.path.join(data_dir, "X_train.npy"))
        self.y_train = np.load(os.path.join(data_dir, "y_train.npy"))
        self.train_meta = pd.read_csv(os.path.join(data_dir, "train_meta.csv"))

        self.X_val = np.load(os.path.join(data_dir, "X_val.npy"))
        self.y_val = np.load(os.path.join(data_dir, "y_val.npy"))
        self.val_meta = pd.read_csv(os.path.join(data_dir, "val_meta.csv"))

        self.X_test = np.load(os.path.join(data_dir, "X_test.npy"))
        self.y_test = np.load(os.path.join(data_dir, "y_test.npy"))
        self.test_meta = pd.read_csv(os.path.join(data_dir, "test_meta.csv"))

        # Perform partitioning
        self.client_data: Dict[str, Dict[str, Any]] = {}
        self.partition_df = self._partition_cohort()

    def _partition_cohort(self) -> pd.DataFrame:
        """Executes patient-atomic Dirichlet partitioning over the 921 training patients."""
        patient_df = self.train_meta.groupby("uniquepid").agg(
            encounters=("patientunitstayid", "count"),
            hospital_mortality=("hospital_mortality", "max")
        ).reset_index()

        rng = np.random.RandomState(self.seed)
        pos_patients = patient_df[patient_df["hospital_mortality"] == 1]["uniquepid"].to_numpy()
        neg_patients = patient_df[patient_df["hospital_mortality"] == 0]["uniquepid"].to_numpy()

        rng.shuffle(pos_patients)
        rng.shuffle(neg_patients)

        # Dirichlet alpha=1.0 allocation for realistic non-IID heterogeneity
        proportions_pos = rng.dirichlet([1.0] * self.num_clients)
        proportions_neg = rng.dirichlet([1.0] * self.num_clients)

        pos_counts = (proportions_pos * len(pos_patients)).astype(int)
        pos_counts[-1] = len(pos_patients) - pos_counts[:-1].sum()

        neg_counts = (proportions_neg * len(neg_patients)).astype(int)
        neg_counts[-1] = len(neg_patients) - neg_counts[:-1].sum()

        patient_to_client = {}
        pos_idx = 0
        neg_idx = 0
        for c, cid in enumerate(self.client_ids):
            c_pos = pos_patients[pos_idx : pos_idx + pos_counts[c]]
            c_neg = neg_patients[neg_idx : neg_idx + neg_counts[c]]
            pos_idx += pos_counts[c]
            neg_idx += neg_counts[c]
            for p in c_pos:
                patient_to_client[p] = cid
            for p in c_neg:
                patient_to_client[p] = cid

        self.train_meta["client_id"] = self.train_meta["uniquepid"].map(patient_to_client)

        # Build client datasets and summary rows
        summary_rows = []
        for cid in self.client_ids:
            mask = (self.train_meta["client_id"] == cid).to_numpy()
            indices = np.where(mask)[0]
            c_X = self.X_train[indices]
            c_y = self.y_train[indices]
            c_meta = self.train_meta.iloc[indices]

            n_encounters = len(indices)
            n_patients = c_meta["uniquepid"].nunique()
            n_deaths = int(c_y.sum())
            mort_rate = float(n_deaths / n_encounters) if n_encounters > 0 else 0.0
            pids = sorted(list(c_meta["uniquepid"].unique()))

            self.client_data[cid] = {
                "client_id": cid,
                "X": c_X,
                "y": c_y,
                "indices": indices,
                "num_encounters": n_encounters,
                "num_unique_patients": n_patients,
                "num_deaths": n_deaths,
                "mortality_rate": mort_rate,
                "patient_ids": pids
            }

            summary_rows.append({
                "client_id": cid,
                "num_encounters": n_encounters,
                "num_unique_patients": n_patients,
                "num_deaths": n_deaths,
                "mortality_rate": round(mort_rate, 4),
                "patient_count_ratio": round(n_patients / len(patient_df), 4),
                "encounter_count_ratio": round(n_encounters / len(self.train_meta), 4),
                "sample_weight": round(n_encounters / len(self.train_meta), 4)
            })

        df_summary = pd.DataFrame(summary_rows)
        return df_summary

    def save_partition_metadata(self, output_path: str = "experiments/phase_15_1/results/client_partitions.csv"):
        """Saves partition summary to CSV."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.partition_df.to_csv(output_path, index=False)

    def get_client_dataset(self, client_id: str) -> TensorDataset:
        """Returns TensorDataset for a given client."""
        data = self.client_data[client_id]
        return TensorDataset(
            torch.tensor(data["X"], dtype=torch.float32),
            torch.tensor(data["y"], dtype=torch.float32)
        )

    def get_val_dataset(self) -> TensorDataset:
        """Returns centralized validation holdout TensorDataset."""
        return TensorDataset(
            torch.tensor(self.X_val, dtype=torch.float32),
            torch.tensor(self.y_val, dtype=torch.float32)
        )

    def get_test_dataset(self) -> TensorDataset:
        """Returns centralized test holdout TensorDataset."""
        return TensorDataset(
            torch.tensor(self.X_test, dtype=torch.float32),
            torch.tensor(self.y_test, dtype=torch.float32)
        )

    def verify_patient_isolation(self) -> Dict[str, Any]:
        """Formally verifies that patient overlap across clients and holdouts is strictly 0.00%."""
        client_pids = {cid: set(self.client_data[cid]["patient_ids"]) for cid in self.client_ids}
        train_pids_total = set(self.train_meta["uniquepid"].unique())
        val_pids = set(self.val_meta["uniquepid"].unique())
        test_pids = set(self.test_meta["uniquepid"].unique())

        pairwise_overlaps = {}
        for i in range(len(self.client_ids)):
            for j in range(i + 1, len(self.client_ids)):
                c1 = self.client_ids[i]
                c2 = self.client_ids[j]
                overlap = client_pids[c1].intersection(client_pids[c2])
                pairwise_overlaps[f"{c1}_vs_{c2}"] = len(overlap)

        val_overlap = train_pids_total.intersection(val_pids)
        test_overlap = train_pids_total.intersection(test_pids)
        val_test_overlap = val_pids.intersection(test_pids)

        return {
            "all_client_pairwise_overlaps_zero": all(v == 0 for v in pairwise_overlaps.values()),
            "client_pairwise_overlaps": pairwise_overlaps,
            "train_val_overlap_count": len(val_overlap),
            "train_test_overlap_count": len(test_overlap),
            "val_test_overlap_count": len(val_test_overlap),
            "total_train_encounters": len(self.train_meta),
            "total_train_patients": len(train_pids_total),
            "total_train_deaths": int(self.y_train.sum()),
            "total_val_encounters": len(self.val_meta),
            "total_test_encounters": len(self.test_meta)
        }
