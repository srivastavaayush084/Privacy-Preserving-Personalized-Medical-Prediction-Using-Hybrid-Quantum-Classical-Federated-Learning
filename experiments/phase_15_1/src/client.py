"""
Federated Client Module for Phase 15.1.
Implements FederatedDPClient representing a single simulated hospital node
executing local DP-SGD training with per-sample clipping on private patient data.
"""

from typing import Dict, List, Optional, Tuple, Any
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from experiments.phase_15_1.src.federated_qnn import DPHybridQNNNet, compute_param_deltas
from experiments.phase_15_1.src.dp_optimizer import LocalDPSGDTrainer


class FederatedDPClient:
    """Simulated hospital node executing local private training on patient-atomic data."""

    def __init__(
        self,
        client_id: str,
        dataset: TensorDataset,
        num_encounters: int,
        num_unique_patients: int,
        num_deaths: int,
        mortality_rate: float,
        sample_weight: float,
        lr: float = 0.01,
        nominal_batch_size: int = 32,
        max_grad_norm: float = 1.0,
        device: str = "cpu"
    ):
        self.client_id = client_id
        self.dataset = dataset
        self.num_encounters = num_encounters
        self.num_unique_patients = num_unique_patients
        self.num_deaths = num_deaths
        self.mortality_rate = mortality_rate
        self.sample_weight = sample_weight
        self.device = torch.device(device)

        # Local model instance (957 parameters)
        self.model = DPHybridQNNNet(input_dim=41, num_qubits=4, circuit_depth=2).to(self.device)
        self.trainer = LocalDPSGDTrainer(
            max_grad_norm=max_grad_norm,
            nominal_batch_size=nominal_batch_size,
            lr=lr,
            device=device
        )

        self.reference_state_dict: Optional[Dict[str, torch.Tensor]] = None

    def set_parameters(self, global_state_dict: Dict[str, torch.Tensor]):
        """Sets local model weights to the received global model parameters."""
        self.model.load_state_dict(global_state_dict)
        # Store clean reference for delta computation
        self.reference_state_dict = {
            k: v.clone().detach() for k, v in global_state_dict.items()
        }

    def train_round(
        self,
        noise_multiplier: float,
        sample_rate: float,
        pos_weight: Optional[float] = None
    ) -> Dict[str, Any]:
        """Executes 1 local epoch of DP-SGD training."""
        train_stats = self.trainer.train_epoch(
            model=self.model,
            dataset=self.dataset,
            noise_multiplier=noise_multiplier,
            sample_rate=sample_rate,
            pos_weight=pos_weight
        )
        return train_stats

    def compute_deltas(self) -> Dict[str, torch.Tensor]:
        """Computes parameter deltas Delta w = w_local - w_global."""
        if self.reference_state_dict is None:
            raise RuntimeError("Cannot compute deltas before receiving global parameters.")

        deltas = {}
        local_state = self.model.state_dict()
        for k, v in local_state.items():
            if v.dtype in (torch.float32, torch.float64):
                deltas[k] = (v - self.reference_state_dict[k]).detach().clone()
            else:
                deltas[k] = v.clone()

        return deltas
