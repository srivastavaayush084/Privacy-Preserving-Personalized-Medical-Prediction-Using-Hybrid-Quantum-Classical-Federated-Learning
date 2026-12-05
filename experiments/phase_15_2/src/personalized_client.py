"""
Personalized Federated Client Module for Phase 15.2.
Implements PersonalizedClient representing a hospital node executing:
1. Federated backbone training with DP-SGD and delta computation.
2. Local-only personalization training (Adapter-only or Full-personalized).
3. Client-specific inference and evaluation.
"""

from typing import Dict, List, Optional, Tuple, Any
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from experiments.phase_15_2.src.personalized_qnn import (
    PersonalizedHybridQNNNet,
    compute_backbone_deltas
)
from experiments.phase_15_2.src.personalized_mlp import PersonalizedClinicalMLP
from experiments.phase_15_2.src.dp_personalized_trainer import DPPersonalizedTrainer


class PersonalizedClient:
    """Simulated hospital node executing federated and personalized training on local private data."""

    def __init__(
        self,
        client_id: str,
        dataset: TensorDataset,
        num_encounters: int,
        num_unique_patients: int,
        num_deaths: int,
        mortality_rate: float,
        sample_weight: float,
        model_type: str = "HybridQNN",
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
        self.model_type = model_type
        self.device = torch.device(device)

        # Initialize model
        if model_type == "HybridQNN":
            self.model = PersonalizedHybridQNNNet(input_dim=41, num_qubits=4, circuit_depth=2).to(self.device)
        elif model_type == "ClinicalMLP":
            self.model = PersonalizedClinicalMLP(input_dim=41, latent_dim=8, bottleneck_dim=8).to(self.device)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.trainer = DPPersonalizedTrainer(
            max_grad_norm=max_grad_norm,
            nominal_batch_size=nominal_batch_size,
            lr=lr,
            device=device
        )

        self.reference_backbone_state: Optional[Dict[str, torch.Tensor]] = None

    def set_backbone_parameters(self, global_backbone_state: Dict[str, torch.Tensor]):
        """Sets local backbone weights from server and saves reference copy for delta computation."""
        self.model.load_backbone_state_dict(global_backbone_state)
        self.reference_backbone_state = {
            k: v.clone().detach() for k, v in global_backbone_state.items()
        }

    def train_federated_round(
        self,
        noise_multiplier: float,
        sample_rate: float,
        pos_weight: Optional[float] = None
    ) -> Dict[str, Any]:
        """Executes 1 local epoch of DP-SGD training on the backbone."""
        train_stats = self.trainer.train_epoch(
            model=self.model,
            dataset=self.dataset,
            training_target="backbone",
            noise_multiplier=noise_multiplier,
            sample_rate=sample_rate,
            pos_weight=pos_weight
        )
        return train_stats

    def compute_backbone_deltas(self) -> Dict[str, torch.Tensor]:
        """Computes backbone parameter deltas Delta w = w_local - w_global."""
        if self.reference_backbone_state is None:
            raise RuntimeError("Cannot compute deltas before receiving global parameters.")
        local_backbone_state = self.model.get_backbone_state_dict()
        return compute_backbone_deltas(local_backbone_state, self.reference_backbone_state)

    def train_personalization(
        self,
        mode: str = "adapter_only",  # "adapter_only" or "full"
        noise_multiplier: float = 0.0,
        sample_rate: Optional[float] = None,
        epochs: int = 5,
        lr: Optional[float] = None,
        pos_weight: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Executes client-specific personalization training."""
        target = "adapter" if mode == "adapter_only" else "full"
        epoch_stats = []
        for ep in range(epochs):
            stats = self.trainer.train_epoch(
                model=self.model,
                dataset=self.dataset,
                training_target=target,
                noise_multiplier=noise_multiplier,
                sample_rate=sample_rate,
                lr=lr,
                pos_weight=pos_weight
            )
            stats["epoch"] = ep + 1
            epoch_stats.append(stats)
        return epoch_stats

    def predict_probs(self, X: np.ndarray, use_adapter: bool = True, batch_size: int = 64) -> np.ndarray:
        """Generates sigmoid risk probabilities for given input data."""
        self.model.eval()
        probs_list = []
        tensor_x = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                batch_x = tensor_x[i : i + batch_size].to(self.device)
                logits = self.model(batch_x, use_adapter=use_adapter)
                probs = torch.sigmoid(logits).cpu().numpy()
                probs_list.append(probs)

        if len(probs_list) == 0:
            return np.empty((0,), dtype=np.float32)
        return np.concatenate(probs_list).astype(np.float64)
