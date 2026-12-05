"""
Federated Quantum-Classical Neural Network Module for Phase 15.1.
Implements DPHybridQNNNet (957 parameters) compatible with per-sample DP-SGD
and federated model delta serialization/deserialization.
"""

from typing import Dict, List, Tuple, Any
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn

from src.models.quantum.quantum_circuits import create_pqc_qnode


class DPHybridQNNNet(nn.Module):
    """Hybrid Quantum-Classical Neural Network compatible with per-sample DP-SGD (957 parameters)."""

    def __init__(
        self,
        input_dim: int = 41,
        num_qubits: int = 4,
        circuit_depth: int = 2,
        entanglement: str = "strongly_entangling",
        device_name: str = "default.qubit"
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_qubits = num_qubits
        self.circuit_depth = circuit_depth

        # Classical encoder with GroupNorm (no cross-sample batch statistics leakage)
        # 41 -> 16 -> GroupNorm(2, 16) -> ReLU -> 16 -> 4 -> Tanh
        # Param count: (41*16 + 16) + (16 + 16) + (16*4 + 4) = 672 + 32 + 68 = 772
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.GroupNorm(num_groups=2, num_channels=16),
            nn.ReLU(),
            nn.Linear(16, num_qubits),
            nn.Tanh()
        )

        # PennyLane Parameterized Quantum Circuit (PQC)
        # Depth 2 StronglyEntanglingLayers on 4 qubits: 2 * 4 * 3 = 24 parameters
        circuit, weight_shapes, _ = create_pqc_qnode(
            num_qubits=num_qubits,
            circuit_depth=circuit_depth,
            entanglement=entanglement,
            device_name=device_name
        )
        self.quantum_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # Classical classification head
        # Concatenates encoder latent (4) and quantum expectation readouts (4) -> 8 dims
        # 8 -> 16 -> ReLU -> Dropout(0.2) -> 16 -> 1
        # Param count: (8*16 + 16) + (16*1 + 1) = 144 + 17 = 161
        self.head = nn.Sequential(
            nn.Linear(num_qubits * 2, 16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.encoder(x)
        angles = enc * np.pi
        q_out = self.quantum_layer(angles)
        comb = torch.cat([enc, q_out], dim=-1)
        logits = self.head(comb).squeeze(-1)
        return logits


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Returns detailed breakdown of parameter counts across model submodules."""
    encoder_params = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    quantum_params = sum(p.numel() for p in model.quantum_layer.parameters() if p.requires_grad)
    head_params = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "encoder_params": encoder_params,
        "quantum_params": quantum_params,
        "head_params": head_params,
        "total_params": total_params
    }


def get_flat_params(model: nn.Module) -> torch.Tensor:
    """Extracts all trainable parameters as a single 1D vector."""
    params = [p.data.view(-1) for p in model.parameters() if p.requires_grad]
    return torch.cat(params)


def set_flat_params(model: nn.Module, flat_params: torch.Tensor):
    """Sets model trainable parameters from a single 1D vector."""
    offset = 0
    for p in model.parameters():
        if p.requires_grad:
            numel = p.numel()
            p.data.copy_(flat_params[offset : offset + numel].view_as(p.data))
            offset += numel


def compute_param_deltas(
    local_model: nn.Module,
    global_model: nn.Module
) -> Dict[str, torch.Tensor]:
    """Computes parameter delta Delta w = w_local - w_global."""
    deltas = {}
    local_state = local_model.state_dict()
    global_state = global_model.state_dict()

    for k, v in local_state.items():
        if v.dtype in (torch.float32, torch.float64):
            deltas[k] = (v - global_state[k]).detach().clone()
        else:
            deltas[k] = v.clone()

    return deltas


def apply_param_deltas(
    global_model: nn.Module,
    aggregated_deltas: Dict[str, torch.Tensor]
):
    """Updates global model with aggregated parameter deltas: w_global <- w_global + Delta w_agg."""
    global_state = global_model.state_dict()
    for k, delta in aggregated_deltas.items():
        if k in global_state and global_state[k].dtype in (torch.float32, torch.float64):
            global_state[k].add_(delta.to(global_state[k].device))
    global_model.load_state_dict(global_state)
