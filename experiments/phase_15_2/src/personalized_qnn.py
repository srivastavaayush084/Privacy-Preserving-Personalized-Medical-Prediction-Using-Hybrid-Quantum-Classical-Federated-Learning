"""
Personalized Federated Quantum-Classical Neural Network Module for Phase 15.2.
Implements:
1. Shared Backbone: DPHybridQNNNet (957 parameters) with 4-qubit StronglyEntanglingLayers.
2. Client Personalization Adapter: ClientPersonalizationAdapter (305 parameters) with bottleneck residual connection.
3. Integrated Model: PersonalizedHybridQNNNet (1,262 total parameters) with explicit backbone freezing/unfreezing,
   latent extraction, parameter delta calculation, and parameter isolation.
"""

from typing import Dict, List, Optional, Tuple, Any
import copy
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn

from src.models.quantum.quantum_circuits import create_pqc_qnode


class DPHybridQNNNet(nn.Module):
    """Hybrid Quantum-Classical Neural Network backbone compatible with per-sample DP-SGD (957 parameters)."""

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

    def extract_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts the 8-dimensional concatenated latent representation [encoder, quantum]."""
        enc = self.encoder(x)
        angles = enc * np.pi
        q_out = self.quantum_layer(angles)
        comb = torch.cat([enc, q_out], dim=-1)
        return comb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        comb = self.extract_latent(x)
        logits = self.head(comb).squeeze(-1)
        return logits


class ClientPersonalizationAdapter(nn.Module):
    """Client-specific personalization adapter and classification head (305 parameters).
    
    Architecture:
    - Input: 8-dimensional latent representation z from frozen or fine-tuned backbone.
    - Residual Bottleneck:
        Linear(8, 8) + ReLU + Linear(8, 8)
        Param count: (8*8 + 8) + (8*8 + 8) = 72 + 72 = 144 parameters.
        Residual connection: z_out = z + bottleneck(z).
    - Personalized Classification Head:
        Linear(8, 16) + ReLU + Dropout(0.2) + Linear(16, 1)
        Param count: (8*16 + 16) + (16*1 + 1) = 144 + 17 = 161 parameters.
    - Total parameters: 144 + 161 = 305 parameters.
    """

    def __init__(self, latent_dim: int = 8, bottleneck_dim: int = 8):
        super().__init__()
        self.latent_dim = latent_dim
        self.bottleneck_dim = bottleneck_dim

        self.bottleneck = nn.Sequential(
            nn.Linear(latent_dim, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, latent_dim)
        )

        self.head = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 1)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Residual bottleneck adaptation
        res = self.bottleneck(z)
        z_adapted = z + res
        logits = self.head(z_adapted).squeeze(-1)
        return logits


class PersonalizedHybridQNNNet(nn.Module):
    """Integrated Personalized Hybrid QNN combining shared backbone and client adapter (1,262 parameters)."""

    def __init__(
        self,
        input_dim: int = 41,
        num_qubits: int = 4,
        circuit_depth: int = 2,
        entanglement: str = "strongly_entangling",
        device_name: str = "default.qubit",
        latent_dim: int = 8,
        bottleneck_dim: int = 8
    ):
        super().__init__()
        self.backbone = DPHybridQNNNet(
            input_dim=input_dim,
            num_qubits=num_qubits,
            circuit_depth=circuit_depth,
            entanglement=entanglement,
            device_name=device_name
        )
        self.adapter = ClientPersonalizationAdapter(
            latent_dim=latent_dim,
            bottleneck_dim=bottleneck_dim
        )

    def freeze_backbone(self):
        """Freezes all parameters in the shared backbone (used in FedQNN-Adapter mode)."""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreezes all parameters in the shared backbone (used in FedQNN-FullPersonalized mode)."""
        for p in self.backbone.parameters():
            p.requires_grad = True

    def freeze_adapter(self):
        """Freezes adapter parameters."""
        for p in self.adapter.parameters():
            p.requires_grad = False

    def unfreeze_adapter(self):
        """Unfreezes adapter parameters."""
        for p in self.adapter.parameters():
            p.requires_grad = True

    def forward(self, x: torch.Tensor, use_adapter: bool = True) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor [batch_size, 41].
            use_adapter: If True, passes extracted latent through the personalized adapter and head.
                         If False, passes through the global backbone head.
        """
        if not use_adapter:
            return self.backbone(x)

        z = self.backbone.extract_latent(x)
        return self.adapter(z)

    def get_backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        """Returns deep copy of backbone parameters for federated communication."""
        return {k: v.clone().detach() for k, v in self.backbone.state_dict().items()}

    def load_backbone_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        """Loads parameters into the shared backbone."""
        self.backbone.load_state_dict(state_dict)

    def get_adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        """Returns deep copy of adapter parameters (strictly local to the client)."""
        return {k: v.clone().detach() for k, v in self.adapter.state_dict().items()}

    def load_adapter_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        """Loads parameters into the local adapter."""
        self.adapter.load_state_dict(state_dict)


def count_personalized_parameters(model: PersonalizedHybridQNNNet) -> Dict[str, int]:
    """Returns exact breakdown of parameter counts across all model components."""
    encoder_params = sum(p.numel() for p in model.backbone.encoder.parameters())
    quantum_params = sum(p.numel() for p in model.backbone.quantum_layer.parameters())
    global_head_params = sum(p.numel() for p in model.backbone.head.parameters())
    backbone_total = encoder_params + quantum_params + global_head_params

    bottleneck_params = sum(p.numel() for p in model.adapter.bottleneck.parameters())
    personalized_head_params = sum(p.numel() for p in model.adapter.head.parameters())
    adapter_total = bottleneck_params + personalized_head_params

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "encoder_params": encoder_params,
        "quantum_params": quantum_params,
        "global_head_params": global_head_params,
        "backbone_total": backbone_total,
        "bottleneck_params": bottleneck_params,
        "personalized_head_params": personalized_head_params,
        "adapter_total": adapter_total,
        "model_total": backbone_total + adapter_total,
        "currently_trainable": trainable_params
    }


def compute_backbone_deltas(
    local_backbone_state: Dict[str, torch.Tensor],
    global_backbone_state: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """Computes parameter deltas Delta w = w_local - w_global for backbone parameters only."""
    deltas = {}
    for k, v in local_backbone_state.items():
        if v.dtype in (torch.float32, torch.float64):
            deltas[k] = (v - global_backbone_state[k]).detach().clone()
        else:
            deltas[k] = v.clone()
    return deltas


def apply_backbone_deltas(
    global_backbone: nn.Module,
    aggregate_deltas: Dict[str, torch.Tensor]
):
    """Applies aggregated deltas to the global backbone: w_global <- w_global + Delta w."""
    state = global_backbone.state_dict()
    for k, delta in aggregate_deltas.items():
        if k in state:
            state[k] = state[k] + delta.to(state[k].device)
    global_backbone.load_state_dict(state)
