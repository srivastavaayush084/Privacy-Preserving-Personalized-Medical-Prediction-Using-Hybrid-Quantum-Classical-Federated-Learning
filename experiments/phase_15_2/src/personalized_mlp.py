"""
Personalized Clinical MLP Baseline Module for Phase 15.2.
Implements:
1. Shared Backbone: ClinicalMLPBackbone (1,001 parameters).
2. Integrated Model: PersonalizedClinicalMLP (1,306 total parameters) matching
   the exact interface of PersonalizedHybridQNNNet for direct empirical comparison.
"""

from typing import Dict, List, Optional, Tuple, Any
import copy
import numpy as np
import torch
import torch.nn as nn

from experiments.phase_15_2.src.personalized_qnn import ClientPersonalizationAdapter


class ClinicalMLPBackbone(nn.Module):
    """Classical MLP backbone with GroupNorm (1,001 parameters)."""

    def __init__(self, input_dim: int = 41, latent_dim: int = 8):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Classical encoder with GroupNorm
        # 41 -> 16 -> GroupNorm(2, 16) -> ReLU -> 16 -> 8 -> Tanh
        # Param count: (41*16 + 16) + (16 + 16) + (16*8 + 8) = 672 + 32 + 136 = 840
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.GroupNorm(num_groups=2, num_channels=16),
            nn.ReLU(),
            nn.Linear(16, latent_dim),
            nn.Tanh()
        )

        # Global classification head: 8 -> 16 -> ReLU -> Dropout(0.2) -> 16 -> 1
        # Param count: (8*16 + 16) + (16*1 + 1) = 144 + 17 = 161
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 1)
        )

    def extract_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts 8-dimensional latent representation."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.extract_latent(x)
        logits = self.head(latent).squeeze(-1)
        return logits


class PersonalizedClinicalMLP(nn.Module):
    """Integrated Personalized MLP combining shared backbone and client adapter (1,306 parameters)."""

    def __init__(
        self,
        input_dim: int = 41,
        latent_dim: int = 8,
        bottleneck_dim: int = 8
    ):
        super().__init__()
        self.backbone = ClinicalMLPBackbone(input_dim=input_dim, latent_dim=latent_dim)
        self.adapter = ClientPersonalizationAdapter(latent_dim=latent_dim, bottleneck_dim=bottleneck_dim)

    def freeze_backbone(self):
        """Freezes all parameters in the shared backbone."""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreezes all parameters in the shared backbone."""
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
        """Forward pass using either global backbone head or client adapter."""
        if not use_adapter:
            return self.backbone(x)
        z = self.backbone.extract_latent(x)
        return self.adapter(z)

    def get_backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone().detach() for k, v in self.backbone.state_dict().items()}

    def load_backbone_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        self.backbone.load_state_dict(state_dict)

    def get_adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone().detach() for k, v in self.adapter.state_dict().items()}

    def load_adapter_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        self.adapter.load_state_dict(state_dict)


def count_mlp_parameters(model: PersonalizedClinicalMLP) -> Dict[str, int]:
    encoder_params = sum(p.numel() for p in model.backbone.encoder.parameters())
    global_head_params = sum(p.numel() for p in model.backbone.head.parameters())
    backbone_total = encoder_params + global_head_params

    bottleneck_params = sum(p.numel() for p in model.adapter.bottleneck.parameters())
    personalized_head_params = sum(p.numel() for p in model.adapter.head.parameters())
    adapter_total = bottleneck_params + personalized_head_params

    return {
        "encoder_params": encoder_params,
        "global_head_params": global_head_params,
        "backbone_total": backbone_total,
        "bottleneck_params": bottleneck_params,
        "personalized_head_params": personalized_head_params,
        "adapter_total": adapter_total,
        "model_total": backbone_total + adapter_total
    }
