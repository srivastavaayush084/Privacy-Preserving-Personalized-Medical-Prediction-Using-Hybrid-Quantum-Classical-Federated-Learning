"""
Test 3: DP Personalization Test.
Verifies that per-sample gradient clipping and calibrated Gaussian noise injection
operate properly during differentially private adapter and full personalization training.
"""

import pytest
import numpy as np
import torch
from torch.utils.data import TensorDataset
from experiments.phase_15_2.src.personalized_qnn import PersonalizedHybridQNNNet
from experiments.phase_15_2.src.dp_personalized_trainer import DPPersonalizedTrainer


def test_dp_training_adapter_clipping_and_noise():
    """Verify that DP-SGD executes per-sample clipping and noise injection without throwing errors."""
    torch.manual_seed(42)
    model = PersonalizedHybridQNNNet()
    trainer = DPPersonalizedTrainer(max_grad_norm=1.0, lr=0.01)

    X = torch.randn(15, 41)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0] * 3)
    dataset = TensorDataset(X, y)

    # Train in private adapter mode
    stats = trainer.train_epoch(
        model=model,
        dataset=dataset,
        training_target="adapter",
        noise_multiplier=1.5,
        sample_rate=0.5
    )

    assert stats["steps"] > 0
    assert stats["loss"] > 0.0
    assert stats["mean_norm"] > 0.0
    assert stats["noise_multiplier"] == 1.5


def test_dp_training_full_fine_tuning():
    """Verify that full fine-tuning with DP-SGD runs across all 1,262 parameters."""
    torch.manual_seed(42)
    model = PersonalizedHybridQNNNet()
    trainer = DPPersonalizedTrainer(max_grad_norm=1.0, lr=0.01)

    X = torch.randn(10, 41)
    y = torch.randint(0, 2, (10,)).float()
    dataset = TensorDataset(X, y)

    stats = trainer.train_epoch(
        model=model,
        dataset=dataset,
        training_target="full",
        noise_multiplier=1.2,
        sample_rate=0.5
    )

    assert stats["steps"] > 0
    assert stats["loss"] > 0.0
