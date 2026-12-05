"""
Test 2: Backbone Freezing Test.
Verifies that backbone parameters are strictly non-trainable during adapter-only personalization,
and trainable during federated training and full personalization.
"""

import pytest
import torch
from torch.utils.data import TensorDataset
from experiments.phase_15_2.src.personalized_qnn import PersonalizedHybridQNNNet
from experiments.phase_15_2.src.dp_personalized_trainer import DPPersonalizedTrainer


def test_freezing_unfreezing_methods():
    model = PersonalizedHybridQNNNet()

    # Freeze backbone
    model.freeze_backbone()
    for name, p in model.backbone.named_parameters():
        assert not p.requires_grad, f"Backbone parameter {name} was not frozen"

    # Adapter should still be trainable
    for name, p in model.adapter.named_parameters():
        assert p.requires_grad, f"Adapter parameter {name} should be trainable"

    # Unfreeze backbone
    model.unfreeze_backbone()
    for name, p in model.backbone.named_parameters():
        assert p.requires_grad, f"Backbone parameter {name} was not unfrozen"


def test_trainer_backbone_weights_remain_identical_in_adapter_mode():
    """Verify that during adapter-only training, backbone weights do not change at all."""
    torch.manual_seed(42)
    model = PersonalizedHybridQNNNet()
    trainer = DPPersonalizedTrainer(lr=0.05)

    # Dummy dataset
    X = torch.randn(20, 41)
    y = torch.randint(0, 2, (20,)).float()
    dataset = TensorDataset(X, y)

    # Snapshot backbone weights before adapter training
    backbone_weights_before = {
        k: v.clone() for k, v in model.backbone.state_dict().items()
    }
    adapter_weights_before = {
        k: v.clone() for k, v in model.adapter.state_dict().items()
    }

    # Train 2 epochs in adapter mode
    for _ in range(2):
        trainer.train_epoch(
            model=model,
            dataset=dataset,
            training_target="adapter",
            noise_multiplier=0.0
        )

    # Verify backbone weights are 100% identical
    for k, v in model.backbone.state_dict().items():
        assert torch.allclose(v, backbone_weights_before[k]), f"Backbone weight {k} changed during adapter-only training!"

    # Verify adapter weights DID change (learned something)
    adapter_changed = False
    for k, v in model.adapter.state_dict().items():
        if not torch.allclose(v, adapter_weights_before[k]):
            adapter_changed = True
            break
    assert adapter_changed, "Adapter weights should have been updated during training!"
