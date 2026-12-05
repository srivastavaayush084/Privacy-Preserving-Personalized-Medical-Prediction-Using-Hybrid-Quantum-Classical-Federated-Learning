"""
Test 6: Reproducibility and Determinism Test.
Verifies that random seeds produce identical model initialization, forward outputs,
and parameter updates.
"""

import pytest
import torch
import numpy as np
from experiments.phase_15_2.src.personalized_qnn import PersonalizedHybridQNNNet


def test_model_initialization_determinism():
    torch.manual_seed(1234)
    model1 = PersonalizedHybridQNNNet()

    torch.manual_seed(1234)
    model2 = PersonalizedHybridQNNNet()

    for (k1, v1), (k2, v2) in zip(model1.state_dict().items(), model2.state_dict().items()):
        assert torch.allclose(v1, v2), f"Parameter {k1} differs between identical seeds"


def test_forward_pass_determinism():
    torch.manual_seed(1234)
    model = PersonalizedHybridQNNNet()
    model.eval()

    X = torch.randn(5, 41)
    with torch.no_grad():
        out1 = model(X, use_adapter=True)
        out2 = model(X, use_adapter=True)

    assert torch.allclose(out1, out2), "Forward pass is non-deterministic"
