"""
Test 1: Client Adapter Isolation Test.
Verifies that client adapter parameters are strictly local, independent across clients,
and never leaked or aggregated during federated backbone updates.
"""

import pytest
import torch
from experiments.phase_15_2.src.personalized_qnn import (
    PersonalizedHybridQNNNet,
    count_personalized_parameters,
    compute_backbone_deltas,
    apply_backbone_deltas
)


def test_parameter_counts():
    """Verify exact parameter counts: backbone=957, adapter=305, total=1,262."""
    model = PersonalizedHybridQNNNet()
    counts = count_personalized_parameters(model)

    assert counts["backbone_total"] == 957, f"Expected 957 backbone params, got {counts['backbone_total']}"
    assert counts["adapter_total"] == 305, f"Expected 305 adapter params, got {counts['adapter_total']}"
    assert counts["model_total"] == 1262, f"Expected 1262 total params, got {counts['model_total']}"


def test_adapter_isolation_during_aggregation():
    """Verify that delta computation and aggregation only affect backbone parameters, leaving adapters untouched."""
    global_model = PersonalizedHybridQNNNet()
    client1_model = PersonalizedHybridQNNNet()
    client2_model = PersonalizedHybridQNNNet()

    # Give clients different adapter parameters
    with torch.no_grad():
        for p in client1_model.adapter.parameters():
            p.add_(1.0)
        for p in client2_model.adapter.parameters():
            p.add_(2.0)

    # Save original adapter states
    c1_adapter_before = {k: v.clone() for k, v in client1_model.adapter.state_dict().items()}
    c2_adapter_before = {k: v.clone() for k, v in client2_model.adapter.state_dict().items()}

    # Compute backbone deltas
    global_backbone_state = global_model.get_backbone_state_dict()
    d1 = compute_backbone_deltas(client1_model.get_backbone_state_dict(), global_backbone_state)
    d2 = compute_backbone_deltas(client2_model.get_backbone_state_dict(), global_backbone_state)

    # Aggregate deltas (FedAvg 50/50)
    agg_deltas = {k: 0.5 * (d1[k] + d2[k]) for k in d1}
    apply_backbone_deltas(global_model.backbone, agg_deltas)

    # Re-distribute backbone to clients
    new_global_backbone = global_model.get_backbone_state_dict()
    client1_model.load_backbone_state_dict(new_global_backbone)
    client2_model.load_backbone_state_dict(new_global_backbone)

    # Verify adapter states are 100% untouched
    for k, v in client1_model.adapter.state_dict().items():
        assert torch.allclose(v, c1_adapter_before[k]), f"Client 1 adapter parameter {k} was corrupted during aggregation"
    for k, v in client2_model.adapter.state_dict().items():
        assert torch.allclose(v, c2_adapter_before[k]), f"Client 2 adapter parameter {k} was corrupted during aggregation"
