"""
Test 4: Privacy Composition Test.
Verifies multi-phase RDP composition across federated rounds and personalization epochs.
"""

import pytest
import math
from opacus.accountants import RDPAccountant
from experiments.phase_15_2.src.privacy_accountant import (
    MultiPhaseRDPAccountant,
    calibrate_multiphase_noise_multiplier
)


def test_multiphase_rdp_monotonicity():
    """Verify that cumulative privacy loss strictly increases with more adaptation steps."""
    q = 0.1
    sigma = 1.0
    delta = 1e-5

    acc = RDPAccountant()
    # Federated phase: 5 steps
    for _ in range(5):
        acc.step(noise_multiplier=sigma, sample_rate=q)
    eps_fed = acc.get_epsilon(delta=delta)

    # Personalization phase: 5 steps
    for _ in range(5):
        acc.step(noise_multiplier=sigma, sample_rate=q)
    eps_total = acc.get_epsilon(delta=delta)

    assert eps_total > eps_fed, f"Total epsilon ({eps_total}) must be strictly greater than federated epsilon ({eps_fed})"


def test_multiphase_calibration_accuracy():
    """Verify that calibrate_multiphase_noise_multiplier correctly achieves target epsilon within tolerance."""
    target_eps = 4.0
    target_delta = 1e-5
    sample_rate = 0.1
    fed_steps = 10
    adapt_steps = 5

    sigma = calibrate_multiphase_noise_multiplier(
        target_epsilon=target_eps,
        target_delta=target_delta,
        sample_rate=sample_rate,
        fed_steps=fed_steps,
        adapt_steps=adapt_steps
    )

    acc = RDPAccountant()
    for _ in range(fed_steps + adapt_steps):
        acc.step(noise_multiplier=sigma, sample_rate=sample_rate)

    achieved_eps = acc.get_epsilon(delta=target_delta)
    assert abs(achieved_eps - target_eps) < 0.10, f"Calibrated sigma {sigma} yielded eps {achieved_eps}, expected {target_eps}"


def test_multiphase_accountant_class():
    """Verify MultiPhaseRDPAccountant methods and summary."""
    sample_rates = {"c1": 0.1, "c2": 0.15}
    steps_per_round = {"c1": 3, "c2": 2}

    accountant = MultiPhaseRDPAccountant(
        client_sample_rates=sample_rates,
        client_steps_per_round=steps_per_round,
        num_rounds=5,
        adapter_epochs=2,
        target_delta=1e-5
    )

    sigma, eps_dict = accountant.calibrate_uniform_sigma(target_epsilon=8.0)
    assert sigma > 0.0
    for cid in sample_rates:
        assert eps_dict[cid] <= 8.05
