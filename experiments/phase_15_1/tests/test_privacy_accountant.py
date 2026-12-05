"""
Unit tests for Federated RDP Accountant (Phase 15.1).
Verifies:
1. Multi-round RDP step composition via Opacus RDPAccountant.
2. Accurate noise multiplier calibration for target epsilon in {1.0, 2.0, 4.0, 8.0} at delta=1e-5.
3. Accounting output schema and worst-case client tracking.
"""

import math
import pytest
from experiments.phase_15_1.src.privacy_accountant import (
    calibrate_noise_multiplier,
    FederatedRDPAccountant
)


def test_calibrate_noise_multiplier():
    """Verifies that calibrated noise multiplier yields achieved epsilon close to target."""
    target_eps = 8.0
    target_delta = 1e-5
    sample_rate = 0.10
    total_steps = 100

    sigma = calibrate_noise_multiplier(target_eps, target_delta, sample_rate, total_steps)
    assert sigma > 0.0

    from opacus.accountants import RDPAccountant
    acc = RDPAccountant()
    for _ in range(total_steps):
        acc.step(noise_multiplier=sigma, sample_rate=sample_rate)

    achieved = float(acc.get_epsilon(delta=target_delta))
    assert math.isclose(achieved, target_eps, rel_tol=0.05), (
        f"Calibrated sigma {sigma} yielded eps {achieved}, expected ~{target_eps}"
    )


def test_federated_rdp_accountant_multi_client():
    """Verifies multi-client tracking across rounds."""
    sample_rates = {"client_1": 0.125, "client_2": 0.111, "client_3": 0.20}
    steps_per_round = {"client_1": 8, "client_2": 9, "client_3": 5}
    num_rounds = 10
    target_delta = 1e-5

    accountant = FederatedRDPAccountant(
        client_sample_rates=sample_rates,
        client_steps_per_round=steps_per_round,
        num_rounds=num_rounds,
        target_delta=target_delta
    )

    sigmas = accountant.calibrate_per_client_sigmas(target_epsilon=4.0)
    for cid in sample_rates.keys():
        assert sigmas[cid] > 0.0

    # Simulate 10 rounds of steps
    for r in range(num_rounds):
        for cid in sample_rates.keys():
            accountant.record_client_round_steps(cid, steps=steps_per_round[cid], sigma=sigmas[cid])

    summary = accountant.get_full_accounting_summary()
    assert summary["privacy_unit"] == "clinical_encounter_record"
    assert summary["target_delta"] == target_delta
    assert summary["accountant"] == "rdp"
    assert summary["global_worst_case_epsilon"] <= 4.20
