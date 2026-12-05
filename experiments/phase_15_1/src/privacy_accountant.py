"""
Privacy Accounting and Noise Calibration Module for Phase 15.1.
Implements multi-round Rényi Differential Privacy (RDP) accounting via Opacus RDPAccountant.
Tracks per-client privacy expenditure across all local steps and communication rounds.
Computes per-client and global worst-case epsilon at target delta = 1e-5.
"""

import math
from typing import Dict, List, Optional, Tuple, Any
from opacus.accountants import RDPAccountant


def calibrate_noise_multiplier(
    target_epsilon: float,
    target_delta: float,
    sample_rate: float,
    total_steps: int
) -> float:
    """Calculates exact noise multiplier sigma for target (epsilon, delta) via Opacus RDPAccountant."""
    if math.isinf(target_epsilon) or target_epsilon >= 100.0:
        return 0.0

    try:
        from opacus.accountants.utils import get_noise_multiplier
        sigma = get_noise_multiplier(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            sample_rate=sample_rate,
            steps=total_steps
        )
        return float(sigma)
    except Exception:
        # Robust binary search fallback
        low = 0.01
        high = 50.0
        for _ in range(40):
            mid = (low + high) / 2.0
            acc = RDPAccountant()
            for _ in range(total_steps):
                acc.step(noise_multiplier=mid, sample_rate=sample_rate)
            cur_eps = acc.get_epsilon(delta=target_delta)
            if cur_eps > target_epsilon:
                low = mid
            else:
                high = mid
            if abs(high - low) < 1e-3:
                break
        return float(mid)


class FederatedRDPAccountant:
    """Tracks per-client and global RDP privacy expenditure across communication rounds."""

    def __init__(
        self,
        client_sample_rates: Dict[str, float],
        client_steps_per_round: Dict[str, int],
        num_rounds: int = 10,
        target_delta: float = 1e-5
    ):
        self.client_sample_rates = client_sample_rates
        self.client_steps_per_round = client_steps_per_round
        self.num_rounds = num_rounds
        self.target_delta = target_delta

        self.accountants: Dict[str, RDPAccountant] = {
            cid: RDPAccountant() for cid in client_sample_rates.keys()
        }
        self.client_sigmas: Dict[str, float] = {}
        self.step_history: Dict[str, int] = {cid: 0 for cid in client_sample_rates.keys()}

    def calibrate_uniform_sigma(self, target_epsilon: float) -> Dict[str, float]:
        """Calibrates client noise multipliers so all clients achieve at most target_epsilon."""
        if math.isinf(target_epsilon) or target_epsilon >= 100.0:
            self.client_sigmas = {cid: 0.0 for cid in self.client_sample_rates.keys()}
            return self.client_sigmas

        # Find worst-case client (highest sample_rate * total_steps)
        # to ensure global worst-case epsilon <= target_epsilon
        worst_cid = max(
            self.client_sample_rates.keys(),
            key=lambda cid: self.client_sample_rates[cid] * (self.client_steps_per_round[cid] * self.num_rounds)
        )
        worst_sample_rate = self.client_sample_rates[worst_cid]
        worst_total_steps = self.client_steps_per_round[worst_cid] * self.num_rounds

        uniform_sigma = calibrate_noise_multiplier(
            target_epsilon=target_epsilon,
            target_delta=self.target_delta,
            sample_rate=worst_sample_rate,
            total_steps=worst_total_steps
        )

        self.client_sigmas = {cid: uniform_sigma for cid in self.client_sample_rates.keys()}
        return self.client_sigmas

    def calibrate_per_client_sigmas(self, target_epsilon: float) -> Dict[str, float]:
        """Calibrates individual noise multiplier per client so each exactly achieves target_epsilon."""
        if math.isinf(target_epsilon) or target_epsilon >= 100.0:
            self.client_sigmas = {cid: 0.0 for cid in self.client_sample_rates.keys()}
            return self.client_sigmas

        for cid, q in self.client_sample_rates.items():
            tot_steps = self.client_steps_per_round[cid] * self.num_rounds
            sigma = calibrate_noise_multiplier(
                target_epsilon=target_epsilon,
                target_delta=self.target_delta,
                sample_rate=q,
                total_steps=tot_steps
            )
            self.client_sigmas[cid] = sigma

        return self.client_sigmas

    def record_client_round_steps(self, client_id: str, steps: int, sigma: float):
        """Records local steps executed by a client during one federated round."""
        q = self.client_sample_rates[client_id]
        acc = self.accountants[client_id]
        if sigma > 0.0:
            for _ in range(steps):
                acc.step(noise_multiplier=sigma, sample_rate=q)
        self.step_history[client_id] += steps

    def get_client_epsilon(self, client_id: str) -> float:
        """Returns achieved epsilon for a specific client."""
        if self.step_history[client_id] == 0 or self.client_sigmas.get(client_id, 0.0) == 0.0:
            return float("inf")
        return float(self.accountants[client_id].get_epsilon(delta=self.target_delta))

    def get_worst_case_epsilon(self) -> float:
        """Returns maximum achieved epsilon across all participating clients."""
        epsilons = [self.get_client_epsilon(cid) for cid in self.accountants.keys()]
        if any(math.isinf(e) for e in epsilons):
            return float("inf")
        return max(epsilons)

    def get_full_accounting_summary(self) -> Dict[str, Any]:
        """Returns comprehensive privacy accounting structure matching Section 10."""
        client_summary = {}
        for cid in self.accountants.keys():
            achieved_eps = self.get_client_epsilon(cid)
            client_summary[cid] = {
                "sample_rate": round(float(self.client_sample_rates[cid]), 6),
                "steps_per_round": int(self.client_steps_per_round[cid]),
                "total_steps_executed": int(self.step_history[cid]),
                "noise_multiplier": round(float(self.client_sigmas.get(cid, 0.0)), 4),
                "achieved_epsilon": round(float(achieved_eps), 4) if not math.isinf(achieved_eps) else "Infinity",
                "achieved_delta": float(self.target_delta)
            }

        worst_eps = self.get_worst_case_epsilon()
        return {
            "privacy_unit": "clinical_encounter_record",
            "target_delta": float(self.target_delta),
            "clipping_norm": 1.0,
            "poisson_subsampling": True,
            "accountant": "rdp",
            "clients": client_summary,
            "global_worst_case_epsilon": round(float(worst_eps), 4) if not math.isinf(worst_eps) else "Infinity"
        }
