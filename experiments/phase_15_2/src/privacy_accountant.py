"""
Multi-Phase Privacy Accounting and Calibration Module for Phase 15.2.
Implements multi-phase Rényi Differential Privacy (RDP) accounting via Opacus RDPAccountant.
Tracks cumulative privacy expenditure across:
Phase 1: Multi-round Federated Learning on private client dataset D_k.
Phase 2: Local Personalization training on private client dataset D_k.
Accounts for sequential composition over identical local client partitions.
"""

import math
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from opacus.accountants import RDPAccountant


def calibrate_multiphase_noise_multiplier(
    target_epsilon: float,
    target_delta: float,
    sample_rate: float,
    fed_steps: int,
    adapt_steps: int
) -> float:
    """Finds uniform noise multiplier sigma such that RDP(fed_steps) + RDP(adapt_steps) <= target_epsilon.
    
    Args:
        target_epsilon: Target epsilon bound.
        target_delta: Target delta bound (e.g. 1e-5).
        sample_rate: Poisson inclusion probability q.
        fed_steps: Total optimizer steps in federated phase.
        adapt_steps: Total optimizer steps in personalization phase.
        
    Returns:
        Calibrated noise multiplier sigma.
    """
    if math.isinf(target_epsilon) or target_epsilon >= 100.0:
        return 0.0

    total_steps = fed_steps + adapt_steps
    if total_steps == 0:
        return 0.0

    low = 0.01
    high = 50.0
    for _ in range(45):
        mid = (low + high) / 2.0
        acc = RDPAccountant()
        # Phase 1: Federated steps
        for _ in range(fed_steps):
            acc.step(noise_multiplier=mid, sample_rate=sample_rate)
        # Phase 2: Adaptation steps
        for _ in range(adapt_steps):
            acc.step(noise_multiplier=mid, sample_rate=sample_rate)

        cur_eps = acc.get_epsilon(delta=target_delta)
        if cur_eps > target_epsilon:
            low = mid
        else:
            high = mid
        if abs(high - low) < 1e-3:
            break

    return float(mid)


class MultiPhaseRDPAccountant:
    """Tracks per-client and global privacy expenditure across both federated and personalization phases."""

    def __init__(
        self,
        client_sample_rates: Dict[str, float],
        client_steps_per_round: Dict[str, int],
        num_rounds: int = 10,
        adapter_epochs: int = 5,
        target_delta: float = 1e-5
    ):
        self.client_sample_rates = client_sample_rates
        self.client_steps_per_round = client_steps_per_round
        self.num_rounds = num_rounds
        self.adapter_epochs = adapter_epochs
        self.target_delta = target_delta

        # Total steps per client
        self.fed_steps: Dict[str, int] = {
            cid: client_steps_per_round[cid] * num_rounds for cid in client_sample_rates
        }
        self.adapt_steps: Dict[str, int] = {
            cid: client_steps_per_round[cid] * adapter_epochs for cid in client_sample_rates
        }
        self.total_steps: Dict[str, int] = {
            cid: self.fed_steps[cid] + self.adapt_steps[cid] for cid in client_sample_rates
        }

        # Trackers
        self.accountants: Dict[str, RDPAccountant] = {
            cid: RDPAccountant() for cid in client_sample_rates
        }
        self.fed_sigmas: Dict[str, float] = {cid: 0.0 for cid in client_sample_rates}
        self.adapt_sigmas: Dict[str, float] = {cid: 0.0 for cid in client_sample_rates}

    def calibrate_uniform_sigma(self, target_epsilon: float) -> Tuple[float, Dict[str, float]]:
        """Calibrates uniform sigma across all clients and phases ensuring global worst-case epsilon <= target_epsilon."""
        if math.isinf(target_epsilon) or target_epsilon >= 100.0:
            self.fed_sigmas = {cid: 0.0 for cid in self.client_sample_rates}
            self.adapt_sigmas = {cid: 0.0 for cid in self.client_sample_rates}
            return 0.0, {cid: float("inf") for cid in self.client_sample_rates}

        low = 0.01
        high = 50.0
        for _ in range(45):
            mid = (low + high) / 2.0
            max_eps = 0.0
            for cid in self.client_sample_rates:
                acc = RDPAccountant()
                for _ in range(self.fed_steps[cid] + self.adapt_steps[cid]):
                    acc.step(noise_multiplier=mid, sample_rate=self.client_sample_rates[cid])
                cur_eps = acc.get_epsilon(delta=self.target_delta)
                if cur_eps > max_eps:
                    max_eps = cur_eps

            if max_eps > target_epsilon:
                low = mid
            else:
                high = mid
            if abs(high - low) < 1e-3:
                break

        uniform_sigma = float(mid)
        self.fed_sigmas = {cid: uniform_sigma for cid in self.client_sample_rates}
        self.adapt_sigmas = {cid: uniform_sigma for cid in self.client_sample_rates}

        # Compute resulting epsilons
        achieved_epsilons = {}
        for cid in self.client_sample_rates:
            acc = RDPAccountant()
            for _ in range(self.fed_steps[cid] + self.adapt_steps[cid]):
                acc.step(noise_multiplier=uniform_sigma, sample_rate=self.client_sample_rates[cid])
            achieved_epsilons[cid] = float(acc.get_epsilon(delta=self.target_delta))

        return uniform_sigma, achieved_epsilons

    def record_step(self, client_id: str, phase: str, noise_multiplier: float):
        """Records an executed optimizer step in the client's accountant.
        
        Args:
            client_id: Client identifier.
            phase: 'federated' or 'personalization'.
            noise_multiplier: Applied noise multiplier.
        """
        if noise_multiplier > 0.0:
            q = self.client_sample_rates[client_id]
            self.accountants[client_id].step(noise_multiplier=noise_multiplier, sample_rate=q)

    def get_client_epsilon(self, client_id: str) -> float:
        """Returns achieved epsilon for a specific client at target delta."""
        return float(self.accountants[client_id].get_epsilon(delta=self.target_delta))

    def get_summary(self) -> Dict[str, Any]:
        """Returns full multi-phase privacy accounting summary."""
        summary = {
            "target_delta": self.target_delta,
            "clients": {}
        }
        all_eps = []
        for cid in self.client_sample_rates:
            eps = self.get_client_epsilon(cid)
            all_eps.append(eps)
            summary["clients"][cid] = {
                "sample_rate": self.client_sample_rates[cid],
                "fed_steps": self.fed_steps[cid],
                "adapt_steps": self.adapt_steps[cid],
                "total_steps": self.total_steps[cid],
                "fed_sigma": self.fed_sigmas.get(cid, 0.0),
                "adapt_sigma": self.adapt_sigmas.get(cid, 0.0),
                "achieved_epsilon": eps
            }
        summary["worst_case_epsilon"] = max(all_eps) if all_eps else 0.0
        summary["best_case_epsilon"] = min(all_eps) if all_eps else 0.0
        summary["mean_epsilon"] = float(np.mean(all_eps)) if all_eps else 0.0
        return summary
