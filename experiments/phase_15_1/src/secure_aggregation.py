"""
Secure Aggregation Module for Phase 15.1.
Implements multi-round Bonawitz-style Secure Aggregation with Shamir threshold secret sharing,
pairwise zero-sum masking, private blinding masks, and dropout reconciliation.
Quantifies communication bytes and reconstruction error (RMSE and Max Error).
"""

import copy
import math
from typing import Dict, List, Optional, Set, Tuple, Any
import numpy as np
import torch

from src.privacy.secure_aggregation_v2 import SecureAggregationV2, ShamirSecretSharingSimulator


class FederatedSecureAggregationHandler:
    """Manages secure aggregation protocol for federated QNN parameter deltas (957 parameters)."""

    def __init__(
        self,
        client_ids: List[str],
        threshold_ratio: float = 0.60,
        random_seed: int = 42
    ):
        self.client_ids = client_ids
        self.n = len(client_ids)
        self.threshold = max(2, int(math.ceil(self.n * threshold_ratio)))
        self.seed = random_seed
        self.secagg = SecureAggregationV2(
            client_ids=client_ids,
            threshold_ratio=threshold_ratio,
            random_seed=random_seed
        )

    def execute_round_aggregation(
        self,
        client_deltas: Dict[str, Dict[str, torch.Tensor]],
        client_weights: Optional[Dict[str, float]] = None,
        dropped_client_ids: Optional[Set[str]] = None
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """Executes full 4-round secure aggregation on client parameter deltas.
        
        Args:
            client_deltas: Dict mapping client_id -> state_dict of parameter deltas.
            client_weights: Optional sample weight w_k per client (sum w_k = 1.0).
            dropped_client_ids: Set of client_ids that drop out before unmasking.
            
        Returns:
            Tuple of:
                - Reconstructed aggregated parameter deltas Dict[str, torch.Tensor]
                - Metrics dict (reconstruction_rmse, max_abs_error, payload_bytes, client_upload_bytes)
        """
        if dropped_client_ids is None:
            dropped_client_ids = set()

        surviving_cids = [cid for cid in self.client_ids if cid not in dropped_client_ids]
        if len(surviving_cids) < self.threshold:
            raise RuntimeError(
                f"Aggregation aborted: {len(surviving_cids)} surviving clients is below threshold {self.threshold}."
            )

        # Scale deltas by client weights if provided
        # If client_weights provided: w_k * Delta w_k
        weighted_updates = {}
        if client_weights is not None:
            # Re-normalize weights among surviving clients if any dropped out
            weight_sum = sum(client_weights[cid] for cid in surviving_cids)
            for cid, delta_dict in client_deltas.items():
                w_norm = client_weights[cid] / weight_sum if cid in surviving_cids else 0.0
                weighted_updates[cid] = {
                    k: (v * w_norm).clone() if v.dtype in (torch.float32, torch.float64) else v.clone()
                    for k, v in delta_dict.items()
                }
        else:
            weighted_updates = client_deltas

        # Compute ground-truth plaintext sum for verification
        plaintext_sum = {}
        for k, v in next(iter(client_deltas.values())).items():
            if v.dtype in (torch.float32, torch.float64):
                plaintext_sum[k] = torch.zeros_like(v)
            else:
                plaintext_sum[k] = v.clone()

        for cid in surviving_cids:
            for k, v in weighted_updates[cid].items():
                if v.dtype in (torch.float32, torch.float64):
                    plaintext_sum[k] += v

        # Execute protocol:
        # Round 0 & 1: Setup keys and Shamir secret shares
        self.secagg.setup_keys_and_shares()

        # Round 2: Mask client updates
        masked_updates = self.secagg.mask_client_updates(
            raw_updates=weighted_updates,
            dropped_client_ids=dropped_client_ids
        )

        # Round 3 & 4: Server aggregation with dropout reconciliation
        # Note: SecAggV2 divides by n_surviving in its default average function.
        # Here, to get the exact weighted sum, we multiply back by len(surviving_cids).
        reconstructed_avg = self.secagg.server_aggregate_with_dropout_resolution(
            masked_updates=masked_updates,
            all_client_ids=self.client_ids,
            dropped_client_ids=dropped_client_ids
        )

        reconstructed_sum = {}
        n_surviving = float(len(surviving_cids))
        for k, v in reconstructed_avg.items():
            if v.dtype in (torch.float32, torch.float64):
                reconstructed_sum[k] = v * n_surviving
            else:
                reconstructed_sum[k] = v.clone()

        # Measure reconstruction error against plaintext sum
        squared_errors = []
        abs_errors = []
        for k in plaintext_sum.keys():
            if plaintext_sum[k].dtype in (torch.float32, torch.float64):
                diff = (reconstructed_sum[k] - plaintext_sum[k]).numpy()
                squared_errors.extend((diff ** 2).flatten().tolist())
                abs_errors.extend(np.abs(diff).flatten().tolist())

        rmse = float(np.sqrt(np.mean(squared_errors))) if squared_errors else 0.0
        max_error = float(np.max(abs_errors)) if abs_errors else 0.0

        # Calculate communication payload sizes (957 float32 parameters = 3,828 bytes)
        raw_param_bytes = sum(v.numel() * 4 for v in plaintext_sum.values() if v.dtype in (torch.float32, torch.float64))
        # Masked update payload: raw_param_bytes
        # Shamir share size: 8 bytes per share
        blinding_shares_bytes = self.n * 8
        pairwise_shares_bytes = (self.n - 1) * self.threshold * 8
        total_upload_per_client = raw_param_bytes + blinding_shares_bytes + pairwise_shares_bytes
        total_download_per_client = raw_param_bytes

        metrics = {
            "reconstruction_rmse": rmse,
            "max_abs_error": max_error,
            "surviving_clients": len(surviving_cids),
            "dropped_clients": len(dropped_client_ids),
            "raw_update_bytes_per_client": raw_param_bytes,
            "secagg_upload_bytes_per_client": total_upload_per_client,
            "secagg_download_bytes_per_client": total_download_per_client,
            "secagg_overhead_percent": float(((total_upload_per_client - raw_param_bytes) / raw_param_bytes) * 100.0)
        }

        return reconstructed_sum, metrics
