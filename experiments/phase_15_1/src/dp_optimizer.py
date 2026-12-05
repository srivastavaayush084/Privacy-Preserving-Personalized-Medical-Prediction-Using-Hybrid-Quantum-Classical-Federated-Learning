"""
DP-SGD Optimizer and Local Training Engine for Phase 15.1.
Implements exact per-sample gradient computation, L2 clipping (norm <= C),
calibrated Gaussian noise injection (N(0, sigma^2 C^2 I)), and fixed
expected batch size normalization matching formal RDP accounting.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from opacus.utils.uniform_sampler import UniformWithReplacementSampler


class LocalDPSGDTrainer:
    """Executes local DP-SGD training on client data."""

    def __init__(
        self,
        max_grad_norm: float = 1.0,
        nominal_batch_size: int = 32,
        lr: float = 0.01,
        device: str = "cpu"
    ):
        self.max_grad_norm = max_grad_norm
        self.nominal_batch_size = nominal_batch_size
        self.lr = lr
        self.device = torch.device(device)

    def train_epoch(
        self,
        model: nn.Module,
        dataset: TensorDataset,
        noise_multiplier: float = 0.0,
        sample_rate: Optional[float] = None,
        pos_weight: Optional[float] = None
    ) -> Dict[str, Any]:
        """Runs 1 local epoch of (DP-)SGD on the client's dataset.
        
        Args:
            model: Client model to update.
            dataset: Client TensorDataset (X, y).
            noise_multiplier: sigma for DP Gaussian noise. If 0.0, non-private SGD.
            sample_rate: Poisson inclusion probability q. If None, q = nominal_batch_size / N.
            pos_weight: Optional class imbalance weighting factor.
            
        Returns:
            Dict containing step count, total loss, mean sample norm, and clipped norm.
        """
        N = len(dataset)
        if N == 0:
            return {"steps": 0, "loss": 0.0, "mean_norm": 0.0}

        steps_per_epoch = max(1, int(np.ceil(N / self.nominal_batch_size)))
        if sample_rate is None:
            sample_rate = float(1.0 / steps_per_epoch)

        expected_batch_size = float(N * sample_rate)

        # Loss criterion
        if pos_weight is not None:
            pw_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr, momentum=0.9)

        # Safe collate for Poisson sampler
        def safe_collate(batch):
            if len(batch) == 0:
                dim = dataset[0][0].shape[0] if len(dataset) > 0 else 41
                return torch.empty((0, dim), dtype=torch.float32), torch.empty((0,), dtype=torch.float32)
            return torch.utils.data.dataloader.default_collate(batch)

        sampler = UniformWithReplacementSampler(num_samples=N, sample_rate=sample_rate)
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=safe_collate)

        params = [p for p in model.parameters() if p.requires_grad]

        model.train()
        total_epoch_loss = 0.0
        total_samples_processed = 0
        step_count = 0
        sample_norms = []

        for bx, by in loader:
            step_count += 1
            B = len(bx)
            optimizer.zero_grad()

            if noise_multiplier == 0.0:
                # Fast batched standard SGD for non-private baseline
                if B > 0:
                    bx, by = bx.to(self.device), by.to(self.device)
                    out = model(bx)
                    loss = criterion(out, by)
                    total_epoch_loss += loss.item() * B
                    total_samples_processed += B
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                    optimizer.step()
            else:
                # Exact per-sample gradient computation and L2 clipping for DP-SGD
                accum_grads = [torch.zeros_like(p) for p in params]
                if B > 0:
                    bx, by = bx.to(self.device), by.to(self.device)
                    batch_loss = 0.0

                    for i in range(B):
                        xi = bx[i : i + 1]
                        yi = by[i : i + 1]
                        out_i = model(xi)
                        loss_i = criterion(out_i, yi)
                        batch_loss += loss_i.item()

                        sample_grads = torch.autograd.grad(loss_i, params, retain_graph=False)
                        sample_norm = torch.sqrt(sum(torch.sum(g ** 2) for g in sample_grads)).item()
                        sample_norms.append(sample_norm)

                        clip_factor = min(1.0, self.max_grad_norm / (sample_norm + 1e-8))
                        for acc_g, g in zip(accum_grads, sample_grads):
                            acc_g.add_(g * clip_factor)

                    total_epoch_loss += batch_loss
                    total_samples_processed += B

                # Differentially private gradient update: add noise and normalize by expected batch size
                for acc_g, p in zip(accum_grads, params):
                    noise = torch.randn_like(acc_g) * (noise_multiplier * self.max_grad_norm)
                    p.grad = (acc_g + noise) / expected_batch_size
                optimizer.step()

        avg_loss = total_epoch_loss / max(1, total_samples_processed)
        mean_norm = float(np.mean(sample_norms)) if sample_norms else 0.0

        return {
            "steps": step_count,
            "samples_processed": total_samples_processed,
            "epoch_loss": float(avg_loss),
            "mean_sample_norm": mean_norm,
            "sample_rate": sample_rate,
            "expected_batch_size": expected_batch_size,
            "noise_multiplier": noise_multiplier
        }
