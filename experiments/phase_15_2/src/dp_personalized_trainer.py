"""
DP-SGD Training Engine for Personalized Federated Learning (Phase 15.2).
Implements per-sample gradient clipping (norm <= C=1.0), Poisson subsampling,
calibrated Gaussian noise injection, and expected batch size normalization
for:
1. Federated backbone training (adapter frozen/unused).
2. Adapter-only personalization (backbone frozen, 305 adapter params trained).
3. Full personalized fine-tuning (all 1,262 params trained).
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from opacus.utils.uniform_sampler import UniformWithReplacementSampler


class DPPersonalizedTrainer:
    """Executes private or non-private training for both federated rounds and personalization."""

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
        training_target: str = "backbone",  # "backbone", "adapter", or "full"
        noise_multiplier: float = 0.0,
        sample_rate: Optional[float] = None,
        lr: Optional[float] = None,
        pos_weight: Optional[float] = None
    ) -> Dict[str, Any]:
        """Runs 1 training epoch on the given dataset.
        
        Args:
            model: PersonalizedHybridQNNNet or PersonalizedClinicalMLP.
            dataset: Client TensorDataset (X, y).
            training_target: "backbone" (federated phase), "adapter" (adapter only), or "full" (fine-tune all).
            noise_multiplier: sigma for Gaussian noise (0.0 for non-private).
            sample_rate: Poisson inclusion probability q.
            lr: Specific learning rate (defaults to self.lr).
            pos_weight: Optional class imbalance weighting factor.
            
        Returns:
            Dict containing step count, total loss, and gradient statistics.
        """
        N = len(dataset)
        if N == 0:
            return {"steps": 0, "loss": 0.0, "mean_norm": 0.0}

        effective_lr = lr if lr is not None else self.lr
        steps_per_epoch = max(1, int(np.ceil(N / self.nominal_batch_size)))
        if sample_rate is None:
            sample_rate = float(1.0 / steps_per_epoch)

        expected_batch_size = float(N * sample_rate)

        # Set trainable parameters and forward mode based on training_target
        if training_target == "backbone":
            # Federated phase: train backbone, adapter unused
            if hasattr(model, "unfreeze_backbone"):
                model.unfreeze_backbone()
            if hasattr(model, "freeze_adapter"):
                model.freeze_adapter()
            use_adapter_forward = False
            trainable_params = [p for p in model.backbone.parameters() if p.requires_grad]
        elif training_target == "adapter":
            # Adapter-only personalization: backbone frozen, adapter trained
            if hasattr(model, "freeze_backbone"):
                model.freeze_backbone()
            if hasattr(model, "unfreeze_adapter"):
                model.unfreeze_adapter()
            use_adapter_forward = True
            trainable_params = [p for p in model.adapter.parameters() if p.requires_grad]
        elif training_target == "full":
            # Full personalization: fine-tune backbone and adapter
            if hasattr(model, "unfreeze_backbone"):
                model.unfreeze_backbone()
            if hasattr(model, "unfreeze_adapter"):
                model.unfreeze_adapter()
            use_adapter_forward = True
            trainable_params = [p for p in model.parameters() if p.requires_grad]
        else:
            raise ValueError(f"Unknown training_target: {training_target}")

        if len(trainable_params) == 0:
            raise RuntimeError(f"No trainable parameters found for target {training_target}")

        # Criterion
        if pos_weight is not None:
            pw_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.SGD(trainable_params, lr=effective_lr, momentum=0.9)

        # Poisson Subsampling DataLoader
        def safe_collate(batch):
            if len(batch) == 0:
                dim = dataset[0][0].shape[0] if len(dataset) > 0 else 41
                return torch.empty((0, dim), dtype=torch.float32), torch.empty((0,), dtype=torch.float32)
            return torch.utils.data.dataloader.default_collate(batch)

        sampler = UniformWithReplacementSampler(num_samples=N, sample_rate=sample_rate)
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=safe_collate)

        model.train()
        total_epoch_loss = 0.0
        total_samples_processed = 0
        step_count = 0
        sample_norms = []

        for bx, by in loader:
            step_count += 1
            B = len(bx)
            optimizer.zero_grad()

            if training_target == "adapter" and hasattr(model, "backbone") and hasattr(model, "adapter"):
                # Fast path for adapter-only training: pre-extract latent representations
                with torch.no_grad():
                    z_batch = model.backbone.extract_latent(bx.to(self.device)).detach()

                if noise_multiplier == 0.0:
                    if B > 0:
                        by = by.to(self.device)
                        out = model.adapter(z_batch)
                        loss = criterion(out, by)
                        total_epoch_loss += loss.item() * B
                        total_samples_processed += B
                        loss.backward()
                        optimizer.step()
                    continue

                # DP per-sample clipping on adapter only (fast classical computation)
                if B == 0:
                    for p in trainable_params:
                        noise = torch.randn_like(p.data) * (noise_multiplier * self.max_grad_norm / expected_batch_size)
                        p.grad = noise
                    optimizer.step()
                    continue

                by = by.to(self.device)
                accumulated_clipped_grads = [torch.zeros_like(p.data) for p in trainable_params]

                for i in range(B):
                    optimizer.zero_grad()
                    z_i = z_batch[i : i + 1]
                    y_i = by[i : i + 1]
                    out_i = model.adapter(z_i)
                    loss_i = criterion(out_i, y_i)
                    loss_i.backward()

                    grad_norms = [p.grad.data.norm(2).item() for p in trainable_params if p.grad is not None]
                    sample_norm = np.sqrt(sum(g ** 2 for g in grad_norms))
                    sample_norms.append(sample_norm)

                    clip_factor = min(1.0, self.max_grad_norm / (sample_norm + 1e-8))
                    for p_idx, p in enumerate(trainable_params):
                        if p.grad is not None:
                            accumulated_clipped_grads[p_idx].add_(p.grad.data * clip_factor)

                    total_epoch_loss += loss_i.item()
                    total_samples_processed += 1

                for p_idx, p in enumerate(trainable_params):
                    noise = torch.randn_like(p.data) * (noise_multiplier * self.max_grad_norm)
                    noisy_sum = accumulated_clipped_grads[p_idx] + noise
                    p.grad = noisy_sum / expected_batch_size

                optimizer.step()
                continue

            if noise_multiplier == 0.0:
                # Non-private SGD path (fast batched computation)
                if B > 0:
                    bx, by = bx.to(self.device), by.to(self.device)
                    out = model(bx, use_adapter=use_adapter_forward) if hasattr(model, "adapter") else model(bx)
                    loss = criterion(out, by)
                    total_epoch_loss += loss.item() * B
                    total_samples_processed += B
                    loss.backward()
                    optimizer.step()
                continue

            # Differentially private per-sample gradient clipping path
            if B == 0:
                # Empty batch under Poisson sampling: add calibrated noise directly
                for p in trainable_params:
                    noise = torch.randn_like(p.data) * (noise_multiplier * self.max_grad_norm / expected_batch_size)
                    p.grad = noise
                optimizer.step()
                continue

            bx, by = bx.to(self.device), by.to(self.device)
            accumulated_clipped_grads = [torch.zeros_like(p.data) for p in trainable_params]

            # Compute per-sample gradient
            for i in range(B):
                optimizer.zero_grad()
                single_x = bx[i : i + 1]
                single_y = by[i : i + 1]
                out_i = model(single_x, use_adapter=use_adapter_forward) if hasattr(model, "adapter") else model(single_x)
                loss_i = criterion(out_i, single_y)
                loss_i.backward()

                # Compute per-sample L2 norm across all trainable parameters
                grad_norms = [p.grad.data.norm(2).item() for p in trainable_params if p.grad is not None]
                sample_norm = np.sqrt(sum(g ** 2 for g in grad_norms))
                sample_norms.append(sample_norm)

                # Clip factor: min(1, C / norm)
                clip_factor = min(1.0, self.max_grad_norm / (sample_norm + 1e-8))

                for p_idx, p in enumerate(trainable_params):
                    if p.grad is not None:
                        accumulated_clipped_grads[p_idx].add_(p.grad.data * clip_factor)

                total_epoch_loss += loss_i.item()
                total_samples_processed += 1

            # Inject calibrated Gaussian noise and normalize by expected batch size
            for p_idx, p in enumerate(trainable_params):
                noise = torch.randn_like(p.data) * (noise_multiplier * self.max_grad_norm)
                noisy_sum = accumulated_clipped_grads[p_idx] + noise
                p.grad = noisy_sum / expected_batch_size

            optimizer.step()

        mean_loss = total_epoch_loss / max(1, total_samples_processed)
        mean_norm = float(np.mean(sample_norms)) if len(sample_norms) > 0 else 0.0

        return {
            "steps": step_count,
            "loss": mean_loss,
            "mean_norm": mean_norm,
            "samples_processed": total_samples_processed,
            "noise_multiplier": noise_multiplier
        }
