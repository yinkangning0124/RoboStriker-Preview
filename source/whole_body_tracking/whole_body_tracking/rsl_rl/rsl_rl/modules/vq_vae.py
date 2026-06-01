# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn


class VQCodebook(nn.Module):
    """Simple VQ-VAE style codebook.

    Quantizes latent vectors to the nearest embedding in a learnable codebook and returns
    the straight-through estimate along with commitment / codebook losses.
    """

    def __init__(self, num_codes: int, latent_dim: int, beta: float = 0.25):
        super().__init__()
        self.num_codes = num_codes
        self.latent_dim = latent_dim
        self.beta = beta

        # Codebook embeddings: [K, D]
        self.embedding = nn.Embedding(num_codes, latent_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Vector-quantize z and return quantized latent + losses/info.

        Args:
            z: Tensor of shape [..., latent_dim]
        Returns:
            z_q_st: quantized latent with straight-through gradients
            info: dict with indices, commitment loss and codebook loss
        """
        assert z.shape[-1] == self.latent_dim, (
            f"VQCodebook expected last dim {self.latent_dim}, got {z.shape[-1]}"
        )

        z_shape = z.shape
        z_flat = z.view(-1, self.latent_dim)  # [B, D]
        codebook = self.embedding.weight  # [K, D]

        # Squared L2 distance to codebook vectors: [B, K]
        # ||z - e||^2 = ||z||^2 - 2 z·e + ||e||^2
        z_sq = (z_flat ** 2).sum(dim=1, keepdim=True)           # [B, 1]
        e_sq = (codebook ** 2).sum(dim=1).unsqueeze(0)          # [1, K]
        z_e = z_flat @ codebook.t()                             # [B, K]
        dist = z_sq - 2 * z_e + e_sq                            # [B, K]

        # Nearest code indices and embeddings
        indices = dist.argmin(dim=1)                            # [B]
        z_q_flat = self.embedding(indices)                      # [B, D]
        z_q = z_q_flat.view(*z_shape)                           # [..., D]

        # Straight-through estimator
        z_q_st = z + (z_q - z).detach()

        # VQ-VAE losses
        commit_loss = self.beta * (z.detach() - z_q).pow(2).mean()
        codebook_loss = (z - z_q.detach()).pow(2).mean()

        # Statistics: usage and perplexity over actually used codes
        with torch.no_grad():
            indices_flat = indices.view(-1).long()
            if indices_flat.numel() > 0:
                unique_indices, counts = torch.unique(indices_flat, return_counts=True)
                usage_count = int(unique_indices.numel())
                # ratio of used codes relative to codebook size
                usage_ratio = usage_count / float(self.num_codes)

                if counts.numel() > 1:
                    probs = counts.float() / counts.sum()
                    perplexity = torch.exp(
                        -torch.sum(probs * torch.log(probs + 1e-10))
                    )
                    perplexity_val = float(perplexity.item())
                else:
                    # only one code used -> perplexity 1
                    perplexity_val = 1.0
            else:
                usage_count = 0
                usage_ratio = 0.0
                perplexity_val = 0.0

        info = {
            "indices": indices.view(*z_shape[:-1], 1),
            "commit_loss": commit_loss,
            "codebook_loss": codebook_loss,
            "usage_count": usage_count,
            "usage_ratio": usage_ratio,
            "perplexity": perplexity_val,
            "codebook_size": self.num_codes,
        }
        return z_q_st, info
