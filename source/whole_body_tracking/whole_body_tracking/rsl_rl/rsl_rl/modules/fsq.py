# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Finite Scalar Quantization (FSQ) Module
Based on "Finite Scalar Quantization: VQ-VAE Made Simple" (Mentzer et al., 2023)
https://arxiv.org/abs/2309.15505

Key idea: Quantize each dimension independently by rounding to discrete levels.
No codebook learning needed - just simple rounding!
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import List, Optional


class FSQ(nn.Module):
    """
    Finite Scalar Quantization (FSQ) module.
    
    FSQ quantizes continuous vectors into discrete codes by quantizing each dimension
    independently to a fixed set of levels. This is simpler than VQ-VAE and doesn't
    require codebook learning or commitment losses.
    
    Args:
        levels (List[int]): Number of quantization levels for each dimension.
                           For example, [8, 8, 8] creates 8^3 = 512 codes with 3 dimensions.
                           Common configurations:
                           - [8, 8, 8]: 512 codes, 3D
                           - [8, 6, 5]: 240 codes, 3D
                           - [7, 5, 5, 5]: 875 codes, 4D
                           For high-dimensional latents (e.g., 32D):
                           - [8,8,6,6,5,5,5,4,4,4,4,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]: mixed levels
                           - [4]*32: uniform levels
        eps (float): Small epsilon for numerical stability.
    """
    
    def __init__(self, levels: List[int], eps: float = 1e-3):
        super().__init__()
        self.levels = levels
        self.latent_dim = len(levels)
        self.eps = eps
        
        # Calculate effective codebook size (note: actual usage will be much smaller)
        self.codebook_size = 1
        for level in levels:
            self.codebook_size *= level
        
        # Register levels as buffer for proper device handling
        self.register_buffer('_levels', torch.tensor(levels, dtype=torch.int32))
        # self.tmp_z_buffer = []
        # self.buffer_cnt = 0
        
        print(f"FSQ initialized with {self.latent_dim} dimensions")
        print(f"Levels: {levels}")
        print(f"Theoretical codebook size: {self.codebook_size} (actual usage will be much smaller)")
    
    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Bound the input to [-1, 1] using tanh."""
        # return torch.tanh(z)
        return torch.sigmoid(z) * 2 - 1
    
    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        """
        Quantize each dimension of z to its corresponding levels.
        
        Args:
            z (torch.Tensor): Input tensor of shape [..., latent_dim] in range [-1, 1]
        
        Returns:
            torch.Tensor: Quantized tensor of shape [..., latent_dim]
        """
        # Ensure z is bounded
        z = self.bound(z)
        # self.tmp_z_buffer.append(z.detach().cpu().numpy())
        # if len(self.tmp_z_buffer) >= 100:
        #     # visualize the distribution of z
        #     import matplotlib
        #     matplotlib.use('Agg')
        #     import matplotlib.pyplot as plt
        #     import numpy as np
        #     all_z = np.concatenate(self.tmp_z_buffer, axis=0).flatten()
        #     plt.figure(figsize=(12, 8))
        #     plt.hist(all_z, bins=100, density=True)
        #     plt.title("Distribution of latent z before quantization")
        #     plt.xlabel("Value")
        #     plt.ylabel("Density")
        #     plt.savefig(f"vis_z/fsq_latent_distribution_{self.buffer_cnt}.png")
        #     plt.close()
        #     self.tmp_z_buffer = []
        #     self.buffer_cnt += 1
        
        quantized = []
        for i, level in enumerate(self.levels):
            # Scale from [-1, 1] to [0, level-1]
            zi = z[..., i:i+1]
            zi_scaled = (zi + 1) * (level - 1) / 2
            
            # Round to nearest integer
            zi_quantized = torch.round(zi_scaled)
            
            # Scale back to [-1, 1]
            zi_dequantized = (zi_quantized * 2 / (level - 1)) - 1
            
            quantized.append(zi_dequantized)
            
        quantized = torch.cat(quantized, dim=-1)
        return quantized
    
    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """
        Forward pass with straight-through estimator.
        
        Args:
            z (torch.Tensor): Input latent vector of shape [..., latent_dim]
        
        Returns:
            tuple:
                - z_quantized (torch.Tensor): Quantized latent vector [..., latent_dim]
                - info (dict): Quantization info (indices, statistics)
        """
        # Ensure input dimension matches
        assert z.shape[-1] == self.latent_dim, \
            f"Input dimension {z.shape[-1]} must match latent_dim {self.latent_dim}"
        
        # Quantize
        z_quantized = self.quantize(z)
        
        # Straight-through estimator: use quantized for forward, but gradients flow through z
        z_quantized = z + (z_quantized - z).detach()
        
        # Compute indices for monitoring (optional)
        indices = self.codes_to_indices(self.quantize(z))
        
        # Calculate statistics
        with torch.no_grad():
            flat_indices = indices.flatten().long()
            unique_indices = torch.unique(flat_indices)
            usage_count = len(unique_indices)

            # Note: for large codebooks, we track actual usage relative to the sample,
            # not the (often enormous) theoretical codebook size.
            if self.codebook_size > 1000000:
                usage_ratio = usage_count / min(len(flat_indices), 10000)
            else:
                usage_ratio = usage_count / self.codebook_size

            # Sample-based perplexity: exp(entropy(p(code))) over actually visited codes.
            # This is independent of the theoretical codebook size and remains tractable
            # even when the codebook is huge, as we only count codes that appear in
            # the current batch.
            try:
                _, value_counts = torch.unique(flat_indices, return_counts=True)
                if len(value_counts) > 1:
                    probs = value_counts.float() / value_counts.sum()
                    perplexity = torch.exp(
                        -torch.sum(probs * torch.log(probs + 1e-10))
                    )
                    perplexity_val = float(perplexity.item())
                else:
                    perplexity_val = 1.0
            except Exception:
                perplexity_val = -1.0
       
        info = {
            'indices': indices,
            'usage_count': usage_count,
            'usage_ratio': usage_ratio,
            'perplexity': perplexity_val,
            'codebook_size': self.codebook_size,
        }
        
        return z_quantized, info
    
    def codes_to_indices(self, z_quantized: torch.Tensor) -> torch.Tensor:
        """
        Convert quantized codes to single indices.
        
        Args:
            z_quantized (torch.Tensor): Quantized codes [..., latent_dim] in range [-1, 1]
        
        Returns:
            torch.Tensor: Indices [..., 1]
        """
        # Scale from [-1, 1] to [0, level-1]
        indices = torch.zeros(z_quantized.shape[:-1], dtype=torch.long, device=z_quantized.device)
        
        multiplier = 1
        max_val = torch.iinfo(torch.long).max

        for i, level in enumerate(self.levels):
            zi = z_quantized[..., i]
            zi_index = torch.round((zi + 1) * (level - 1) / 2).long()
            
            if multiplier > max_val:
                break

            try:
                indices = indices + zi_index * multiplier
                multiplier *= level
            except OverflowError:
                break
            except Exception:
                break

        return indices.unsqueeze(-1)
    
    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Convert indices back to quantized codes.
        
        Args:
            indices (torch.Tensor): Indices [..., 1]
        
        Returns:
            torch.Tensor: Quantized codes [..., latent_dim]
        """
        indices = indices.squeeze(-1)
        codes = []
        
        for level in self.levels:
            code_i = indices % level
            indices = indices // level
            # Scale from [0, level-1] to [-1, 1]
            code_i = (code_i.float() * 2 / (level - 1)) - 1
            codes.append(code_i.unsqueeze(-1))
        
        return torch.cat(codes, dim=-1)


class FSQBottleneck(nn.Module):
    """
    FSQ Bottleneck wrapper for easy integration.
    Quantizes each dimension independently without changing the total dimension.
    
    Args:
        latent_dim (int): Dimension of the latent vector.
        levels (Optional[List[int]]): FSQ quantization levels. Length must equal latent_dim.
                                     If None, uses default configuration based on latent_dim.
                                     Examples for latent_dim=32:
                                     - [8,8,6,6,5,5,5,4,4,4,4,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]
                                     - [5,5,5,5,4,4,4,4,4,4,4,4,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]
                                     - [4]*32 (uniform)
        enabled (bool): Whether FSQ is enabled. If False, acts as identity.
    """
    
    def __init__(self, latent_dim: int, levels: Optional[List[int]] = None, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        self.latent_dim = latent_dim
        
        if self.enabled:
            # Generate default levels if not provided
            if levels is None:
                levels = self._generate_default_levels(latent_dim)
            
            assert len(levels) == latent_dim, \
                f"Length of levels ({len(levels)}) must match latent_dim ({latent_dim})"
            
            self.fsq = FSQ(levels=levels)
            print(f"FSQBottleneck: enabled, latent_dim={latent_dim}, levels={levels[:8]}{'...' if len(levels)>8 else ''}")
        else:
            print(f"FSQBottleneck: disabled (passthrough mode), latent_dim={latent_dim}")
    
    def _generate_default_levels(self, latent_dim: int) -> List[int]:
        """Generate default levels configuration based on latent dimension."""
        if latent_dim <= 5:
            # Small latent: use high levels
            return [8, 8, 8, 6, 5][:latent_dim]
        elif latent_dim <= 16:
            # Medium latent: mixed levels
            return [8, 8, 6, 6, 5, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3][:latent_dim]
        else:
            # High-dim latent: aggressive quantization
            # First 12 dims: higher levels for main information
            high_levels = [8, 8, 6, 6, 5, 5, 5, 4, 4, 4, 4, 4]
            # Remaining dims: lower levels
            low_levels = [3] * (latent_dim - 12)
            return high_levels + low_levels
    
    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """
        Forward pass through FSQ bottleneck.
        
        Args:
            z (torch.Tensor): Input latent vector [..., latent_dim]
        
        Returns:
            tuple:
                - z_quantized (torch.Tensor): Quantized latent vector [..., latent_dim]
                - info (dict): Quantization statistics (perplexity, usage, etc.)
        """
        if not self.enabled:
            return z, {}
        
        # Apply FSQ quantization (returns z_quantized and info dict)
        z_quantized, info = self.fsq(z)
        # Perplexity is already computed inside FSQ and stored in info["perplexity"].
        return z_quantized, info
