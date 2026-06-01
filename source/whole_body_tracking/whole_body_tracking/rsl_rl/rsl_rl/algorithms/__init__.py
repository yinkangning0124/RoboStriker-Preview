# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Implementation of different RL agents."""

from .distillation_stage2_latent import DistillationStage2Latent
from .distillation import Distillation
from .ppo import PPO
from .ppo_lowlevel_latent import PPOLowlevelLatent
from .ctde import CTDE
from .ppo_stage3 import PPOStage3
from .ppo_vq_stage3 import PPOVQStage3
from .ppo_vq_index_stage3 import PPOVQIndexStage3

__all__ = [
    "PPO",
    "PPOLowlevelLatent",
    "Distillation",
    "DistillationStage2Latent",
    "CTDE",
    "PPOStage3",
    "PPOVQStage3",
    "PPOVQIndexStage3",
]
