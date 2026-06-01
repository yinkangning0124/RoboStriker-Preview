# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Definitions for neural-network components for RL-agents."""

from .actor_critic import ActorCritic
from .actor_critic_moe import ActorCriticMoe
from .actor_critic_recurrent import ActorCriticRecurrent
from .actor_critic_lowlevel_latent import ActorCriticLowlevelLatent
from .normalizer import EmpiricalNormalization
from .rnd import RandomNetworkDistillation
from .student_teacher import StudentTeacher
from .student_teacher_recurrent import StudentTeacherRecurrent
from .student_teacher_stage2_latent import StudentTeacherStage2Latent
from .actor_critic_stage3 import ActorCriticStage3
from .actor_critic_vq_stage3 import ActorCriticStage3VQ
from .actor_critic_vq_index_stage3 import ActorCriticStage3VQIndex
from .fsq import FSQ, FSQBottleneck
from .amp_discriminator import AMPDiscriminator

__all__ = [
    "ActorCritic",
    "ActorCriticRecurrent",
    "ActorCriticMoe",
    "ActorCriticLowlevelLatent",
    "EmpiricalNormalization",
    "RandomNetworkDistillation",
    "StudentTeacher",
    "StudentTeacherRecurrent",
    "StudentTeacherStage2Latent",
    "ActorCriticStage3",
    "ActorCriticStage3VQ",
    "ActorCriticStage3VQIndex",
    "FSQ",
    "FSQBottleneck",
    "AMPDiscriminator",
]
