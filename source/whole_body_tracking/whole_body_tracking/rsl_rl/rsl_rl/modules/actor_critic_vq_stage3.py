# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal, Categorical

from rsl_rl.utils import resolve_nn_activation
from rsl_rl.modules.vq_vae import VQCodebook
from rsl_rl.modules.actor_critic_stage3 import ActorCriticStage3


class ActorCriticStage3VQ(ActorCriticStage3):
    """Stage3 actor-critic for VQ continuous-latent branch.

    - The planner outputs continuous latent vectors with a Gaussian policy, matching ActorCriticStage3.
    - Before feeding into the decoder, the latent is quantized through the VQ codebook trained in Stage2.
    - Prior is no longer used here, matching the Stage2 VQ-NoPrior and PPOVQStage3 training pipeline.
    """

    def act_inference(
        self,
        taskpolicy_obs_ego,
        taskpolicy_obs_opponent,
        prior_obs_ego,
        prior_obs_opponent,
        decoder_obs_ego,
        decoder_obs_opponent,
    ):
        """Reproduce the VQ Stage3 inference pipeline: latent -> VQ -> decoder."""
        if self.vq_decoder_latent is None:
            raise RuntimeError("VQ codebook not initialized in ActorCriticStage3VQ.")

        # Use the mean latent instead of sampling to keep inference stable.
        latent_ego = self.act_inference_latent_ego(taskpolicy_obs_ego)
        latent_opponent = self.act_inference_latent_opponent(taskpolicy_obs_opponent)

        # Match PPOVQStage3.act during training: ignore prior and only VQ-quantize planner latent.
        latent_ego_q, _ = self.vq_decoder_latent(latent_ego)
        latent_opponent_q, _ = self.vq_decoder_latent(latent_opponent)

        decoder_input_ego = torch.cat([decoder_obs_ego, latent_ego_q], dim=-1)
        decoder_input_opponent = torch.cat([decoder_obs_opponent, latent_opponent_q], dim=-1)
        actions_mean_ego = self.decoder(decoder_input_ego)
        actions_mean_opponent = self.decoder(decoder_input_opponent)

        return {"robot_A": actions_mean_ego, "robot_B": actions_mean_opponent}
