# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical
from rsl_rl.modules.actor_critic_stage3 import ActorCriticStage3


class ActorCriticStage3VQIndex(ActorCriticStage3):
    """Stage3 actor-critic where task policy outputs logits over VQ code indices.

    - Uses the same decoder/prior architecture as ActorCriticStage3.
    - A VQ codebook is attached via `init_vq_decoder_latent`.
    - After that, additional heads map latent features -> code logits.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Heads are created lazily once we know num_codes from the Stage2 checkpoint.
        self.code_logits_head_ego: nn.Linear | None = None
        self.code_logits_head_opponent: nn.Linear | None = None
        self.num_codes: int | None = None

        # To avoid inserting a low-dimensional latent at the end, the VQIndex branch
        # uses features from the penultimate layer before the final Linear for logits.
        # That is, taskpolicy_*_feat = taskpolicy_* without the final Linear layer.
        if isinstance(self.taskpolicy_ego, nn.Sequential) and len(self.taskpolicy_ego) >= 1:
            self.taskpolicy_ego_feat = nn.Sequential(*list(self.taskpolicy_ego.children())[:-1])
        else:
            self.taskpolicy_ego_feat = self.taskpolicy_ego

        if isinstance(self.taskpolicy_opponent, nn.Sequential) and len(self.taskpolicy_opponent) >= 1:
            self.taskpolicy_opponent_feat = nn.Sequential(*list(self.taskpolicy_opponent.children())[:-1])
        else:
            self.taskpolicy_opponent_feat = self.taskpolicy_opponent

    def init_vq_decoder_latent(
        self,
        num_codes: int,
        latent_dim: int,
        beta: float = 0.0,
        weight: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> None:
        # Reuse base implementation to create the codebook on the correct device.
        super().init_vq_decoder_latent(
            num_codes=num_codes,
            latent_dim=latent_dim,
            beta=beta,
            weight=weight,
            device=device,
        )
        # Create logits heads for categorical policy over code indices.
        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.num_codes = num_codes
        self.code_logits_head_ego = nn.Linear(self.task_policy_last_hidden, num_codes).to(device)
        self.code_logits_head_opponent = nn.Linear(self.task_policy_last_hidden, num_codes).to(device)

    # ----- Categorical policy over code indices -----
    def _check_heads_initialized(self):
        if self.code_logits_head_ego is None or self.code_logits_head_opponent is None:
            raise RuntimeError(
                "VQ index heads are not initialized. "
                "Did you forget to call `init_vq_decoder_latent` after loading the Stage2 checkpoint?"
            )

    def update_distribution_ego(self, observations):
        self._check_heads_initialized()
        # Use features with the final latent Linear removed.
        features = self.taskpolicy_ego_feat(observations)
        logits = self.code_logits_head_ego(features)
        self.distribution_ego = Categorical(logits=logits)

    def update_distribution_opponent(self, observations):
        self._check_heads_initialized()
        features = self.taskpolicy_opponent_feat(observations)
        logits = self.code_logits_head_opponent(features)
        self.distribution_opponent = Categorical(logits=logits)

    def act_latent_ego(self, observations, **kwargs):
        self.update_distribution_ego(observations)
        indices = self.distribution_ego.sample()  # [B]
        return indices.float().unsqueeze(-1)

    def act_latent_opponent(self, observations, **kwargs):
        self.update_distribution_opponent(observations)
        indices = self.distribution_opponent.sample()  # [B]
        return indices.float().unsqueeze(-1)

    def get_latent_log_prob_ego(self, latent):
        # latent: [B, 1] float indices
        indices = latent.long().squeeze(-1)
        return self.distribution_ego.log_prob(indices)

    def get_latent_log_prob_opponent(self, latent):
        indices = latent.long().squeeze(-1)
        return self.distribution_opponent.log_prob(indices)

    @property
    def entropy_ego(self):
        # Entropy of categorical over codes
        return self.distribution_ego.entropy()

    @property
    def entropy_opponent(self):
        return self.distribution_opponent.entropy()

    def act_inference_latent_ego(self, observations):
        """Deterministic code selection via argmax over logits."""
        self._check_heads_initialized()
        features = self.taskpolicy_ego_feat(observations)
        logits = self.code_logits_head_ego(features)
        indices = torch.argmax(logits, dim=-1)
        return indices.float().unsqueeze(-1)

    def act_inference_latent_opponent(self, observations):
        self._check_heads_initialized()
        features = self.taskpolicy_opponent_feat(observations)
        logits = self.code_logits_head_opponent(features)
        indices = torch.argmax(logits, dim=-1)
        return indices.float().unsqueeze(-1)

    def act_inference(
        self,
        taskpolicy_obs_ego,
        taskpolicy_obs_opponent,
        prior_obs_ego,
        prior_obs_opponent,
        decoder_obs_ego,
        decoder_obs_opponent,
    ):
        """Inference using discrete codes: argmax over logits -> code index -> embedding -> decoder."""
        if self.vq_decoder_latent is None:
            raise RuntimeError("VQ codebook not initialized in ActorCriticStage3VQIndex.")

        # Select codes deterministically
        indices_ego = self.act_inference_latent_ego(taskpolicy_obs_ego).long().squeeze(-1)
        indices_opponent = self.act_inference_latent_opponent(taskpolicy_obs_opponent).long().squeeze(-1)

        # Map code indices to embeddings
        z_ego = self.vq_decoder_latent.embedding(indices_ego)
        z_opponent = self.vq_decoder_latent.embedding(indices_opponent)

        decoder_input_ego = torch.cat([decoder_obs_ego, z_ego], dim=-1)
        decoder_input_opponent = torch.cat([decoder_obs_opponent, z_opponent], dim=-1)

        actions_mean_ego = self.decoder(decoder_input_ego)
        actions_mean_opponent = self.decoder(decoder_input_opponent)

        return {"robot_A": actions_mean_ego, "robot_B": actions_mean_opponent}
