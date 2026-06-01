# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


# ------------------------------
# MoE Actor (only actor part changed)
# ------------------------------
class MoEActor(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim=128,
        n_experts=4,
        gating_hidden_dim=64,
        init_log_std=-0.5,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.output_dim = output_dim
        self.input_dim = input_dim   # Expose input_dim for the exporter.

        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )

        # Gating network
        self.gating = nn.Sequential(
            nn.Linear(hidden_dim, gating_hidden_dim),
            nn.ReLU(),
            nn.Linear(gating_hidden_dim, n_experts),
        )

        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim),
            )
            for _ in range(n_experts)
        ])

        # Log std (global parameter, state-independent)
        self.log_std = nn.Parameter(torch.ones(output_dim) * init_log_std)

    def forward(self, x, deterministic: bool = False):
        h = self.encoder(x)

        # gating
        gate_logits = self.gating(h)          # [B, n_experts]
        gate_probs = F.softmax(gate_logits, dim=-1)  # [B, n_experts]

        # experts
        expert_outputs = torch.stack([expert(h) for expert in self.experts], dim=1)  # [B, n_experts, act_dim]

        # mixture: weighted sum
        gate_probs_unsq = gate_probs.unsqueeze(-1)  # [B, n_experts, 1]
        mean = torch.sum(gate_probs_unsq * expert_outputs, dim=1)  # [B, act_dim]

        std = torch.exp(self.log_std).unsqueeze(0).expand_as(mean)

        if deterministic:
            # Export/inference path.
            return mean, std, gate_probs
        else:
            # Training path.
            dist = Normal(mean, std)
            return dist, gate_probs

    def get_gate_aux_loss(self, gate_probs):
        """Load-balancing loss that encourages uniform expert usage."""
        mean_gates = gate_probs.mean(dim=0)  # [n_experts]
        n = self.n_experts
        eps = 1e-12
        kl = torch.sum(mean_gates * torch.log(mean_gates * n + eps))
        return kl


# ------------------------------
# ActorCritic with MoE Actor
# ------------------------------
class ActorCriticMoe(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        n_experts: int = 2,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        activation = resolve_nn_activation(activation)

        mlp_input_dim_c = num_critic_obs
        self.name = "ActorCriticMoe"
        # Replace Actor with MoE
        self.actor = MoEActor(
            input_dim=num_actor_obs,
            output_dim=num_actions,
            hidden_dim=128,
            n_experts=n_experts,
            gating_hidden_dim=64,
            init_log_std=-0.5,
        )

        # Critic MLP, kept unchanged.
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MoE: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        # Distribution (populated in update_distribution)
        self.distribution = None
        self.last_gate_probs = None  # Save the latest gating for aux loss.
        Normal.set_default_validate_args(False)

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        dist, gate_probs = self.actor(observations)
        self.distribution = dist
        self.last_gate_probs = gate_probs  # Save gating for later aux loss computation.

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        dist, _ = self.actor(observations)
        return dist.mean

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value

    def get_gate_aux_loss(self):
        if self.last_gate_probs is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return self.actor.get_gate_aux_loss(self.last_gate_probs)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True
