# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain

from rsl_rl.modules import ActorCriticStage3, ActorCriticStage3VQIndex
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import RolloutStorageStage3
from rsl_rl.utils import string_to_callable

class PPOVQIndexStage3:
    """PPO variant where the Stage3 task policy outputs logits over VQ code indices.

    The selected code indices are mapped to embeddings via the shared VQ codebook
    before being passed to the Stage2 decoder.
    """

    policy: ActorCriticStage3VQIndex

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        kl_constraint=False,
        kl_constraint_coef=0.001,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ):
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            learning_rate_rnd = rnd_cfg.pop("learning_rate", learning_rate)
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            self.rnd_optimizer = optim.Adam(self.rnd.predictor.parameters(), lr=learning_rate_rnd)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.policy: ActorCriticStage3VQIndex = policy
        self.policy.to(self.device)

        # Create optimizers (task policy + critic). We keep std parameters out of optimizer since
        # they are unused in the categorical variant.
        self.optimizer_ego = optim.Adam(
            chain(self.policy.taskpolicy_ego.parameters(), self.policy.critic_ego.parameters()),
            lr=learning_rate,
        )
        self.optimizer_opponent = optim.Adam(
            chain(self.policy.taskpolicy_opponent.parameters(), self.policy.critic_opponent.parameters()),
            lr=learning_rate,
        )

        self.storage: RolloutStorageStage3 = None  # type: ignore
        self.transition = RolloutStorageStage3.Transition()

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate_ego = learning_rate
        self.learning_rate_opponent = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self.kl_constraint = kl_constraint
        self.kl_constraint_coef = kl_constraint_coef

    def init_storage(
        self,
        training_type,
        num_envs,
        num_transitions_per_env,
        actor_obs_shape_ego,
        actor_obs_shape_opponent,
        critic_obs_shape_ego,
        critic_obs_shape_opponent,
        prior_obs_shape,
        actions_shape,
        rnd_state_shape=None,
    ):
        # For index-based policy, actions are scalar indices -> shape [1].
        discrete_actions_shape = [1]
        if rnd_state_shape is None:
            rnd_state_shape = None
        self.storage = RolloutStorageStage3(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape_ego,
            actor_obs_shape_opponent,
            critic_obs_shape_ego,
            critic_obs_shape_opponent,
            prior_obs_shape,
            discrete_actions_shape,
            rnd_state_shape,
            self.device,
        )

    def act(
        self,
        taskpolicy_obs_ego,
        taskpolicy_obs_opponent,
        privileged_obs_ego,
        privileged_obs_opponent,
        prior_obs_ego,
        prior_obs_opponent,
        decoder_obs_ego,
        decoder_obs_opponent,
    ):
        # Sample code indices and compute values
        self.transition.actions_ego = self.policy.act_latent_ego(taskpolicy_obs_ego).detach()
        self.transition.values_ego = self.policy.evaluate_ego(privileged_obs_ego).detach()
        self.transition.actions_log_prob_ego = self.policy.get_latent_log_prob_ego(
            self.transition.actions_ego
        ).detach()
        # For index-based policy, mean/std are not used but RolloutStorageStage3 expects tensors.
        # We store simple placeholders with the same shape as actions.
        self.transition.action_mean_ego = self.transition.actions_ego.clone()
        self.transition.action_sigma_ego = torch.ones_like(self.transition.actions_ego)

        self.transition.actions_opponent = self.policy.act_latent_opponent(taskpolicy_obs_opponent).detach()
        self.transition.values_opponent = self.policy.evaluate_opponent(privileged_obs_opponent).detach()
        self.transition.actions_log_prob_opponent = self.policy.get_latent_log_prob_opponent(
            self.transition.actions_opponent
        ).detach()
        self.transition.action_mean_opponent = self.transition.actions_opponent.clone()
        self.transition.action_sigma_opponent = torch.ones_like(self.transition.actions_opponent)

        # Store observations
        self.transition.observations_ego = taskpolicy_obs_ego
        self.transition.privileged_observations_ego = privileged_obs_ego
        self.transition.observations_opponent = taskpolicy_obs_opponent
        self.transition.privileged_observations_opponent = privileged_obs_opponent
        self.transition.prior_observations_ego = prior_obs_ego
        self.transition.prior_observations_opponent = prior_obs_opponent

        # Map indices -> embeddings using shared VQ codebook, then decode
        if self.policy.vq_decoder_latent is None:
            raise RuntimeError("VQ codebook not initialized in ActorCriticStage3VQIndex.")

        indices_ego = self.transition.actions_ego.long().squeeze(-1)
        indices_opponent = self.transition.actions_opponent.long().squeeze(-1)

        z_ego = self.policy.vq_decoder_latent.embedding(indices_ego)
        z_opponent = self.policy.vq_decoder_latent.embedding(indices_opponent)

        decoder_input_ego = torch.cat([decoder_obs_ego, z_ego], dim=-1)
        decoder_input_opponent = torch.cat([decoder_obs_opponent, z_opponent], dim=-1)

        robot_ego_actions = self.policy.act_inference_decoder(decoder_input_ego).detach()
        robot_opponent_actions = self.policy.act_inference_decoder(decoder_input_opponent).detach()

        actions = {"robot_A": robot_ego_actions.to(self.device), "robot_B": robot_opponent_actions.to(self.device)}
        return actions

    def process_env_step(self, rewards_ego, rewards_opponent, dones, infos):
        self.transition.rewards_ego = rewards_ego.clone()
        self.transition.dones_ego = dones
        self.transition.rewards_opponent = rewards_opponent.clone()
        self.transition.dones_opponent = dones

        if self.rnd:
            rnd_state = infos["observations"]["rnd_state"]
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            self.transition.rewards_ego += self.intrinsic_rewards
            self.transition.rewards_opponent += self.intrinsic_rewards
            self.transition.rnd_state_ego = rnd_state.clone()
            self.transition.rnd_state_opponent = rnd_state.clone()

        if "time_outs" in infos["robot_A"]["dones"]:
            self.transition.rewards_ego += self.gamma * torch.squeeze(
                self.transition.values_ego * infos["robot_A"]["dones"]["time_outs"].unsqueeze(1).to(self.device), 1
            )
        if "time_outs" in infos["robot_B"]["dones"]:
            self.transition.rewards_opponent += self.gamma * torch.squeeze(
                self.transition.values_opponent * infos["robot_B"]["dones"]["time_outs"].unsqueeze(1).to(self.device), 1
            )

        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, last_critic_obs_ego, last_critic_obs_opponent):
        last_values_ego = self.policy.evaluate_ego(last_critic_obs_ego).detach()
        last_values_opponent = self.policy.evaluate_opponent(last_critic_obs_opponent).detach()
        self.storage.compute_returns_ego(
            last_values_ego, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )
        self.storage.compute_returns_opponent(
            last_values_opponent, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def update(self):
        mean_value_loss_ego = 0.0
        mean_value_loss_opponent = 0.0
        mean_surrogate_loss_ego = 0.0
        mean_surrogate_loss_opponent = 0.0
        mean_entropy_ego = 0.0
        mean_entropy_opponent = 0.0

        if self.rnd:
            mean_rnd_loss = 0.0
        else:
            mean_rnd_loss = None
        if self.symmetry:
            mean_symmetry_loss = 0.0
        else:
            mean_symmetry_loss = None

        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (
            obs_batch_ego,
            obs_batch_opponent,
            critic_obs_batch_ego,
            critic_obs_batch_opponent,
            prior_obs_batch_ego,
            prior_obs_batch_opponent,
            actions_batch_ego,
            actions_batch_opponent,
            target_values_batch_ego,
            target_values_batch_opponent,
            advantages_batch_ego,
            advantages_batch_opponent,
            returns_batch_ego,
            returns_batch_opponent,
            old_actions_log_prob_batch_ego,
            old_actions_log_prob_batch_opponent,
            _old_mu_batch_ego,
            _old_mu_batch_opponent,
            _old_sigma_batch_ego,
            _old_sigma_batch_opponent,
            hid_states_batch,
            masks_batch,
            rnd_state_batch,
        ) in generator:

            original_batch_size = obs_batch_ego.shape[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch_ego = (advantages_batch_ego - advantages_batch_ego.mean()) / (
                        advantages_batch_ego.std() + 1e-8
                    )
                    advantages_batch_opponent = (advantages_batch_opponent - advantages_batch_opponent.mean()) / (
                        advantages_batch_opponent.std() + 1e-8
                    )

            # Recompute log probs and values with current policy
            self.policy.act_latent_ego(obs_batch_ego, masks=masks_batch, hidden_states=hid_states_batch[0])
            self.policy.act_latent_opponent(obs_batch_opponent, masks=masks_batch, hidden_states=hid_states_batch[0])

            actions_log_prob_batch_ego = self.policy.get_latent_log_prob_ego(actions_batch_ego)
            actions_log_prob_batch_opponent = self.policy.get_latent_log_prob_opponent(actions_batch_opponent)

            value_batch_ego = self.policy.evaluate_ego(
                critic_obs_batch_ego, masks=masks_batch, hidden_states=hid_states_batch[1]
            )
            value_batch_opponent = self.policy.evaluate_opponent(
                critic_obs_batch_opponent, masks=masks_batch, hidden_states=hid_states_batch[1]
            )

            entropy_batch_ego = self.policy.entropy_ego[:original_batch_size]
            entropy_batch_opponent = self.policy.entropy_opponent[:original_batch_size]

            # KL-based adaptive schedule is skipped for categorical variant for now

            # Surrogate loss
            ratio_ego = torch.exp(actions_log_prob_batch_ego - torch.squeeze(old_actions_log_prob_batch_ego))
            surrogate_ego = -torch.squeeze(advantages_batch_ego) * ratio_ego
            surrogate_clipped_ego = -torch.squeeze(advantages_batch_ego) * torch.clamp(
                ratio_ego, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss_ego = torch.max(surrogate_ego, surrogate_clipped_ego).mean()

            ratio_opponent = torch.exp(
                actions_log_prob_batch_opponent - torch.squeeze(old_actions_log_prob_batch_opponent)
            )
            surrogate_opponent = -torch.squeeze(advantages_batch_opponent) * ratio_opponent
            surrogate_clipped_opponent = -torch.squeeze(advantages_batch_opponent) * torch.clamp(
                ratio_opponent, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss_opponent = torch.max(surrogate_opponent, surrogate_clipped_opponent).mean()

            # Value loss
            if self.use_clipped_value_loss:
                value_clipped_ego = target_values_batch_ego + (value_batch_ego - target_values_batch_ego).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses_ego = (value_batch_ego - returns_batch_ego).pow(2)
                value_losses_clipped_ego = (value_clipped_ego - returns_batch_ego).pow(2)
                value_loss_ego = torch.max(value_losses_ego, value_losses_clipped_ego).mean()

                value_clipped_opponent = target_values_batch_opponent + (
                    value_batch_opponent - target_values_batch_opponent
                ).clamp(-self.clip_param, self.clip_param)
                value_losses_opponent = (value_batch_opponent - returns_batch_opponent).pow(2)
                value_losses_clipped_opponent = (value_clipped_opponent - returns_batch_opponent).pow(2)
                value_loss_opponent = torch.max(value_losses_opponent, value_losses_clipped_opponent).mean()
            else:
                value_loss_ego = (returns_batch_ego - value_batch_ego).pow(2).mean()
                value_loss_opponent = (returns_batch_opponent - value_batch_opponent).pow(2).mean()

            # No explicit KL constraint for now
            kl_constraint_loss_ego = 0.0
            kl_constraint_loss_opponent = 0.0

            loss_ego = (
                surrogate_loss_ego
                + self.value_loss_coef * value_loss_ego
                - self.entropy_coef * entropy_batch_ego.mean()
                + self.kl_constraint_coef * kl_constraint_loss_ego
            )
            loss_opponent = (
                surrogate_loss_opponent
                + self.value_loss_coef * value_loss_opponent
                - self.entropy_coef * entropy_batch_opponent.mean()
                + self.kl_constraint_coef * kl_constraint_loss_opponent
            )
            loss = loss_ego + loss_opponent

            # Symmetry loss (optional, same structure as continuous PPOVQStage3)
            if self.symmetry:
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                obs_cat = torch.cat([obs_batch_ego, obs_batch_opponent], dim=0)
                mean_actions_batch = self.policy.act_inference(
                    obs_cat.detach().clone(),
                    obs_cat.detach().clone(),
                    prior_obs_batch_ego,
                    prior_obs_batch_opponent,
                    critic_obs_batch_ego,  # unused here, but keeps signature
                    critic_obs_batch_opponent,
                )
                action_mean_orig = mean_actions_batch["robot_A"][:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"], obs_type="policy"
                )
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch["robot_A"][original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()
                if mean_symmetry_loss is not None:
                    mean_symmetry_loss += symmetry_loss.item()

            # RND loss
            if self.rnd and rnd_state_batch is not None:
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)
            else:
                rnd_loss = None

            # Backward
            self.optimizer_ego.zero_grad()
            self.optimizer_opponent.zero_grad()
            loss.backward()
            if rnd_loss is not None and self.rnd_optimizer is not None:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer_ego.step()
            self.optimizer_opponent.step()
            if self.rnd_optimizer and rnd_loss is not None:
                self.rnd_optimizer.step()

            mean_value_loss_ego += value_loss_ego.item()
            mean_value_loss_opponent += value_loss_opponent.item()
            mean_surrogate_loss_ego += surrogate_loss_ego.item()
            mean_surrogate_loss_opponent += surrogate_loss_opponent.item()
            mean_entropy_ego += entropy_batch_ego.mean().item()
            mean_entropy_opponent += entropy_batch_opponent.mean().item()
            if mean_rnd_loss is not None and rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss_ego /= num_updates
        mean_value_loss_opponent /= num_updates
        mean_surrogate_loss_ego /= num_updates
        mean_surrogate_loss_opponent /= num_updates
        mean_entropy_ego /= num_updates
        mean_entropy_opponent /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates

        self.storage.clear()

        loss_dict = {
            "value_function_ego": mean_value_loss_ego,
            "value_function_opponent": mean_value_loss_opponent,
            "surrogate_ego": mean_surrogate_loss_ego,
            "surrogate_opponent": mean_surrogate_loss_opponent,
            "entropy_ego": mean_entropy_ego,
            "entropy_opponent": mean_entropy_opponent,
            "kl_constraint_ego": 0.0,
            "kl_constraint_opponent": 0.0,
        }
        if mean_rnd_loss is not None:
            loss_dict["rnd"] = mean_rnd_loss
        if mean_symmetry_loss is not None:
            loss_dict["symmetry"] = mean_symmetry_loss / num_updates

        return loss_dict
