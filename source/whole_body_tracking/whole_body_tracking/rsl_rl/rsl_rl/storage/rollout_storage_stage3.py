# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

### ------------ ###
# TODO need to refine for stage3
from __future__ import annotations

import torch

from rsl_rl.utils import split_and_pad_trajectories


class RolloutStorageStage3:
    class Transition:
        def __init__(self):
            self.observations_ego = None
            self.privileged_observations_ego = None,
            self.prior_observations_ego = None
            self.actions_ego = None
            self.privileged_actions_ego = None
            self.rewards_ego = None
            self.dones_ego = None
            self.values_ego = None
            self.actions_log_prob_ego = None
            self.action_mean_ego = None
            self.action_sigma_ego = None
            self.hidden_states_ego = None
            self.rnd_state_ego = None
            
            self.observations_opponent = None
            self.privileged_observations_opponent = None
            self.prior_observations_opponent = None
            self.actions_opponent = None
            self.privileged_actions_opponent = None
            self.rewards_opponent = None
            self.dones_opponent = None
            self.values_opponent = None
            self.actions_log_prob_opponent = None
            self.action_mean_opponent = None
            self.action_sigma_opponent = None
            self.hidden_states_opponent = None
            self.rnd_state_opponent = None
            
            # AMP observations (for discriminator training)
            self.amp_obs_ego = None
            self.amp_obs_opponent = None

        def clear(self):
            self.__init__()

    def __init__(
        self,
        training_type,
        num_envs,
        num_transitions_per_env,
        obs_shape_ego,
        obs_shape_opponent,
        privileged_obs_shape_ego,
        privileged_obs_shape_opponent,
        prior_obs_shape,
        actions_shape,
        rnd_state_shape=None,
        device="cpu",
    ):
        # store inputs
        self.training_type = training_type
        self.device = device
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.obs_shape_ego = obs_shape_ego
        self.obs_shape_opponent = obs_shape_opponent
        self.privileged_obs_shape_ego = privileged_obs_shape_ego
        self.privileged_obs_shape_opponent = privileged_obs_shape_opponent
        self.prior_obs_shape = prior_obs_shape
        self.rnd_state_shape = rnd_state_shape
        self.actions_shape = actions_shape

        # Core
        self.observations_ego = torch.zeros(num_transitions_per_env, num_envs, *obs_shape_ego, device=self.device)
        self.observations_opponent = torch.zeros( num_transitions_per_env, num_envs, *obs_shape_opponent, device=self.device)
        self.privileged_observations_ego = torch.zeros( num_transitions_per_env, num_envs, *privileged_obs_shape_ego, device=self.device)
        self.privileged_observations_opponent = torch.zeros( num_transitions_per_env, num_envs, *privileged_obs_shape_opponent, device=self.device)
        self.prior_observations_ego = torch.zeros(num_transitions_per_env, num_envs, *prior_obs_shape, device=self.device)
        self.prior_observations_opponent = torch.zeros(num_transitions_per_env, num_envs, *prior_obs_shape, device=self.device)
        
        self.rewards_ego = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.rewards_opponent = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions_ego = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.actions_opponent = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.dones_ego = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()
        self.dones_opponent = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        self.values_ego = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values_opponent = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions_log_prob_ego = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions_log_prob_opponent = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu_ego = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.mu_opponent = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma_ego = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma_opponent = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.returns_ego = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.returns_opponent = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages_ego = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages_opponent = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)

        # AMP observations (initialized as None, will be set if AMP is enabled)
        self.amp_obs_ego = None
        self.amp_obs_opponent = None

        # For RNN networks
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        # counter for the number of transitions stored
        self.step = 0

    def add_transitions(self, transition: Transition):
        # check if the transition is valid
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")

        # Core
        self.observations_ego[self.step].copy_(transition.observations_ego)
        self.observations_opponent[self.step].copy_(transition.observations_opponent)
        self.privileged_observations_ego[self.step].copy_(transition.privileged_observations_ego)
        self.privileged_observations_opponent[self.step].copy_(transition.privileged_observations_opponent)
        self.prior_observations_ego[self.step].copy_(transition.prior_observations_ego)
        self.prior_observations_opponent[self.step].copy_(transition.prior_observations_opponent)
        
        self.actions_ego[self.step].copy_(transition.actions_ego)
        self.actions_opponent[self.step].copy_(transition.actions_opponent)
        self.rewards_ego[self.step].copy_(transition.rewards_ego.view(-1, 1))
        self.rewards_opponent[self.step].copy_(transition.rewards_opponent.view(-1, 1))
        self.dones_ego[self.step].copy_(transition.dones_ego.view(-1, 1))
        self.dones_opponent[self.step].copy_(transition.dones_opponent.view(-1, 1))

        self.values_ego[self.step].copy_(transition.values_ego)
        self.values_opponent[self.step].copy_(transition.values_opponent)
        self.actions_log_prob_ego[self.step].copy_(transition.actions_log_prob_ego.view(-1, 1))
        self.actions_log_prob_opponent[self.step].copy_(transition.actions_log_prob_opponent.view(-1, 1))
        self.mu_ego[self.step].copy_(transition.action_mean_ego)
        self.mu_opponent[self.step].copy_(transition.action_mean_opponent)
        self.sigma_ego[self.step].copy_(transition.action_sigma_ego)
        self.sigma_opponent[self.step].copy_(transition.action_sigma_opponent)

        # For AMP
        if transition.amp_obs_ego is not None:
            if self.amp_obs_ego is None:
                # Initialize on first use
                amp_obs_shape = transition.amp_obs_ego.shape[1:]  # [num_envs, obs_dim]
                self.amp_obs_ego = torch.zeros(self.num_transitions_per_env, self.num_envs, *amp_obs_shape, device=self.device)
            self.amp_obs_ego[self.step].copy_(transition.amp_obs_ego)
            
        if transition.amp_obs_opponent is not None:
            if self.amp_obs_opponent is None:
                amp_obs_shape = transition.amp_obs_opponent.shape[1:]
                self.amp_obs_opponent = torch.zeros(self.num_transitions_per_env, self.num_envs, *amp_obs_shape, device=self.device)
            self.amp_obs_opponent[self.step].copy_(transition.amp_obs_opponent)

        # For RND
        if self.rnd_state_shape is not None:
            self.rnd_state[self.step].copy_(transition.rnd_state)

        # For RNN networks
        self._save_hidden_states(transition.hidden_states_ego)
        self._save_hidden_states(transition.hidden_states_opponent)

        # increment the counter
        self.step += 1

    def _save_hidden_states(self, hidden_states): # TODO
        if hidden_states is None or hidden_states == (None, None):
            return
        # make a tuple out of GRU hidden state sto match the LSTM format
        hid_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        hid_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)
        # initialize if needed
        if self.saved_hidden_states_a is None:
            self.saved_hidden_states_a = [
                torch.zeros(self.observations.shape[0], *hid_a[i].shape, device=self.device) for i in range(len(hid_a))
            ]
            self.saved_hidden_states_c = [
                torch.zeros(self.observations.shape[0], *hid_c[i].shape, device=self.device) for i in range(len(hid_c))
            ]
        # copy the states
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])
            self.saved_hidden_states_c[i][self.step].copy_(hid_c[i])

    def clear(self):
        self.step = 0

    def compute_returns_ego(self, last_values, gamma, lam, normalize_advantage: bool = True):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            # if we are at the last step, bootstrap the return value
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values_ego[step + 1]
            # 1 if we are not in a terminal state, 0 otherwise
            next_is_not_terminal = 1.0 - self.dones_ego[step].float()
            # TD error: r_t + gamma * V(s_{t+1}) - V(s_t)
            delta = self.rewards_ego[step] + next_is_not_terminal * gamma * next_values - self.values_ego[step]
            # Advantage: A(s_t, a_t) = delta_t + gamma * lambda * A(s_{t+1}, a_{t+1})
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            # Return: R_t = A(s_t, a_t) + V(s_t)
            self.returns_ego[step] = advantage + self.values_ego[step]

        # Compute the advantages
        self.advantages_ego = self.returns_ego - self.values_ego
        # Normalize the advantages if flag is set
        # This is to prevent double normalization (i.e. if per minibatch normalization is used)
        if normalize_advantage:
            self.advantages_ego = (self.advantages_ego - self.advantages_ego.mean()) / (self.advantages_ego.std() + 1e-8)

    def compute_returns_opponent(self, last_values, gamma, lam, normalize_advantage: bool = True):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            # if we are at the last step, bootstrap the return value
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values_opponent[step + 1]
            # 1 if we are not in a terminal state, 0 otherwise
            next_is_not_terminal = 1.0 - self.dones_opponent[step].float()
            # TD error: r_t + gamma * V(s_{t+1}) - V(s_t)
            delta = self.rewards_opponent[step] + next_is_not_terminal * gamma * next_values - self.values_opponent[step]
            # Advantage: A(s_t, a_t) = delta_t + gamma * lambda * A(s_{t+1}, a_{t+1})
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            # Return: R_t = A(s_t, a_t) + V(s_t)
            self.returns_opponent[step] = advantage + self.values_opponent[step]

        # Compute the advantages
        self.advantages_opponent = self.returns_opponent - self.values_opponent
        # Normalize the advantages if flag is set
        # This is to prevent double normalization (i.e. if per minibatch normalization is used)
        if normalize_advantage:
            self.advantages_opponent = (self.advantages_opponent - self.advantages_opponent.mean()) / (self.advantages_opponent.std() + 1e-8)
            
    # for distillation
    def generator(self):
        if self.training_type != "distillation":
            raise ValueError("This function is only available for distillation training.")

        for i in range(self.num_transitions_per_env):
            if self.privileged_observations is not None:
                privileged_observations = self.privileged_observations[i]
            else:
                privileged_observations = self.observations[i]
            yield self.observations[i], privileged_observations, self.actions[i], self.privileged_actions[
                i
            ], self.dones[i]

    # for reinforcement learning with feedforward networks
    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        # Core
        observations_ego = self.observations_ego.flatten(0, 1)
        observations_opponent = self.observations_opponent.flatten(0, 1)
        privileged_observations_ego = self.privileged_observations_ego.flatten(0, 1)
        privileged_observations_opponent = self.privileged_observations_opponent.flatten(0, 1)
        prior_observations_ego = self.prior_observations_ego.flatten(0, 1)
        prior_observations_opponent = self.prior_observations_opponent.flatten(0, 1)
        
        actions_ego = self.actions_ego.flatten(0, 1)
        actions_opponent = self.actions_opponent.flatten(0, 1)
        values_ego = self.values_ego.flatten(0, 1)
        values_opponent = self.values_opponent.flatten(0, 1)
        returns_ego = self.returns_ego.flatten(0, 1)
        returns_opponent = self.returns_opponent.flatten(0, 1)

        # For PPO
        old_actions_log_prob_ego = self.actions_log_prob_ego.flatten(0, 1)
        old_actions_log_prob_opponent = self.actions_log_prob_opponent.flatten(0, 1)
        advantages_ego = self.advantages_ego.flatten(0, 1)
        advantages_opponent = self.advantages_opponent.flatten(0, 1)
        old_mu_ego = self.mu_ego.flatten(0, 1)
        old_mu_opponent = self.mu_opponent.flatten(0, 1)
        old_sigma_ego = self.sigma_ego.flatten(0, 1)
        old_sigma_opponent = self.sigma_opponent.flatten(0, 1)

        # For RND
        if self.rnd_state_shape is not None:
            rnd_state = self.rnd_state.flatten(0, 1)

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):
                # Select the indices for the mini-batch
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]

                # Create the mini-batch
                # -- Core
                obs_batch_ego = observations_ego[batch_idx]
                obs_batch_opponent = observations_opponent[batch_idx]
                
                privileged_observations_batch_ego = privileged_observations_ego[batch_idx]
                privileged_observations_batch_opponent = privileged_observations_opponent[batch_idx]
                
                prior_observations_batch_ego = prior_observations_ego[batch_idx]
                prior_observations_batch_opponent = prior_observations_opponent[batch_idx]
                
                actions_batch_ego = actions_ego[batch_idx]
                action_batch_opponent = actions_opponent[batch_idx]

                # -- For PPO
                target_values_batch_ego = values_ego[batch_idx]
                target_values_batch_opponent = values_opponent[batch_idx]
                returns_batch_ego = returns_ego[batch_idx]
                returns_batch_opponent = returns_opponent[batch_idx]
                old_actions_log_prob_batch_ego = old_actions_log_prob_ego[batch_idx]
                old_actions_log_prob_batch_opponent = old_actions_log_prob_opponent[batch_idx]
                advantages_batch_ego = advantages_ego[batch_idx]
                advantages_batch_opponent = advantages_opponent[batch_idx]
                old_mu_batch_ego = old_mu_ego[batch_idx]
                old_mu_batch_opponent = old_mu_opponent[batch_idx]
                old_sigma_batch_ego = old_sigma_ego[batch_idx]
                old_sigma_batch_opponent = old_sigma_opponent[batch_idx]

                # -- For RND
                if self.rnd_state_shape is not None:
                    rnd_state_batch = rnd_state[batch_idx]
                else:
                    rnd_state_batch = None

                # yield the mini-batch
                yield obs_batch_ego, obs_batch_opponent, privileged_observations_batch_ego, privileged_observations_batch_opponent, \
                prior_observations_batch_ego, prior_observations_batch_opponent, \
                actions_batch_ego, action_batch_opponent, \
                target_values_batch_ego, target_values_batch_opponent, \
                advantages_batch_ego, advantages_batch_opponent,\
                returns_batch_ego, returns_batch_opponent,\
                old_actions_log_prob_batch_ego, old_actions_log_prob_batch_opponent,\
                old_mu_batch_ego, old_mu_batch_opponent, \
                old_sigma_batch_ego, old_sigma_batch_opponent, (
                    None,
                    None,
                ), None, rnd_state_batch

    # for reinfrocement learning with recurrent networks
    def recurrent_mini_batch_generator(self, num_mini_batches, num_epochs=8):
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(self.observations, self.dones)
        if self.privileged_observations is not None:
            padded_privileged_obs_trajectories, _ = split_and_pad_trajectories(self.privileged_observations, self.dones)
        else:
            padded_privileged_obs_trajectories = padded_obs_trajectories

        if self.rnd_state_shape is not None:
            padded_rnd_state_trajectories, _ = split_and_pad_trajectories(self.rnd_state, self.dones)
        else:
            padded_rnd_state_trajectories = None

        mini_batch_size = self.num_envs // num_mini_batches
        for ep in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size

                dones = self.dones.squeeze(-1)
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                last_was_done[0] = True
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size

                masks_batch = trajectory_masks[:, first_traj:last_traj]
                obs_batch = padded_obs_trajectories[:, first_traj:last_traj]
                privileged_obs_batch = padded_privileged_obs_trajectories[:, first_traj:last_traj]

                if padded_rnd_state_trajectories is not None:
                    rnd_state_batch = padded_rnd_state_trajectories[:, first_traj:last_traj]
                else:
                    rnd_state_batch = None

                actions_batch = self.actions[:, start:stop]
                old_mu_batch = self.mu[:, start:stop]
                old_sigma_batch = self.sigma[:, start:stop]
                returns_batch = self.returns[:, start:stop]
                advantages_batch = self.advantages[:, start:stop]
                values_batch = self.values[:, start:stop]
                old_actions_log_prob_batch = self.actions_log_prob[:, start:stop]

                # reshape to [num_envs, time, num layers, hidden dim] (original shape: [time, num_layers, num_envs, hidden_dim])
                # then take only time steps after dones (flattens num envs and time dimensions),
                # take a batch of trajectories and finally reshape back to [num_layers, batch, hidden_dim]
                last_was_done = last_was_done.permute(1, 0)
                hid_a_batch = [
                    saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                    .transpose(1, 0)
                    .contiguous()
                    for saved_hidden_states in self.saved_hidden_states_a
                ]
                hid_c_batch = [
                    saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                    .transpose(1, 0)
                    .contiguous()
                    for saved_hidden_states in self.saved_hidden_states_c
                ]
                # remove the tuple for GRU
                hid_a_batch = hid_a_batch[0] if len(hid_a_batch) == 1 else hid_a_batch
                hid_c_batch = hid_c_batch[0] if len(hid_c_batch) == 1 else hid_c_batch

                yield obs_batch, privileged_obs_batch, actions_batch, values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (
                    hid_a_batch,
                    hid_c_batch,
                ), masks_batch, rnd_state_batch

                first_traj = last_traj

    def get_amp_obs_batch(self, batch_size: int) -> torch.Tensor:
        """Get a batch of AMP observations for discriminator training.
        
        This method samples random AMP observations from the stored rollout data.
        It combines observations from both ego and opponent agents.
        
        Args:
            batch_size: Number of samples to return
            
        Returns:
            Tensor of shape [batch_size, amp_obs_dim] containing sampled AMP observations
        """
        # Get total number of stored transitions
        total_samples = self.step * self.num_envs * 2  # *2 for ego and opponent
        
        if total_samples == 0:
            raise ValueError("No AMP observations stored in rollout buffer")
        
        # Generate random indices
        # We sample from all stored transitions (both agents)
        indices = torch.randint(0, min(total_samples, self.num_transitions_per_env * self.num_envs * 2), 
                               (batch_size,), device=self.device)
        
        # Flatten the stored observations to [num_transitions * num_envs * 2, obs_dim]
        # We don't actually store amp_obs separately, so we'll sample from the regular observations
        # and the algorithm will construct amp_obs from them
        
        # For now, return empty tensor with correct shape - the actual sampling will be done differently
        # This is a placeholder that should be replaced with actual AMP obs storage
        raise NotImplementedError(
            "get_amp_obs_batch requires AMP observations to be explicitly stored. "
            "Consider storing amp_obs in add_transitions() method."
        )