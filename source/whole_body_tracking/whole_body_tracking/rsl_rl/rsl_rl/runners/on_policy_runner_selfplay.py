# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
from os.path import join as pjoin
import statistics
import time
import torch
import torch.optim
from collections import deque
from itertools import chain
from rsl_rl.algorithms import PPOStage3
import rsl_rl
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    EmpiricalNormalization,
    ActorCriticStage3
)
from rsl_rl.utils import store_code_state

from .on_policy_runner_stage3 import OnPolicyRunnerStage3
from whole_body_tracking.tasks.combat import combat_env_cfg


class OnPolicyRunnerSelfPlay(OnPolicyRunnerStage3):
    """On-policy runner for self-play training.
    
    Training configuration:
    - Train ego while freezing opponent for a fixed block (default: 500 iters)
    - At the switch boundary, copy the just-trained agent weights to the other agent
      (i.e. "give ckpt to the other"), then train the other while freezing the first.
    - Repeat forever.
    """

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        # Initialize parent class
        super().__init__(env, train_cfg, log_dir, device)
        
        # Self-play training configuration
        self.stage3_switch_interval = train_cfg.get("selfplay_cfg", {}).get("stage3_switch_interval", 500)

        # Track self-play status
        self.current_stage = 3  # keep for compatibility / logging
        self.ego_frozen = False
        self.opponent_frozen = True
        self._selfplay_initialized = False
        self._active_trainer: str = "ego"  # "ego" or "opponent" (who is being trained in the current block)
        self._last_switch_iter: int | None = None
        
        print(f"[SelfPlay] Training schedule:")
        print(f"  Stage 3: All iterations (block={self.stage3_switch_interval} iters)")
        print(f"    - train ego (freeze opponent) -> copy ego->opponent -> train opponent (freeze ego) -> copy opponent->ego -> ...")


    def load_ckpt(self):
        if self.stage2_ckpt_path is None:
            raise ValueError("stage2_ckpt_path is None. Please set 'stage2_ckpt_path' in train_cfg before calling load_ckpt().")
        loaded_dict = torch.load(self.stage2_ckpt_path)
        model_state_dict = loaded_dict["model_state_dict"]
        modified_state_dict = model_state_dict.copy() # TODO copy task ego weights to task opponent.
        #
        # Extract all taskpolicy_ego weights.
        taskpolicy_ego_keys = [k for k in model_state_dict.keys() if k.startswith("taskpolicy_ego.")]
        critic_ego_keys = [k for k in model_state_dict.keys() if k.startswith("critic_ego.")]
        
        # Copy taskpolicy_ego weights to taskpolicy_opponent.
        for ego_key in taskpolicy_ego_keys:
            opponent_key = ego_key.replace("taskpolicy_ego.", "taskpolicy_opponent.", 1)
            if opponent_key in modified_state_dict:
                modified_state_dict[opponent_key] = model_state_dict[ego_key].clone()
                print(f"[INFO] Loaded taskpolicy_ego weights to taskpolicy_opponent: {ego_key} -> {opponent_key}")
            else:
                print(f"[WARNING] Key {opponent_key} not found in model state dict, skipping...")

        for ego_key in critic_ego_keys:
            opponent_key = ego_key.replace("critic_ego.", "critic_opponent.", 1)
            if opponent_key in modified_state_dict:
                modified_state_dict[opponent_key] = model_state_dict[ego_key].clone()
                print(f"[INFO] Loaded critic_ego weights to critic_opponent: {ego_key} -> {opponent_key}")
            else:
                print(f"[WARNING] Key {opponent_key} not found in model state dict, skipping...")

        self.alg.policy.load_state_dict(modified_state_dict)
        # --- load normalizers ---
        self.decoder_obs_normalizer.load_state_dict(loaded_dict["decoder_obs_normalizer_state_dict"])
        self.prior_obs_normalizer.load_state_dict(loaded_dict["prior_obs_normalizer_state_dict"])
        self.taskpolicy_obs_normalizer_ego.load_state_dict(loaded_dict["taskpolicy_obs_normalizer_ego_state_dict"])
        self.taskpolicy_obs_normalizer_opponent.load_state_dict(loaded_dict["taskpolicy_obs_normalizer_ego_state_dict"])

    def _switch_reward_config(self, agent_id: str, reward_cfg_class):
        """Switch reward configuration for a specific agent."""
        # Create new reward config instance
        new_reward_cfg = reward_cfg_class(ego_agent=agent_id)
        
        # Update environment config
        self.env.unwrapped.cfg.rewards[agent_id] = new_reward_cfg
        
        # Recreate reward manager with new config
        from isaaclab.managers import RewardManager
        self.env.unwrapped.reward_managers[agent_id] = RewardManager(
            new_reward_cfg, self.env.unwrapped
        )
        
        print(f"[SelfPlay] Switched {agent_id} reward config to {reward_cfg_class.__name__}")

    def _freeze_ego_policy(self):
        """Freeze ego agent (robot_A) policy parameters."""
        if not self.ego_frozen:
            self.freeze_network(self.alg.policy.taskpolicy_ego)
            self.freeze_network(self.alg.policy.critic_ego)
            self.ego_frozen = True
            print("[SelfPlay] Frozen ego_agent (robot_A) policy")

    def _unfreeze_ego_policy(self):
        """Unfreeze ego agent (robot_A) policy parameters."""
        if self.ego_frozen:
            self.activate_network(self.alg.policy.taskpolicy_ego)
            self.activate_network(self.alg.policy.critic_ego)
            self.ego_frozen = False
            print("[SelfPlay] Unfrozen ego_agent (robot_A) policy")

    def _freeze_opponent_policy(self):
        """Freeze opponent agent (robot_B) policy parameters."""
        if not self.opponent_frozen:
            self.freeze_network(self.alg.policy.taskpolicy_opponent)
            self.freeze_network(self.alg.policy.critic_opponent)
            self.opponent_frozen = True
            print("[SelfPlay] Frozen opponent_agent (robot_B) policy")

    def _unfreeze_opponent_policy(self):
        """Unfreeze opponent agent (robot_B) policy parameters."""
        if self.opponent_frozen:
            self.activate_network(self.alg.policy.taskpolicy_opponent)
            self.activate_network(self.alg.policy.critic_opponent)
            self.opponent_frozen = False
            print("[SelfPlay] Unfrozen opponent_agent (robot_B) policy")

    def _sync_ego_to_opponent(self):
        """Copy ego policy+critic (and std/normalizers if present) to opponent.
        
        IMPORTANT: Also sync optimizer state to avoid training instability.
        When copying weights, the optimizer's momentum/Adam state must match
        the new parameters, otherwise training can become unstable or crash.
        """
        # Policy / critic
        self.alg.policy.taskpolicy_opponent.load_state_dict(self.alg.policy.taskpolicy_ego.state_dict())
        self.alg.policy.critic_opponent.load_state_dict(self.alg.policy.critic_ego.state_dict())
        # Latent std
        if hasattr(self.alg.policy, "std_ego") and hasattr(self.alg.policy, "std_opponent"):
            self.alg.policy.std_opponent.data.copy_(self.alg.policy.std_ego.data)
        
        # CRITICAL: Reset optimizer state for opponent to avoid training instability
        # When copying weights, the optimizer's momentum/Adam state from ego may not
        # match the new opponent parameters, causing instability. Resetting ensures
        # a clean start for the newly copied parameters.
        # 
        # Alternative: We could sync optimizer state, but it's complex due to parameter
        # name mapping and potential structural differences. Resetting is safer.
        self.alg.optimizer_opponent = torch.optim.Adam(
            chain(
                self.alg.policy.taskpolicy_opponent.parameters(),
                self.alg.policy.critic_opponent.parameters(),
                [self.alg.policy.std_opponent]
            ),
            lr=self.alg.learning_rate_opponent
        )
        
        # Normalizers (optional) - manually copy buffers to avoid inference mode issues
        if getattr(self, "empirical_normalization", False):
            # Copy taskpolicy normalizer buffers
            self.taskpolicy_obs_normalizer_opponent._mean.data.copy_(self.taskpolicy_obs_normalizer_ego._mean.data)
            self.taskpolicy_obs_normalizer_opponent._var.data.copy_(self.taskpolicy_obs_normalizer_ego._var.data)
            self.taskpolicy_obs_normalizer_opponent._std.data.copy_(self.taskpolicy_obs_normalizer_ego._std.data)
            self.taskpolicy_obs_normalizer_opponent.count.data.copy_(self.taskpolicy_obs_normalizer_ego.count.data)
            # Copy privileged normalizer buffers
            self.privileged_obs_normalizer_opponent._mean.data.copy_(self.privileged_obs_normalizer_ego._mean.data)
            self.privileged_obs_normalizer_opponent._var.data.copy_(self.privileged_obs_normalizer_ego._var.data)
            self.privileged_obs_normalizer_opponent._std.data.copy_(self.privileged_obs_normalizer_ego._std.data)
            self.privileged_obs_normalizer_opponent.count.data.copy_(self.privileged_obs_normalizer_ego.count.data)

    def _sync_opponent_to_ego(self):
        """Copy opponent policy+critic (and std/normalizers if present) to ego.
        
        IMPORTANT: Also sync optimizer state to avoid training instability.
        When copying weights, the optimizer's momentum/Adam state must match
        the new parameters, otherwise training can become unstable or crash.
        """
        # Policy / critic
        self.alg.policy.taskpolicy_ego.load_state_dict(self.alg.policy.taskpolicy_opponent.state_dict())
        self.alg.policy.critic_ego.load_state_dict(self.alg.policy.critic_opponent.state_dict())
        # Latent std
        if hasattr(self.alg.policy, "std_ego") and hasattr(self.alg.policy, "std_opponent"):
            self.alg.policy.std_ego.data.copy_(self.alg.policy.std_opponent.data)
        
        # CRITICAL: Reset optimizer state for ego to avoid training instability
        # When copying weights, the optimizer's momentum/Adam state from opponent may not
        # match the new ego parameters, causing instability. Resetting ensures
        # a clean start for the newly copied parameters.
        # 
        # Alternative: We could sync optimizer state, but it's complex due to parameter
        # name mapping and potential structural differences. Resetting is safer.
        self.alg.optimizer_ego = torch.optim.Adam(
            chain(
                self.alg.policy.taskpolicy_ego.parameters(),
                self.alg.policy.critic_ego.parameters(),
                [self.alg.policy.std_ego]
            ),
            lr=self.alg.learning_rate_ego
        )
        
        # Normalizers (optional) - manually copy buffers to avoid inference mode issues
        if getattr(self, "empirical_normalization", False):
            # Copy taskpolicy normalizer buffers
            self.taskpolicy_obs_normalizer_ego._mean.data.copy_(self.taskpolicy_obs_normalizer_opponent._mean.data)
            self.taskpolicy_obs_normalizer_ego._var.data.copy_(self.taskpolicy_obs_normalizer_opponent._var.data)
            self.taskpolicy_obs_normalizer_ego._std.data.copy_(self.taskpolicy_obs_normalizer_opponent._std.data)
            self.taskpolicy_obs_normalizer_ego.count.data.copy_(self.taskpolicy_obs_normalizer_opponent.count.data)
            # Copy privileged normalizer buffers
            self.privileged_obs_normalizer_ego._mean.data.copy_(self.privileged_obs_normalizer_opponent._mean.data)
            self.privileged_obs_normalizer_ego._var.data.copy_(self.privileged_obs_normalizer_opponent._var.data)
            self.privileged_obs_normalizer_ego._std.data.copy_(self.privileged_obs_normalizer_opponent._std.data)
            self.privileged_obs_normalizer_ego.count.data.copy_(self.privileged_obs_normalizer_opponent.count.data)

    def _check_and_update_stage(self, current_iter: int):
        """Self-play schedule:
        - Start: train ego, freeze opponent
        - Every `stage3_switch_interval` iters:
            - copy weights from the just-trained agent to the other agent
            - switch which agent is trained (freeze/unfreeze)
        """
        # One-time init at iteration 0 (or when resuming with current_learning_iteration==0)
        if (not self._selfplay_initialized) and current_iter == 0:
            print(f"\n[SelfPlay] Init at iteration {current_iter}: train ego (freeze opponent)")
            self._unfreeze_ego_policy()
            self._freeze_opponent_policy()
            self._active_trainer = "ego"
            self._selfplay_initialized = True
            self._last_switch_iter = 0
            return

        # Switch boundary: at 500, 1000, 1500, ...
        if current_iter > 0 and (current_iter % self.stage3_switch_interval == 0):
            if self._last_switch_iter == current_iter:
                return
            self._last_switch_iter = current_iter
            # if self._active_trainer == "ego":
            #     print(f"\n[SelfPlay] Switch at iter {current_iter}: copy ego->opponent, then train opponent (freeze ego)")
            #     self._sync_ego_to_opponent()
            #     self._freeze_ego_policy()
            #     self._unfreeze_opponent_policy()
            #     self._active_trainer = "opponent"
            # else:
            #     print(f"\n[SelfPlay] Switch at iter {current_iter}: copy opponent->ego, then train ego (freeze opponent)")
            #     self._sync_opponent_to_ego()
            #     self._freeze_opponent_policy()
            #     self._unfreeze_ego_policy()
            #     self._active_trainer = "ego"

            self._sync_ego_to_opponent()
            

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        """Learn with self-play (stage 3 only)."""
        # Ensure both agents use SMPL rewards
        robot_a_reward_type = type(self.env.unwrapped.cfg.rewards.get("robot_A")).__name__
        robot_b_reward_type = type(self.env.unwrapped.cfg.rewards.get("robot_B")).__name__
        
        if robot_a_reward_type != "SMPLOLYMPICRewardsCfg":
            self._switch_reward_config("robot_A", combat_env_cfg.SMPLOLYMPICRewardsCfg)
        if robot_b_reward_type != "SMPLOLYMPICRewardsCfg":
            self._switch_reward_config("robot_B", combat_env_cfg.SMPLOLYMPICRewardsCfg)
        
        # Initialize stage 3: start with training ego, freezing opponent
        # (Actual freeze/unfreeze is handled in _check_and_update_stage at iter==0)
        if self.current_learning_iteration == 0:
            self._selfplay_initialized = False
        
        # Call parent learn method but override the training loop
        return self._learn_with_stages(num_learning_iterations, init_at_random_ep_len)

    def _learn_with_stages(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        """Custom learn method with stage transitions."""
        # Initialize writer (same as parent)
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter
                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter
                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # Randomize initial episode lengths
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        taskpolicy_obs, extras = self.env.get_observations()
        taskpolicy_obs_ego = taskpolicy_obs["robot_A"]
        taskpolicy_obs_opponent = taskpolicy_obs["robot_B"]
        privileged_obs_ego = extras["observations"]["robot_A"]["critic"]
        privileged_obs_opponent = extras["observations"]["robot_B"]["critic"]
        prior_obs_ego = extras["observations"]["robot_A"]["prior"]
        prior_obs_opponent = extras["observations"]["robot_B"]["prior"]
        decoder_obs_ego = extras["observations"]["robot_A"]["decoder"]
        decoder_obs_opponent = extras["observations"]["robot_B"]["decoder"]
        taskpolicy_obs_ego = taskpolicy_obs_ego.to(self.device)
        taskpolicy_obs_opponent = taskpolicy_obs_opponent.to(self.device)
        privileged_obs_ego = privileged_obs_ego.to(self.device)
        privileged_obs_opponent = privileged_obs_opponent.to(self.device)
        prior_obs_ego = self.prior_obs_normalizer(prior_obs_ego.reshape(self.env.num_envs, -1).to(self.device))
        prior_obs_opponent = self.prior_obs_normalizer(prior_obs_opponent.reshape(self.env.num_envs, -1).to(self.device))
        decoder_obs_ego = self.decoder_obs_normalizer(decoder_obs_ego.to(self.device))
        decoder_obs_opponent = self.decoder_obs_normalizer(decoder_obs_opponent.to(self.device))
        self.train_mode()

        # Book keeping
        ep_infos = []
        rewbuffer_ego = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        rewbuffer_opponent = deque(maxlen=100)
        cur_reward_sum_opponent = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_reward_sum_ego = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            
            # Check and update training stage
            self._check_and_update_stage(it)

            # Update reward schedule (AMP)
            if self.alg.has_discriminator:
                self.alg.update_reward_schedule(it)
                if it % 100 == 0:
                    print(f"[Epoch {it}] Reward weights: task_w={self.alg.task_reward_w:.3f}, disc_w={self.alg.disc_reward_w:.3f}")

            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(taskpolicy_obs_ego, taskpolicy_obs_opponent, 
                                           privileged_obs_ego, privileged_obs_opponent,
                                           prior_obs_ego, prior_obs_opponent,
                                           decoder_obs_ego, decoder_obs_opponent)
                    # Step the environment
                    obs, rewards, dones, infos = self.env.step(actions)
                    # Move to device and normalize
                    taskpolicy_obs_ego = self.taskpolicy_obs_normalizer_ego(obs["robot_A"].to(self.device))
                    taskpolicy_obs_opponent = self.taskpolicy_obs_normalizer_opponent(obs["robot_B"].to(self.device))
                    privileged_obs_ego = self.privileged_obs_normalizer_ego(infos["observations"]["robot_A"]["critic"].to(self.device))
                    privileged_obs_opponent = self.privileged_obs_normalizer_opponent(infos["observations"]["robot_B"]["critic"].to(self.device))
                    prior_obs_ego = self.prior_obs_normalizer(infos["observations"]["robot_A"]["prior"].reshape(self.env.num_envs, -1).to(self.device))
                    prior_obs_opponent = self.prior_obs_normalizer(infos["observations"]["robot_B"]["prior"].reshape(self.env.num_envs, -1).to(self.device))
                    decoder_obs_ego = self.decoder_obs_normalizer(infos["observations"]["robot_A"]["decoder"].to(self.device))
                    decoder_obs_opponent = self.decoder_obs_normalizer(infos["observations"]["robot_B"]["decoder"].to(self.device))
                    
                    # Extract AMP observations (if enabled)
                    if self.alg.has_discriminator:
                        amp_obs_ego = infos["observations"]["robot_A"]["amp"]
                        amp_obs_opponent = infos["observations"]["robot_B"]["amp"]
                        
                        amp_obs_ego_processed = torch.cat([
                            amp_obs_ego[:, -1, :],
                            amp_obs_ego[:, -2, :]
                        ], dim=-1)
                        
                        amp_obs_opponent_processed = torch.cat([
                            amp_obs_opponent[:, -1, :],
                            amp_obs_opponent[:, -2, :]
                        ], dim=-1)
                        
                        with torch.no_grad():
                            num_amp_obs_1_step = amp_obs_ego.shape[-1]
                            history_len = 2
                            
                            amp_obs_ego_norm = amp_obs_ego_processed.clone()
                            for h in range(history_len):
                                start_idx = h * num_amp_obs_1_step
                                end_idx = (h + 1) * num_amp_obs_1_step
                                self.amp_normalizer.eval()
                                amp_obs_ego_norm[:, start_idx:end_idx] = self.amp_normalizer(
                                    amp_obs_ego_processed[:, start_idx:end_idx]
                                )
                            
                            amp_obs_opponent_norm = amp_obs_opponent_processed.clone()
                            for h in range(history_len):
                                start_idx = h * num_amp_obs_1_step
                                end_idx = (h + 1) * num_amp_obs_1_step
                                self.amp_normalizer.eval()
                                amp_obs_opponent_norm[:, start_idx:end_idx] = self.amp_normalizer(
                                    amp_obs_opponent_processed[:, start_idx:end_idx]
                                )

                        infos["amp_obs_ego"] = amp_obs_ego_processed
                        infos["amp_obs_opponent"] = amp_obs_opponent_processed
                        infos["amp_obs_ego_norm"] = amp_obs_ego_norm  
                        infos["amp_obs_opponent_norm"] = amp_obs_opponent_norm
                        
                        disc_reward_ego = self.alg._calc_disc_reward(amp_obs_ego_norm)
                        disc_reward_opponent = self.alg._calc_disc_reward(amp_obs_opponent_norm)

                    rewards_ego = rewards["robot_A"].to(self.device)
                    rewards_opponent = rewards["robot_B"].to(self.device)
                    dones = dones.to(self.device)

                    # Mix task reward and disc reward (if AMP enabled)
                    if self.alg.has_discriminator:
                        task_reward_ego = rewards_ego.clone()
                        task_reward_opponent = rewards_opponent.clone()
                        
                        rewards_ego = (self.alg.task_reward_w * task_reward_ego + 
                                      self.alg.disc_reward_w * disc_reward_ego.squeeze(-1))
                        rewards_opponent = (self.alg.task_reward_w * task_reward_opponent + 
                                           self.alg.disc_reward_w * disc_reward_opponent.squeeze(-1))
                        
                    self.alg.process_env_step(rewards_ego, rewards_opponent, dones, infos)
                    
                    # Book keeping
                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        
                        cur_reward_sum_ego += rewards_ego
                        cur_reward_sum_opponent += rewards_opponent
                        cur_episode_length += 1
                        
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer_ego.extend(cur_reward_sum_ego[new_ids][:, 0].cpu().numpy().tolist())
                        rewbuffer_opponent.extend(cur_reward_sum_opponent[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum_ego[new_ids] = 0
                        cur_reward_sum_opponent[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # Compute returns
                self.alg.compute_returns(privileged_obs_ego, privileged_obs_opponent)

            # Update policy (with stage-aware freezing)
            loss_dict = self._update_with_stages()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            
            # Log info
            if self.log_dir is not None and not self.disable_logs:
                self._log_with_stages(locals(), rewbuffer_ego, rewbuffer_opponent, lenbuffer)
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def _update_with_stages(self):
        """Update policy with stage-aware freezing."""
        # Call parent update method
        loss_dict = self.alg.update()
        
        # If ego is frozen, we need to ensure its gradients are zeroed
        # The parent update already handles this through requires_grad=False,
        # but we can add additional safety checks here if needed
        
        return loss_dict

    def _log_with_stages(self, locs: dict, rewbuffer_ego, rewbuffer_opponent, lenbuffer):
        """Log with stage information."""
        # Call parent log method but add stage info
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # Log stage information
        if self.writer:
            self.writer.add_scalar("SelfPlay/current_stage", self.current_stage, locs["it"])
            self.writer.add_scalar("SelfPlay/ego_frozen", float(self.ego_frozen), locs["it"])
            self.writer.add_scalar("SelfPlay/opponent_frozen", float(self.opponent_frozen), locs["it"])

        # Log episode info
        ep_string = ""
        if locs["ep_infos"]:
            for robot in ["robot_A", "robot_B"]:
                if robot not in locs["ep_infos"][0]:
                    continue
                for key in locs["ep_infos"][0][robot]:
                    infotensor = torch.tensor([], device=self.device)
                    for ep_info in locs["ep_infos"]:
                        # handle scalar and zero dimensional tensor infos
                        if key not in ep_info[robot]:
                            continue
                        if not isinstance(ep_info[robot][key], torch.Tensor):
                            ep_info[robot][key] = torch.Tensor([ep_info[robot][key]])
                        if len(ep_info[robot][key].shape) == 0:
                            ep_info[robot][key] = ep_info[robot][key].unsqueeze(0)
                        infotensor = torch.cat((infotensor, ep_info[robot][key].to(self.device)))
                    value = torch.mean(infotensor)
                    # log to logger and terminal
                    if "/" in key:
                        self.writer.add_scalar(robot + "_" + key, value, locs["it"])
                        ep_string += f"""{f'{robot} {key}:':>{35}} {value:.4f}\n"""
                    else:
                        self.writer.add_scalar("Episode/" + robot + key, value, locs["it"])
                        ep_string += f"""{f'Mean episode {robot} {key}:':>{35}} {value:.4f}\n"""

        mean_std_ego = self.alg.policy.latent_std_ego.mean()
        mean_std_opponent = self.alg.policy.latent_std_opponent.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate_ego", self.alg.learning_rate_ego, locs["it"])
        self.writer.add_scalar("Loss/learning_rate_opponent", self.alg.learning_rate_opponent, locs["it"])

        # Policy
        self.writer.add_scalar("Policy/mean_noise_std_ego", mean_std_ego.item(), locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std_opponent", mean_std_opponent.item(), locs["it"])

        # Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # AMP logging - always log if discriminator exists (regardless of rewbuffer)
        if hasattr(self.alg, 'has_discriminator') and self.alg.has_discriminator:
            # Always log reward weights
            self.writer.add_scalar("AMP/task_reward_w", self.alg.task_reward_w, locs["it"])
            self.writer.add_scalar("AMP/disc_reward_w", self.alg.disc_reward_w, locs["it"])
            
            # Log discriminator metrics from loss_dict
            loss_dict = locs.get("loss_dict", {})
            if "disc_loss" in loss_dict:
                self.writer.add_scalar("AMP/disc_loss", loss_dict["disc_loss"], locs["it"])
            if "disc_agent_acc" in loss_dict:
                self.writer.add_scalar("AMP/disc_agent_acc", loss_dict["disc_agent_acc"], locs["it"])
            if "disc_demo_acc" in loss_dict:
                self.writer.add_scalar("AMP/disc_demo_acc", loss_dict["disc_demo_acc"], locs["it"])
            if "disc_grad_penalty" in loss_dict:
                self.writer.add_scalar("AMP/disc_grad_penalty", loss_dict["disc_grad_penalty"], locs["it"])
            # Additional AMP metrics if available
            if "disc_agent_replay_acc" in loss_dict:
                self.writer.add_scalar("AMP/disc_agent_replay_acc", loss_dict["disc_agent_replay_acc"], locs["it"])
            if "disc_agent_logit" in loss_dict:
                self.writer.add_scalar("AMP/disc_agent_logit", loss_dict["disc_agent_logit"], locs["it"])
            if "disc_agent_replay_logit" in loss_dict:
                self.writer.add_scalar("AMP/disc_agent_replay_logit", loss_dict["disc_agent_replay_logit"], locs["it"])
            if "disc_demo_logit" in loss_dict:
                self.writer.add_scalar("AMP/disc_demo_logit", loss_dict["disc_demo_logit"], locs["it"])
            if "disc_logit_loss" in loss_dict:
                self.writer.add_scalar("AMP/disc_logit_loss", loss_dict["disc_logit_loss"], locs["it"])

        # RND logging - always log if RND exists
        if hasattr(self.alg, 'rnd') and self.alg.rnd is not None:
            self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])

        # Training rewards
        if len(rewbuffer_ego) > 0:
            # Separate logging for intrinsic and extrinsic rewards (RND)
            if hasattr(self.alg, 'rnd') and self.alg.rnd is not None:
                erewbuffer = locs.get("erewbuffer", [])
                irewbuffer = locs.get("irewbuffer", [])
                if len(erewbuffer) > 0:
                    self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(erewbuffer), locs["it"])
                if len(irewbuffer) > 0:
                    self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(irewbuffer), locs["it"])
            # Separate logging for intrinsic and extrinsic rewards (RND)
            if hasattr(self.alg, 'rnd') and self.alg.rnd is not None:
                erewbuffer = locs.get("erewbuffer", [])
                irewbuffer = locs.get("irewbuffer", [])
                if len(erewbuffer) > 0:
                    self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(erewbuffer), locs["it"])
                if len(irewbuffer) > 0:
                    self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(irewbuffer), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            
            # AMP logging - always log if discriminator exists
            if hasattr(self.alg, 'has_discriminator') and self.alg.has_discriminator:
                # Always log reward weights
                self.writer.add_scalar("AMP/task_reward_w", self.alg.task_reward_w, locs["it"])
                self.writer.add_scalar("AMP/disc_reward_w", self.alg.disc_reward_w, locs["it"])
                
                # Log discriminator metrics from loss_dict
                loss_dict = locs.get("loss_dict", {})
                if "disc_loss" in loss_dict:
                    self.writer.add_scalar("AMP/disc_loss", loss_dict["disc_loss"], locs["it"])
                if "disc_agent_acc" in loss_dict:
                    self.writer.add_scalar("AMP/disc_agent_acc", loss_dict["disc_agent_acc"], locs["it"])
                if "disc_demo_acc" in loss_dict:
                    self.writer.add_scalar("AMP/disc_demo_acc", loss_dict["disc_demo_acc"], locs["it"])
                if "disc_grad_penalty" in loss_dict:
                    self.writer.add_scalar("AMP/disc_grad_penalty", loss_dict["disc_grad_penalty"], locs["it"])
                # Additional AMP metrics if available
                if "disc_agent_replay_acc" in loss_dict:
                    self.writer.add_scalar("AMP/disc_agent_replay_acc", loss_dict["disc_agent_replay_acc"], locs["it"])
                if "disc_agent_logit" in loss_dict:
                    self.writer.add_scalar("AMP/disc_agent_logit", loss_dict["disc_agent_logit"], locs["it"])
                if "disc_agent_replay_logit" in loss_dict:
                    self.writer.add_scalar("AMP/disc_agent_replay_logit", loss_dict["disc_agent_replay_logit"], locs["it"])
                if "disc_demo_logit" in loss_dict:
                    self.writer.add_scalar("AMP/disc_demo_logit", loss_dict["disc_demo_logit"], locs["it"])
                if "disc_logit_loss" in loss_dict:
                    self.writer.add_scalar("AMP/disc_logit_loss", loss_dict["disc_logit_loss"], locs["it"])
            
            # Training rewards
            self.writer.add_scalar("Train/mean_reward_ego", statistics.mean(rewbuffer_ego), locs["it"])
            self.writer.add_scalar("Train/mean_reward_opponent", statistics.mean(rewbuffer_opponent), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), locs["it"])
            
            # Time-based logging (not supported by wandb)
            if self.logger_type != "wandb":
                self.writer.add_scalar("Train/mean_reward_ego/time", statistics.mean(rewbuffer_ego), self.tot_time)
                self.writer.add_scalar("Train/mean_reward_opponent/time", statistics.mean(rewbuffer_opponent), self.tot_time)
                self.writer.add_scalar("Train/mean_episode_length/time", statistics.mean(lenbuffer), self.tot_time)

        str_header = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} (Stage {self.current_stage}) \033[0m "

        if len(rewbuffer_ego) > 0:
            log_string = (
                f"""{'#' * 80}\n"""
                f"""{str_header.center(80, ' ')}\n\n"""
                f"""{'Computation:':>{35}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std (ego):':>{35}} {mean_std_ego.item():.2f}\n"""
                f"""{'Mean action noise std (opponent):':>{35}} {mean_std_opponent.item():.2f}\n"""
            )
            # Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{35}} {value:.4f}\n"""
            
            # RND logging
            if hasattr(self.alg, 'rnd') and self.alg.rnd is not None:
                erewbuffer = locs.get('erewbuffer', [])
                irewbuffer = locs.get('irewbuffer', [])
                if len(erewbuffer) > 0:
                    log_string += f"""{'Mean extrinsic reward:':>{35}} {statistics.mean(erewbuffer):.2f}\n"""
                if len(irewbuffer) > 0:
                    log_string += f"""{'Mean intrinsic reward:':>{35}} {statistics.mean(irewbuffer):.2f}\n"""
            
            # AMP logging - always print if discriminator exists
            if hasattr(self.alg, 'has_discriminator') and self.alg.has_discriminator:
                log_string += (
                    f"""{'AMP task reward weight:':>{35}} {self.alg.task_reward_w:.4f}\n"""
                    f"""{'AMP disc reward weight:':>{35}} {self.alg.disc_reward_w:.4f}\n"""
                )
                loss_dict = locs.get("loss_dict", {})
                if "disc_loss" in loss_dict:
                    log_string += (
                        f"""{'AMP disc loss:':>{35}} {loss_dict['disc_loss']:.4f}\n"""
                    )
                if "disc_agent_acc" in loss_dict:
                    log_string += f"""{'AMP disc agent acc:':>{35}} {loss_dict['disc_agent_acc']:.4f}\n"""
                if "disc_demo_acc" in loss_dict:
                    log_string += f"""{'AMP disc demo acc:':>{35}} {loss_dict['disc_demo_acc']:.4f}\n"""
                if "disc_grad_penalty" in loss_dict:
                    log_string += f"""{'AMP disc grad penalty:':>{35}} {loss_dict['disc_grad_penalty']:.4f}\n"""
            
            # Rewards
            log_string += f"""{'Mean reward (ego):':>{35}} {statistics.mean(rewbuffer_ego):.2f}\n"""
            log_string += f"""{'Mean reward (opponent):':>{35}} {statistics.mean(rewbuffer_opponent):.2f}\n"""
            log_string += f"""{'Mean episode length:':>{35}} {statistics.mean(lenbuffer):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * 80}\n"""
                f"""{str_header.center(80, ' ')}\n\n"""
                f"""{'Computation:':>{35}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std (ego):':>{35}} {mean_std_ego.item():.2f}\n"""
                f"""{'Mean action noise std (opponent):':>{35}} {mean_std_opponent.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{35}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * 80}\n"""
            f"""{'Total timesteps:':>{35}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{35}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{35}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{35}} {time.strftime(
                "%H:%M:%S",
                time.gmtime(
                    self.tot_time / (locs['it'] - locs['start_iter'] + 1)
                    * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
                )
            )}\n"""
        )
        print(log_string)
