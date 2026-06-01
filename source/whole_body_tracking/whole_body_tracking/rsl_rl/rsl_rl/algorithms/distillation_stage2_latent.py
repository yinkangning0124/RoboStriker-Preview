# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# torch
import torch
import torch.nn as nn
import torch.optim as optim

# rsl-rl
from rsl_rl.modules import StudentTeacherStage2Latent
from rsl_rl.storage import RolloutStorageStage2Latent

class DistillationStage2Latent:
    """Distillation algorithm for training a student model to mimic a teacher model."""

    policy: StudentTeacherStage2Latent
    """The student teacher model."""

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        gradient_length=15,
        learning_rate=1e-3,
        learning_rate_encoder=1e-3,
        learning_rate_prior=1e-3,
        start_kl=0.01,
        end_kl=0.001,
        warmup_iters=3000,
        anneal_iters=6000,
        max_grad_norm=None,
        loss_type="L2",
        latent_reg=False,
        latent_ref_coef=0.1,
        device="cpu",
        use_fsq=False,
        use_prior=True,
        inverse_kl: bool = False,
        standard_gaussian_kl: bool = False,
        vq_commit_coef: float = 0.0,
        vq_codebook_coef: float = 0.0,
        prior_obs_w_latent=False,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ):
        # device-related parameters
        self.device = device
        self.use_fsq = use_fsq
        self.use_prior = use_prior
        self.inverse_kl = inverse_kl
        self.standard_gaussian_kl = standard_gaussian_kl
        self.vq_commit_coef = vq_commit_coef
        self.vq_codebook_coef = vq_codebook_coef
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        self.rnd = None  # TODO: remove when runner has a proper base class

        # distillation components
        self.policy = policy
        self.policy.to(self.device)
        self.storage = None  # initialized later
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate) # TODO separate optimizers for encoder and prior later if needed
        self.transition = RolloutStorageStage2Latent.Transition()
        self.last_hidden_states = None

        # distillation parameters
        self.num_learning_epochs = num_learning_epochs
        self.gradient_length = gradient_length
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.start_kl_coef = start_kl
        self.end_kl_coef = end_kl
        self.warmup_iters = warmup_iters
        self.anneal_iters = anneal_iters
        # initialize the loss function
        if loss_type == "L2":
            self.loss_fn = nn.functional.mse_loss
        elif loss_type == "huber":
            self.loss_fn = nn.functional.huber_loss
        elif loss_type == "L1":
            self.loss_fn = nn.functional.l1_loss
        else:
            raise ValueError(f"Unknown loss type: {loss_type}. Supported types are: mse, huber")
        self.latent_reg = latent_reg
        self.latent_reg_coef = latent_ref_coef
        self.num_updates = 0

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, student_obs_shape, teacher_obs_shape, 
        encoder_obs_shape, prior_obs_shape, latent_shape, actions_shape
    ):
        # create rollout storage
        self.storage = RolloutStorageStage2Latent(
            training_type,
            num_envs,
            num_transitions_per_env,
            student_obs_shape,
            teacher_obs_shape,
            encoder_obs_shape,
            prior_obs_shape,
            latent_shape,
            actions_shape,
            None,
            self.device,
        )

    def encode(self, encoder_obs):
        encoder_z, _, _ = self.policy.encode(encoder_obs)
        return encoder_z
        
    def act(self, obs, teacher_obs, encoder_z, encoder_obs, prior_obs):
        # compute the actions
        student_obs = torch.cat([obs, encoder_z], dim=-1)
        self.transition.actions = self.policy.act(student_obs).detach()
        self.transition.privileged_actions = self.policy.evaluate(teacher_obs).detach()
        # record the observations
        self.transition.student_observations = obs
        self.transition.teacher_observations = teacher_obs
        self.transition.encoder_observations = encoder_obs
        self.transition.prior_observations = prior_obs
        self.transition.encoder_z = encoder_z
        
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        # record the rewards and dones
        self.transition.rewards = rewards
        self.transition.dones = dones
        # record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def update(self, learning_iter):
        self.num_updates += 1
        mean_behavior_loss = 0
        mean_kl_loss = 0
        mean_latent_reg_loss = 0
        loss = 0
        cnt = 0
        kl_coef = self.anneal_kl_coef(learning_iter)
        for epoch in range(self.num_learning_epochs):
            self.policy.reset(hidden_states=self.last_hidden_states)
            self.policy.detach_hidden_states()
            for teacher_obs, student_obs, encoder_obs, prior_obs, _, actions, privileged_actions, dones in self.storage.generator():

                # inference the student for gradient computation
                encoder_z, encoder_mu, encoder_logvar = self.policy.encode(encoder_obs[:, -1])
                past_encoder_z, past_encoder_mu, past_encoder_logvar = self.policy.encode(encoder_obs[:, 0])
                obs = torch.cat([student_obs, encoder_z], dim=-1)
                actions = self.policy.act_inference(obs)
                # behavior cloning loss
                behavior_loss = self.loss_fn(actions, privileged_actions)
                # KL / prior-related loss (optional)
                if self.use_prior:
                    prior_z, prior_mu, prior_logvar = self.policy.prior_encode(prior_obs)  # NOTE use student obs directly
                    kl_tensor = self.compute_kl_loss(prior_mu, prior_logvar, encoder_mu, encoder_logvar)
                    kl_loss = torch.mean(torch.sum(kl_tensor, dim=-1))
                    loss = behavior_loss + kl_loss * kl_coef
                    mean_kl_loss += kl_loss.item()
                elif self.standard_gaussian_kl and getattr(self.policy, "encoder_vae", False):
                    # KL(q(z|x) || N(0, I)) with q given by encoder_mu/logvar
                    kl_tensor = 0.5 * (
                        encoder_mu.pow(2)
                        + torch.exp(encoder_logvar)
                        - encoder_logvar
                        - 1.0
                    )
                    kl_loss = torch.mean(torch.sum(kl_tensor, dim=-1))
                    loss = behavior_loss + kl_loss * kl_coef
                    mean_kl_loss += kl_loss.item()
                else:
                    kl_loss = torch.tensor(0.0, device=self.device)
                    loss = behavior_loss
                mean_behavior_loss += behavior_loss.item()
                cnt += 1
                if self.latent_reg:
                    # latent reg loss
                    latent_reg_loss = self.loss_fn(encoder_z, past_encoder_z)
                    loss += self.latent_reg_coef * latent_reg_loss
                    mean_latent_reg_loss += latent_reg_loss.item()

                # VQ-VAE auxiliary losses (if enabled)
                if getattr(self.policy, "use_vq", False) and (self.vq_commit_coef > 0.0 or self.vq_codebook_coef > 0.0):
                    vq_info = getattr(self.policy, "last_encoder_vq_info", None)
                    if vq_info is not None:
                        commit_loss = vq_info.get("commit_loss", 0.0)
                        codebook_loss = vq_info.get("codebook_loss", 0.0)
                        if isinstance(commit_loss, torch.Tensor):
                            loss = loss + self.vq_commit_coef * commit_loss
                        if isinstance(codebook_loss, torch.Tensor):
                            loss = loss + self.vq_codebook_coef * codebook_loss
                # gradient step
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.policy.detach_hidden_states()
                    loss = 0

                # reset dones
                self.policy.reset(dones.view(-1))
                self.policy.detach_hidden_states(dones.view(-1))

        mean_behavior_loss /= cnt
        mean_kl_loss /= cnt
        mean_latent_reg_loss /= cnt
        self.storage.clear()
        self.last_hidden_states = self.policy.get_hidden_states()
        self.policy.detach_hidden_states()

        # construct the loss dictionary
        loss_dict = {"behavior": mean_behavior_loss,
                     "kl_loss": mean_kl_loss,
                     "kl_coef": kl_coef,
                     "latent_reg_loss": mean_latent_reg_loss}

        # Add FSQ statistics if available
        if hasattr(self.policy, 'use_fsq') and self.policy.use_fsq:
            if hasattr(self.policy, 'last_encoder_fsq_info'):
                fsq_info = self.policy.last_encoder_fsq_info
                loss_dict["fsq_encoder_perplexity"] = fsq_info.get("perplexity", 0.0)
                loss_dict["fsq_encoder_usage"] = fsq_info.get("usage_ratio", 0.0)
            if hasattr(self.policy, 'last_prior_fsq_info'):
                fsq_info = self.policy.last_prior_fsq_info
                loss_dict["fsq_prior_perplexity"] = fsq_info.get("perplexity", 0.0)
                loss_dict["fsq_prior_usage"] = fsq_info.get("usage_ratio", 0.0)
        # Add VQ-VAE statistics if available
        if hasattr(self.policy, 'use_vq') and self.policy.use_vq:
            vq_info = getattr(self.policy, "last_encoder_vq_info", None)
            if vq_info is not None:
                loss_dict["vq_encoder_perplexity"] = vq_info.get("perplexity", 0.0)
                loss_dict["vq_encoder_usage"] = vq_info.get("usage_ratio", 0.0)
                loss_dict["vq_encoder_codebook_size"] = vq_info.get("codebook_size", 0)
        return loss_dict

    
    def anneal_kl_coef(self, learning_iter):  
        if learning_iter < self.warmup_iters:
            return self.start_kl_coef
        
        elif self.warmup_iters <= learning_iter < self.anneal_iters:
            # Linear interpolation from start_kl → end_kl
            progress = (learning_iter - self.warmup_iters) / (self.anneal_iters - self.warmup_iters)
            return self.start_kl_coef + (self.end_kl_coef - self.start_kl_coef) * progress
        
        else:
            return self.end_kl_coef
    
    def compute_kl_loss(self, prior_mu, prior_logvar, encoder_mu, encoder_logvar):
        if self.inverse_kl:
            # KL(Prior || Encoder)
            return 0.5 * (
                encoder_logvar
                - prior_logvar
                + torch.exp(prior_logvar) / torch.exp(encoder_logvar)
                + (prior_mu - encoder_mu) ** 2 / torch.exp(encoder_logvar)
                - 1
            )
        else:
            # KL(Encoder || Prior)
            return 0.5 * (
                prior_logvar
                - encoder_logvar
                + torch.exp(encoder_logvar) / torch.exp(prior_logvar)
                + (encoder_mu - prior_mu) ** 2 / torch.exp(prior_logvar)
                - 1
            )
    
    def compute_fsq_nll_loss(self, prior_mu, prior_logvar, encoder_z_quantized):
        """
        We calculate Negative Log-Likelihood (NLL).
        We want to maximize the probability of 'target' appearing in the Prior's distribution.
        """
        target = encoder_z_quantized.detach()

        # NLL Loss formula (simplified): 0.5 * (log(var) + (x - mu)^2 / var)
        var = torch.exp(prior_logvar)
        loss = 0.5 * (prior_logvar + (target - prior_mu)**2 / var)
        
        return loss.mean()
    """
    Helper functions
    """

    def broadcast_parameters(self):
        """Broadcast model parameters to all GPUs."""
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])

    def reduce_parameters(self):
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)
        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in self.policy.parameters():
            if param.grad is not None:
                numel = param.numel()
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # update the offset for the next parameter
                offset += numel
