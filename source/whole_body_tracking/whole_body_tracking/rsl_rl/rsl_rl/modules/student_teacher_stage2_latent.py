# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation
from rsl_rl.modules.fsq import FSQBottleneck
from rsl_rl.modules.vq_vae import VQCodebook
from collections import deque

class StudentTeacherStage2Latent(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_student_obs,
        num_teacher_obs,
        num_encoder_obs,
        num_prior_obs,
        num_actions,
        prior_obs_w_latent: bool = False,
        student_hidden_dims=[256, 256, 256],
        teacher_hidden_dims=[256, 256, 256],
        encoder_hidden_dims=[256, 256, 256],
        prior_hidden_dims=[256, 256, 256],
        latent_dim: int = 64,
        encoder_history_length: int = 1,
        normalize_z: bool = False,
        activation: str = "elu",
        init_noise_std: float = 0.1,
        use_fsq: bool = False,
        fsq_levels=[8, 8, 8],
        use_prior: bool = True,
        encoder_vae: bool | None = None,
        use_vq: bool = False,
        vq_num_codes: int = 512,
        vq_beta: float = 0.25,
        record_code: bool = False,
        **kwargs,
    ):
        if kwargs:
            print(
                "StudentTeacher.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        activation = resolve_nn_activation(activation)
        self.loaded_teacher = False  # indicates if teacher has been loaded
        self.prior_obs_w_latent = prior_obs_w_latent
        self.use_fsq = use_fsq
        self.use_prior = use_prior
        # encoder_vae controls whether encoder outputs (mu, logvar) for a VAE-style latent.
        # By default, it follows use_prior to keep backward compatibility.
        self.encoder_vae = encoder_vae if encoder_vae is not None else use_prior

        # VQ quantization flags
        self.use_vq = use_vq
        if self.use_fsq and self.use_vq:
            raise ValueError("use_fsq and use_vq cannot both be True.")
        # FSQ quantization (directly on latent_dim without dimension change)
        if self.use_fsq:
            # Only create FSQ modules when FSQ is enabled
            self.fsq_encoder = FSQBottleneck(latent_dim=latent_dim, levels=fsq_levels, enabled=True)
            # Prior-side FSQ bottleneck is only needed when we have a learnable prior
            self.fsq_prior = FSQBottleneck(latent_dim=latent_dim, levels=fsq_levels, enabled=True) if self.use_prior else None
        else:
            self.fsq_encoder = None
            self.fsq_prior = None

        # VQ-VAE codebook quantizer on encoder latent (no prior-side VQ for now)
        if self.use_vq:
            self.vq_encoder = VQCodebook(num_codes=vq_num_codes, latent_dim=latent_dim, beta=vq_beta)
        else:
            self.vq_encoder = None
        
        # Student input includes latent (FSQ maintains same dimension as latent_dim)
        
        mlp_input_dim_student = num_student_obs + latent_dim
        mlp_input_dim_teacher = num_teacher_obs
        mlp_input_dim_encoder = num_encoder_obs
        mlp_input_dim_prior = num_prior_obs
        
        # student
        student_layers = []
        student_layers.append(nn.Linear(mlp_input_dim_student, student_hidden_dims[0]))
        student_layers.append(activation)
        for layer_index in range(len(student_hidden_dims)):
            if layer_index == len(student_hidden_dims) - 1:
                student_layers.append(nn.Linear(student_hidden_dims[layer_index], num_actions))
            else:
                student_layers.append(nn.Linear(student_hidden_dims[layer_index], student_hidden_dims[layer_index + 1]))
                student_layers.append(activation)
        self.student = nn.Sequential(*student_layers)

        # teacher
        teacher_layers = []
        teacher_layers.append(nn.Linear(mlp_input_dim_teacher, teacher_hidden_dims[0]))
        teacher_layers.append(activation)
        for layer_index in range(len(teacher_hidden_dims)):
            if layer_index == len(teacher_hidden_dims) - 1:
                teacher_layers.append(nn.Linear(teacher_hidden_dims[layer_index], num_actions))
            else:
                teacher_layers.append(nn.Linear(teacher_hidden_dims[layer_index], teacher_hidden_dims[layer_index + 1]))
                teacher_layers.append(activation)
        self.teacher = nn.Sequential(*teacher_layers)
        self.teacher.eval()

        # encoder
        encoder_layers = []
        encoder_layers.append(nn.Linear(mlp_input_dim_encoder, encoder_hidden_dims[0]))
        encoder_layers.append(activation)
        for layer_index in range(len(encoder_hidden_dims)):
            if layer_index == len(encoder_hidden_dims) - 1:
                encoder_layers.append(
                    nn.Linear(
                        encoder_hidden_dims[layer_index],
                        2 * latent_dim if self.encoder_vae else latent_dim,
                    )
                )
            else:
                encoder_layers.append(nn.Linear(encoder_hidden_dims[layer_index], encoder_hidden_dims[layer_index + 1]))
                encoder_layers.append(activation)
        self.encoder = nn.Sequential(*encoder_layers)
        
        # prior
        if self.use_prior:
            prior_layers = []
            prior_layers.append(nn.Linear(mlp_input_dim_prior, prior_hidden_dims[0]))
            prior_layers.append(activation)
            for layer_index in range(len(prior_hidden_dims)):
                if layer_index == len(prior_hidden_dims) - 1:
                    # Always output mean and log-variance; FSQ is applied on sampled z later.
                    prior_layers.append(nn.Linear(prior_hidden_dims[layer_index], 2 * latent_dim))
                else:
                    prior_layers.append(
                        nn.Linear(prior_hidden_dims[layer_index], prior_hidden_dims[layer_index + 1])
                    )
                    prior_layers.append(activation)
            self.prior = nn.Sequential(*prior_layers)
        else:
            self.prior = None
        
        print(f"Student MLP: {self.student}")
        print(f"Teacher MLP: {self.teacher}")
        print(f"Encoder MLP: {self.encoder}")
        print(f"Prior MLP: {self.prior}")
        if record_code:
            self.vq_code_sequence = deque([], maxlen=10000)
        self.record_code = record_code
        self.normalize_z = normalize_z
        # action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    def reset(self, dones=None, hidden_states=None):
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
        mean = self.student(observations)
        std = self.std.expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations):
        self.update_distribution(observations)
        return self.distribution.sample()

    def act_inference(self, observations):
        actions_mean = self.student(observations)
        return actions_mean

    def act_inference_play(self, obs, encoder_obs, prior_obs, prior_latent): # For stage2
        """Inference helper for stage2 play / stage3.

        When a learnable prior is available (use_prior=True), this uses the prior latent as in the
        original PULSE formulation. For configurations without a prior (use_prior=False), it falls
        back to using the provided prior_latent if given, otherwise the encoder latent.
        """
        # Always compute encoder latent from the latest encoder observation.
        encoder_z, _, _ = self.encode(encoder_obs[:, -1])
        if self.record_code:
            vq_info = getattr(self, "last_encoder_vq_info", None)
            if vq_info is not None:
                indices = vq_info["indices"]  # [num_envs, code_dim] or [num_envs].
                self.vq_code_sequence.append(indices.cpu().numpy())
        self.use_prior = False
        if self.use_prior and self.prior is not None:
            # Standard path: use prior conditioned on observations (and optional prior_latent).
            prior_obs_flat = prior_obs.reshape(prior_obs.shape[0], -1)
            if self.prior_obs_w_latent and prior_latent is not None:
                prior_obs_flat = torch.cat((prior_obs_flat, prior_latent), dim=-1)
            prior_z, _, _ = self.prior_encode(prior_obs_flat)
            z = torch.nn.functional.normalize(prior_z)
        else:
            # fall back to the encoder latent.
            z = encoder_z

        student_obs = torch.cat([obs, z], dim=-1)
        actions_mean = self.student(student_obs)
        return actions_mean, z
    
    def evaluate(self, teacher_observations):
        with torch.no_grad():
            actions = self.teacher(teacher_observations)
        return actions

    def load_state_dict(self, state_dict, strict=True):
        """Load the parameters of the student and teacher networks.

        Args:
            state_dict (dict): State dictionary of the model.
            strict (bool): Whether to strictly enforce that the keys in state_dict match the keys returned by this
                           module's state_dict() function.

        Returns:
            bool: Whether this training resumes a previous training. This flag is used by the `load()` function of
                  `OnPolicyRunner` to determine how to load further parameters.
        """

        # check if state_dict contains teacher and student or just teacher parameters
        if any("actor" in key for key in state_dict.keys()):  # loading parameters from rl training
            # rename keys to match teacher and remove critic parameters
            teacher_state_dict = {}
            for key, value in state_dict.items():
                if "actor." in key:
                    teacher_state_dict[key.replace("actor.", "")] = value
            self.teacher.load_state_dict(teacher_state_dict, strict=strict)
            # also load recurrent memory if teacher is recurrent
            if self.is_recurrent and self.teacher_recurrent:
                raise NotImplementedError("Loading recurrent memory for the teacher is not implemented yet")  # TODO
            # set flag for successfully loading the parameters
            self.loaded_teacher = True
            self.teacher.eval()
            return False
        elif any("student" in key for key in state_dict.keys()):  # loading parameters from distillation training
            super().load_state_dict(state_dict, strict=strict)
            # set flag for successfully loading the parameters
            self.loaded_teacher = True
            self.teacher.eval()
            return True
        else:
            raise ValueError("state_dict does not contain student or teacher parameters")

    def get_hidden_states(self):
        return None

    def detach_hidden_states(self, dones=None):
        pass
    
    def encode(self, encoder_observations):
        """Encode observations into latent vectors using the encoder network.
        Args:
            encoder_observations (torch.Tensor): Observations for the encoder network.
        Returns:
            tuple: (sample_z, mu, logvar)
                - sample_z: Quantized (if FSQ enabled) or continuous latent vector
                - mu: Mean of the latent distribution
                - logvar: Log variance of the latent distribution
        """
        encoder_output = self.encoder(encoder_observations)
        if self.encoder_vae:
            # VAE-style encoder: output is (mu, logvar)
            mu, logvar = torch.chunk(encoder_output, 2, dim=-1)
            logvar = torch.clamp(logvar, min=-5, max=2)
            std = torch.exp(0.5 * logvar) + 1e-7
            eps = torch.randn_like(std)
            z_continuous = mu + eps * std  # VAE reparameterization trick
        else:
            # Deterministic encoder: treat encoder output directly as latent.
            z_continuous = encoder_output
            # Provide dummy mu/logvar tensors for API compatibility; they are not
            # used when encoder_vae is False.
            mu = torch.zeros_like(z_continuous)
            logvar = torch.zeros_like(z_continuous)
        
        # Apply quantization (FSQ or VQ) on latent if enabled
        if self.use_fsq and self.fsq_encoder is not None:
            z_quantized, fsq_info = self.fsq_encoder(z_continuous)
            # FSQ already applies STE internally
            self.last_encoder_fsq_info = fsq_info
            sample_z = z_quantized
        elif self.use_vq and self.vq_encoder is not None:
            z_quantized, vq_info = self.vq_encoder(z_continuous)
            self.last_encoder_vq_info = vq_info
            sample_z = z_quantized
        else:
            # No quantization - use continuous latent space
            sample_z = z_continuous
        
        # Optional: normalize latent vector
        # TODO normalize latentz
        if self.normalize_z:
            sample_z = nn.functional.normalize(sample_z, dim=-1)
        return sample_z, mu, logvar
    
    def residual_encode(self, encoder_observations, prior_mu):

        """Encode observations into latent vectors using the encoder network.

        Args:
            encoder_observations (torch.Tensor): Observations for the encoder network.
            prior_observations (torch.Tensor): Observations for the prior network.

        Returns:
            torch.Tensor: Latent vectors.
        """
        encoder_output = self.encoder(encoder_observations)
        mu, logvar = torch.chunk(encoder_output, 2, dim=-1)
        logvar = torch.clamp(logvar, min=-5, max=2)
        std = torch.exp(0.5 * logvar) + 1e-7
        eps = torch.randn_like(std)
        sample_z = mu + prior_mu + eps * std
        return sample_z, mu, logvar
    
    def prior_encode(self, prior_observations):

        """Encode observations into latent vectors using the prior network.

        Args:
            prior_observations (torch.Tensor): Observations for the prior network.

        Returns:
            torch.Tensor: Latent vectors.
        """
        if not self.use_prior or self.prior is None:
            raise RuntimeError("prior_encode() called but use_prior=False or prior network is not initialized.")

        prior_output = self.prior(prior_observations)
        mu, logvar = torch.chunk(prior_output, 2, dim=-1)
        logvar = torch.clamp(logvar, min=-5, max=2)
        std = torch.exp(0.5 * logvar) + 1e-7
        eps = torch.randn_like(std)
        z_continuous = mu + eps * std  # VAE reparameterization trick
        
        # Apply FSQ quantization with Straight-Through Estimator (STE) if enabled
        if self.use_fsq:
            z_quantized, fsq_info = self.fsq_prior(z_continuous)
            # FSQ already applies STE internally: z_quantized = z_continuous + (quantize(z) - z_continuous).detach()
            # This allows gradients to flow back to z_continuous (and thus to mu, logvar)
            
            # Store FSQ info for potential logging
            self.last_prior_fsq_info = fsq_info
            
            # Use quantized version for forward pass
            sample_z = z_quantized
        else:
            # No quantization - use continuous latent space
            sample_z = z_continuous

        return sample_z, mu, logvar
