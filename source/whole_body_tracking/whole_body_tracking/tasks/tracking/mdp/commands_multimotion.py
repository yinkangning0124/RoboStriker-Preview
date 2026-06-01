from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, List, Optional

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ============================== #
#          MotionLoader          #
# ============================== #
class MotionLoader:
    def __init__(self, motion_file: str, body_indexes: Sequence[int], device: str = "cpu"):
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        data = np.load(motion_file)
        self.fps = data["fps"]
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)          # (T, dof)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)          # (T, dof)
        self._body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)       # (T, B_all, 3)
        self._body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)     # (T, B_all, 4)
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)  # (T,B_all,3)
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)  # (T,B_all,3)
        self._body_indexes = body_indexes
        self.time_step_total = self.joint_pos.shape[0]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]


# ============================== #
#          MotionCommand         #
# ============================== #
class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # Robot and indices.
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        motion_files = []
        # --- Support multiple motions while preserving backward compatibility. ---
        if os.path.isfile(self.cfg.motion_file):
            motion_files.append(self.cfg.motion_file)
        else:
            for motion_file in os.listdir(self.cfg.motion_file):
                motion_files.append(os.path.join(self.cfg.motion_file, motion_file))

        self.motions: List[MotionLoader] = [MotionLoader(f, self.body_indexes, device=self.device) for f in motion_files]
        self.M = len(self.motions)

        # --- Concatenate multiple motions along the time dimension into large tensors. ---
        # This uses one index_select and avoids per-environment loops.
        self.m_time_totals = torch.tensor([m.time_step_total for m in self.motions], dtype=torch.long, device=self.device)  # [M]
        self.m_time_offsets = torch.zeros(self.M, dtype=torch.long, device=self.device)                                 # [M]
        if self.M > 1:
            self.m_time_offsets[1:] = torch.cumsum(self.m_time_totals[:-1], dim=0)                                      # [M]
        self.total_T = int(self.m_time_totals.sum().item())

        self.cat_joint_pos = torch.cat([m.joint_pos for m in self.motions], dim=0).contiguous()                  # (sumT, dof)
        self.cat_joint_vel = torch.cat([m.joint_vel for m in self.motions], dim=0).contiguous()                  # (sumT, dof)
        self.cat_body_pos_w = torch.cat([m.body_pos_w for m in self.motions], dim=0).contiguous()                # (sumT, B, 3)
        self.cat_body_quat_w = torch.cat([m.body_quat_w for m in self.motions], dim=0).contiguous()              # (sumT, B, 4)
        self.cat_body_lin_vel_w = torch.cat([m.body_lin_vel_w for m in self.motions], dim=0).contiguous()        # (sumT, B, 3)
        self.cat_body_ang_vel_w = torch.cat([m.body_ang_vel_w for m in self.motions], dim=0).contiguous()        # (sumT, B, 3)

        # (motion_id, time_step) for each environment.
        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Relative-pose caches.
        B = len(self.cfg.body_names)
        self.body_pos_relative_w = torch.zeros(self.num_envs, B, 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, B, 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        # --- Adaptive sampling state: global bins plus segmented convolution. ---
        sim_step = 1.0 / (env.cfg.decimation * env.cfg.sim.dt)
        self.m_bin_count = torch.tensor([int(m.time_step_total // sim_step) + 1 for m in self.motions],
                                        dtype=torch.long, device=self.device)                                                # [M]
        self.total_bins = int(self.m_bin_count.sum().item())
        self.bin_offsets = torch.zeros(self.M, dtype=torch.long, device=self.device)
        if self.M > 1:
            self.bin_offsets[1:] = torch.cumsum(self.m_bin_count[:-1], dim=0)

        self.global_failed_count = torch.zeros(self.total_bins, dtype=torch.float, device=self.device)      # EMA failure intensity.
        self.global_current_failed = torch.zeros_like(self.global_failed_count)                              # Current failure histogram.

        # Convolution kernel: non-causal, right padding, replicated boundary.
        self.kernel = torch.tensor([self.cfg.adaptive_lambda ** i for i in range(self.cfg.adaptive_kernel_size)],
                                   device=self.device)
        self.kernel = self.kernel / self.kernel.sum()

        # Training metrics.
        for k in [
            "error_anchor_pos","error_anchor_rot","error_anchor_lin_vel","error_anchor_ang_vel",
            "error_body_pos","error_body_rot","error_body_lin_vel","error_body_ang_vel",
            "error_joint_pos","error_joint_vel","sampling_entropy","sampling_top1_prob","sampling_top1_bin",
        ]:
            self.metrics[k] = torch.zeros(self.num_envs, device=self.device)


    # ------------- Utility: map (motion_id, time_step) to a global time index -------------
    def _global_time_index(self, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if env_ids is None:
            mids = self.motion_ids
            ts = self.time_steps
        else:
            mids = self.motion_ids.index_select(0, env_ids)
            ts = self.time_steps.index_select(0, env_ids)
        return self.m_time_offsets.gather(0, mids) + ts

    # ------------- Public properties: one index_select and no per-environment loops -------------
    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        idx = self._global_time_index()
        return self.cat_joint_pos.index_select(0, idx)

    @property
    def joint_vel(self) -> torch.Tensor:
        idx = self._global_time_index()
        return self.cat_joint_vel.index_select(0, idx)

    @property
    def body_pos_w(self) -> torch.Tensor:
        idx = self._global_time_index()
        return self.cat_body_pos_w.index_select(0, idx) + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        idx = self._global_time_index()
        return self.cat_body_quat_w.index_select(0, idx)

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        idx = self._global_time_index()
        return self.cat_body_lin_vel_w.index_select(0, idx)

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        idx = self._global_time_index()
        return self.cat_body_ang_vel_w.index_select(0, idx)

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w[:, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w[:, self.motion_anchor_body_index]

    # Robot ground truth.
    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos
    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel
    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indexes]
    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indexes]
    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indexes]
    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indexes]
    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]
    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]
    
    # ------------- Compute error metrics -------------
    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(-1)
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(-1)
        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(-1)
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(-1)

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    # ------------- Vectorized adaptive sampling in global bin space -------------
    def _adaptive_sampling(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # 1) Current failures -> global bin histogram.
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            fail_envs = env_ids[episode_failed]                                     # [K]
            mids = self.motion_ids.index_select(0, fail_envs)                       # [K]
            bc_env = self.m_bin_count.gather(0, mids)                               # [K]
            tt_env = self.m_time_totals.gather(0, mids).clamp_min(1)                # [K]
            x = (self.time_steps.index_select(0, fail_envs) * bc_env) // tt_env
            cur_bins_local = torch.clamp(
                x,
                min=torch.zeros_like(bc_env),   # Tensor lower bound, all zeros.
                max=bc_env - 1                  # Tensor upper bound, different for each env.
            )
            cur_bins_global = self.bin_offsets.gather(0, mids) + cur_bins_local     # [K]
            self.global_current_failed.zero_()
            self.global_current_failed.scatter_add_(
                0, cur_bins_global, torch.ones_like(cur_bins_global, dtype=torch.float)
            )

        # 2) Compute segmented probabilities and segmented convolution smoothing.
        split_sizes = self.m_bin_count.tolist()
        base_failed = self.global_failed_count.split(split_sizes, dim=0)

        probs_pieces = []
        uni_w = self.cfg.adaptive_uniform_ratio / float(self.total_bins)
        for b in base_failed:
            p = b + uni_w
            p = torch.nn.functional.pad(p.unsqueeze(0).unsqueeze(0),
                                        (0, self.cfg.adaptive_kernel_size - 1), mode="replicate")
            p = torch.nn.functional.conv1d(p, self.kernel.view(1, 1, -1)).view(-1)  # (bin_i,)
            probs_pieces.append(p)

        sampling_probabilities = torch.cat(probs_pieces, dim=0)
        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum().clamp_min(1e-12)

        # 3) Sample on global bins -> (motion_id, local_bin).
        sampled_gbins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)          # [E]
        mids = torch.bucketize(sampled_gbins, self.bin_offsets[1:], right=False)                           # [E]
        local_bins = sampled_gbins - self.bin_offsets.gather(0, mids)                                      # [E]

        # 4) Write back (motion_id, time_step), adding fine-grained U[0,1) jitter inside each bin.
        self.motion_ids.index_copy_(0, env_ids, mids)
        bc_sel = self.m_bin_count.gather(0, mids).to(torch.float)
        tt_sel = self.m_time_totals.gather(0, mids).to(torch.float)
        u = torch.rand(len(env_ids), device=self.device)
        ts = ((local_bins.to(torch.float) + u) / bc_sel * (tt_sel - 1)).long()
        self.time_steps.index_copy_(0, env_ids, ts)

        # 5) Sampling metrics.
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(float(self.total_bins))
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.to(torch.float) / float(self.total_bins)

        # 6) Update EMA failure intensity.
        alpha = self.cfg.adaptive_alpha
        self.global_failed_count.mul_(1 - alpha).add_(alpha * self.global_current_failed)
        self.global_current_failed.zero_()

    # ------------- Resampling: batched vectorized writes to sim -------------
    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return

        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._adaptive_sampling(env_ids)

        # Get root state from the target frame.
        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()

        # Pose perturbation.
        pr = torch.tensor([self.cfg.pose_range.get(k, (0.0, 0.0)) for k in ["x","y","z","roll","pitch","yaw"]],
                          device=self.device)
        pose_rand = sample_uniform(pr[:,0], pr[:,1], (len(env_ids), 6), device=self.device)
        root_pos[env_ids] += pose_rand[:, :3]
        ori_delta = quat_from_euler_xyz(pose_rand[:,3], pose_rand[:,4], pose_rand[:,5])
        root_ori[env_ids] = quat_mul(ori_delta, root_ori[env_ids])

        # Velocity perturbation.
        vr = torch.tensor([self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in ["x","y","z","roll","pitch","yaw"]],
                          device=self.device)
        vel_rand = sample_uniform(vr[:,0], vr[:,1], (len(env_ids), 6), device=self.device)
        root_lin_vel[env_ids] += vel_rand[:, :3]
        root_ang_vel[env_ids] += vel_rand[:, 3:]

        # Joint write.
        jpos = self.joint_pos.clone()
        jvel = self.joint_vel.clone()
        jpos += sample_uniform(*self.cfg.joint_position_range, jpos.shape, jpos.device)
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        jpos[env_ids] = torch.clip(jpos[env_ids], limits[:, :, 0], limits[:, :, 1])
        self.robot.write_joint_state_to_sim(jpos[env_ids], jvel[env_ids], env_ids=env_ids)

        # Root write.
        root_state = torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    # ------------- Per-step update: resample when out of bounds -------------
    def _update_command(self):
        self.time_steps += 1
        mids = self.motion_ids
        max_len = self.m_time_totals.gather(0, mids)
        over_mask = self.time_steps >= max_len
        if torch.any(over_mask):
            over_envs = torch.nonzero(over_mask, as_tuple=False).squeeze(-1)
            self._resample_command(over_envs)

        # Compute anchor-aligned relative targets, matching the original behavior.
        B = len(self.cfg.body_names)
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].expand(-1, B, -1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].expand(-1, B, -1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].expand(-1, B, -1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].expand(-1, B, -1)

        delta_pos_w = robot_anchor_pos_w_repeat.clone()
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

    # ------------- Debug visualization, matching the original behavior -------------
    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return

        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.anchor_pos_w, self.anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])


# ============================== #
#        MotionCommandCfg        #
# ============================== #
@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the (multi-)motion command."""
    class_type: type = MotionCommand

    asset_name: str = MISSING

    # Backward compatibility plus multi-file support.
    motion_file: Optional[str] = None
    motion_files: Optional[list[str]] = None

    anchor_body_name: str = MISSING
    body_names: list[str] = MISSING

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)

    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1) 
