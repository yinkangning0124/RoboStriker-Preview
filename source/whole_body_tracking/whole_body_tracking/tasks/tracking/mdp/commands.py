from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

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

from typing import Sequence, List, Dict, Tuple, Optional
import glob,os
import scipy.ndimage

class OnnxMotionExporter:
    joint_pos: Optional[torch.Tensor] = None
    joint_vel: Optional[torch.Tensor] = None 
    body_pos_w: Optional[torch.Tensor] = None 
    body_quat_w: Optional[torch.Tensor] = None
    body_lin_vel_w: Optional[torch.Tensor] = None
    body_ang_vel_w: Optional[torch.Tensor] = None

class SingleMotion:
    def __init__(self, npz_path: str, body_indexes: torch.Tensor, anchor_index:torch.Tensor, device: str = "cpu"):
        assert os.path.isfile(npz_path), f"Invalid file path: {npz_path}"
        self.traj_name = npz_path
        body_indexes = body_indexes.to(device)
        anchor_index = anchor_index.to(device)
        data = np.load(npz_path)
        self.path = npz_path
        self.fps = float(data["fps"])
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
        _body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
        _body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
        _body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
        _body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)
        self.body_pos_w = _body_pos_w[:, body_indexes]
        self.body_quat_w = _body_quat_w[:, body_indexes]
        self.body_lin_vel_w = _body_lin_vel_w[:, body_indexes]
        self.body_ang_vel_w = _body_ang_vel_w[:, body_indexes]
        self.time_step_total = self.joint_pos.shape[0]

class MotionSetLoader:
    """
    - If `motion_path` is a file, it is treated as a single trajectory.
    - If `motion_path` is a directory, all *.npz files in it are loaded.
    - All trajectories must align on body_names; the caller guarantees matching body indices.
    """
    def __init__(self, motion_path: str, body_indexes: torch.Tensor,anchor_index:torch.Tensor, sim_dt: float, decimation: int, 
                 adaptive_kernel_size: int, adaptive_lambda: float, device: str = "cpu"):
        self.device = device
        self.body_indexes = body_indexes
        self.motions: List[SingleMotion] = []

        if os.path.isdir(motion_path):
            files = sorted(glob.glob(os.path.join(motion_path, "*.npz")))
            assert len(files) > 0, f"No .npz found in dir: {motion_path}"
        else:
            assert os.path.isfile(motion_path), f"Invalid path: {motion_path}"
            files = [motion_path]

        for f in files:
            self.motions.append(SingleMotion(f, body_indexes,anchor_index, device=device))

        # Simple consistency check: FPS should match.
        base_fps = self.motions[0].fps
        for m in self.motions[1:]:
            assert abs(m.fps - base_fps) < 1e-6, f"FPS mismatch: {m.path} ({m.fps}) vs {self.motions[0].path} ({base_fps})"
        self.fps = base_fps
        self.traj_count = len(self.motions)

        # Prepare bins and adaptive smoothing buffers for each trajectory.
        self.bin_counts: List[int] = []
        self.bin_failed_count: List[torch.Tensor] = []      # EMA failure count.
        self._current_bin_failed: List[torch.Tensor] = []   # Failure histogram for the current step.
        step_to_bin = lambda T: int(T // (1.0 / (decimation * sim_dt))) + 1
        for m in self.motions:
            bc = step_to_bin(m.time_step_total)
            self.bin_counts.append(bc)
            self.bin_failed_count.append(torch.zeros(bc, dtype=torch.float, device=device))
            self._current_bin_failed.append(torch.zeros(bc, dtype=torch.float, device=device))

        # Share the same kernel parameters.
        kernel = torch.tensor([adaptive_lambda ** i for i in range(adaptive_kernel_size)], device=device)
        self.kernel = kernel / kernel.sum()
        print(f"row: 60 - col: 9 self.motions_numbers -> {len(self.motions)}")
        for i,m in enumerate(self.motions):
            print(f"traj[{i}] is name=={m.traj_name}")
        self._prestack_all()

    def _prestack_all(self):
        """Stack all motion fields into large tensors for efficient gather operations."""
        fields = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                  "body_lin_vel_w", "body_ang_vel_w"]

        max_T = max(m.time_step_total for m in self.motions)
        for field in fields:
            tensors = []
            for m in self.motions:
                t = getattr(m, field)
                pad_len = max_T - t.shape[0]
                if pad_len > 0:
                    t = torch.cat([t, t[-1:].expand(pad_len, *t.shape[1:])], dim=0)
                tensors.append(t.unsqueeze(0))
            stacked = torch.cat(tensors, dim=0)  # [traj_count, max_T, ...]
            setattr(self, f"_{field}_stacked", stacked)

        self.max_T = max_T

    def sample_time_steps_for_envs(self, env_ids: torch.Tensor, traj_ids: torch.Tensor,
                                   adaptive_uniform_ratio: float, adaptive_kernel_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform per-trajectory adaptive bin sampling for these environments under the given traj_ids.
        Returns the new (time_steps, sampled_bins).
        """
        device = self.device
        out_time_steps = torch.zeros(len(env_ids), dtype=torch.long, device=device)
        out_bins = torch.zeros(len(env_ids), dtype=torch.long, device=device)

        # Group by trajectory to avoid a Python loop over environments.
        if len(env_ids) == 0:
            return out_time_steps, out_bins

        for traj in torch.unique(traj_ids):
            mask = (traj_ids == traj)
            idxs = env_ids[mask]
            if idxs.numel() == 0:
                continue
            t = int(traj.item())
            bc = self.bin_counts[t]
            probs = self.bin_failed_count[t] + adaptive_uniform_ratio / float(bc)
            probs = torch.nn.functional.pad(
                probs.unsqueeze(0).unsqueeze(0),
                (0, adaptive_kernel_size - 1),  # Non-causal kernel.
                mode="replicate",
            )
            probs = torch.nn.functional.conv1d(probs, self.kernel.view(1, 1, -1)).view(-1)
            probs = probs / probs.sum()

            sampled_bins = torch.multinomial(probs, idxs.numel(), replacement=True)
            # Uniformly jitter to frame indices, matching the original logic.
            T = self.motions[t].time_step_total
            time_steps = (sampled_bins / bc * (T - 1)).long()

            out_time_steps[mask] = time_steps
            out_bins[mask] = sampled_bins
        return out_time_steps, out_bins

    # The following getters batch values by each environment's (traj_id, time_step).
    def gather(self, traj_ids: torch.Tensor, time_steps: torch.Tensor, field: str) -> torch.Tensor:
        """
        Efficient version: index directly into pre-stacked tensors.
        """
        stacked = getattr(self, f"_{field}_stacked")  # [traj_count, max_T, ...]
        return stacked[traj_ids, time_steps]
    
    def gather_multi_frames(self, traj_ids: torch.Tensor, time_steps: torch.Tensor, 
                           field: str, num_future_frames: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Get multi-frame data: current frame plus num_future_frames future frames.
        
        Args:
            traj_ids: [num_envs] Trajectory ID for each environment.
            time_steps: [num_envs] Current timestep for each environment.
            field: Field name.
            num_future_frames: Number of future frames.
            
        Returns:
            [num_envs, num_frames, ...], where num_frames = 1 + num_future_frames.
            If some environments do not have enough remaining frames, return None and filter them out.
        """
        if num_future_frames == 0:
            # Backward compatibility: if no future frames are needed, call the original method and add a dimension.
            result = self.gather(traj_ids, time_steps, field).unsqueeze(1)
            all_env_ids = torch.arange(traj_ids.shape[0], device=self.device)
            return result, all_env_ids
        
        stacked = getattr(self, f"_{field}_stacked")  # [traj_count, max_T, ...]
        num_envs = traj_ids.shape[0]
        total_frames = 1 + num_future_frames  # Current frame plus future frames.
        
        # Check whether each environment's trajectory has enough remaining frames.
        # Get the actual length of each trajectory.
        traj_lengths = torch.tensor([m.time_step_total for m in self.motions], 
                                    dtype=torch.long, device=self.device)
        
        # Trajectory length for each environment.
        env_traj_lengths = traj_lengths[traj_ids]  # [num_envs]
        
        # Check remaining frames: need time_steps + num_future_frames < traj_length.
        sufficient_frames = (time_steps + num_future_frames) < env_traj_lengths  # [num_envs]
        
        # Return None if no environment has enough frames.
        if not sufficient_frames.any():
            return None, None
        
        # Only process environments with enough frames.
        valid_env_ids = torch.where(sufficient_frames)[0]
        valid_traj_ids = traj_ids[valid_env_ids]
        valid_time_steps = time_steps[valid_env_ids]
        
        # Create time indices: [valid_envs, total_frames].
        frame_offsets = torch.arange(total_frames, device=self.device).unsqueeze(0)  # [1, total_frames]
        time_indices = valid_time_steps.unsqueeze(1) + frame_offsets  # [valid_envs, total_frames]
        
        # Use advanced indexing to get data.
        # stacked: [traj_count, max_T, ...]
        # Required output: [valid_envs, total_frames, ...]
        
        result_shape = list(stacked.shape)
        result_shape[0] = len(valid_env_ids)
        result_shape[1] = total_frames
        
        # Expand indices for batched fetching.
        traj_ids_expanded = valid_traj_ids.unsqueeze(1).expand(-1, total_frames)  # [valid_envs, total_frames]
        
        # Get data.
        result = stacked[traj_ids_expanded, time_indices]  # [valid_envs, total_frames, ...]
        
        return result, valid_env_ids

    def gather_all(self) -> OnnxMotionExporter:
        """
        Return tensors for the requested fields stacked across all trajectories.
        """
        ret  = OnnxMotionExporter()
        fields = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                  "body_lin_vel_w", "body_ang_vel_w"]
        for field in fields:
            tensors = []
            for m in self.motions:
                t = getattr(m, field)
                tensors.append(t)
            setattr(ret, field, torch.cat(tensors, dim=0))
        return ret
    
    def get_motion_lengths(self) -> List[int]:
        motion_lengths = [m.time_step_total for m in self.motions]
        return motion_lengths
    
    def get_motion_ends(self) -> List[int]:
        motion_lengths = [m.time_step_total for m in self.motions]
        motion_ends = np.cumsum(motion_lengths).tolist()
        return motion_ends

class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.fixed_first_step = False
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)

        self.body_indexes, body_names_debug = self.robot.find_bodies(self.cfg.body_names, preserve_order=True)
        self.body_indexes = torch.tensor(self.body_indexes, dtype=torch.long, device=self.device)
        self.motion_anchor_body_index_ts = torch.tensor(self.motion_anchor_body_index, dtype=torch.long, device=self.device)
        # === (A) Multi-trajectory loader ===
        self.motion_set = MotionSetLoader(
            self.cfg.motion_file,               # File or directory.
            self.body_indexes,
            self.motion_anchor_body_index_ts,
            sim_dt=env.cfg.sim.dt,
            decimation=env.cfg.decimation,
            adaptive_kernel_size=self.cfg.adaptive_kernel_size,
            adaptive_lambda=self.cfg.adaptive_lambda,
            device=self.device,
        )
        # Current trajectory and timestep for each environment.
        self.traj_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # Initialize all trajectories to 0.
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.clocker = torch.zeros(self.num_envs,1, dtype=torch.float, device=self.device)

        # Trajectory-level adaptation: keep one failure intensity per trajectory.
        self.traj_failed_ema = torch.zeros(self.motion_set.traj_count, dtype=torch.float, device=self.device)
        self._traj_current_failed = torch.zeros(self.motion_set.traj_count, dtype=torch.float, device=self.device)

        # Fixed initialization mode (can be set externally for visualization/testing)
        self.use_fixed_init = False
        self.fixed_init_timestep = 0
        self.fixed_init_traj_id = 0  # Use first trajectory by default

        # Other caches.
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        # Metrics.
        self.kernel = self.motion_set.kernel  # Reuse the kernel.
        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_traj_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_traj_top1_id"] = torch.zeros(self.num_envs, device=self.device)
        for k in range(2, 6):  # 2..5
            self.metrics[f"sampling_traj_top{k}_id"] = torch.zeros(self.num_envs, device=self.device,)


    @property
    def command(self) -> torch.Tensor:
        # return torch.cat([self.joint_pos, self.joint_vel], dim=1)
        total_frames = 1 + self.cfg.num_future_frames
        
        # Handle multi-frame joint_pos.
        jp_multi, valid_ids_jp = self.motion_set.gather_multi_frames(self.traj_ids, self.time_steps, "joint_pos", self.cfg.num_future_frames)
        if jp_multi is None or valid_ids_jp is None:
            # If no environment has enough future frames, repeat the current frame.
            num_joints = self.joint_pos.shape[1] if self.num_envs > 0 else 0
            jp_current = self.joint_pos  # [num_envs, num_joints]
            # Repeat the current frame to fill all future frames.
            jp = jp_current.unsqueeze(1).repeat(1, total_frames, 1).reshape(self.num_envs, -1)  # [num_envs, total_frames * num_joints]
        else:
            # jp_multi: [num_valid_envs, total_frames, num_joints]
            num_valid = jp_multi.shape[0]
            num_joints = jp_multi.shape[2]
            jp_flat = jp_multi.reshape(num_valid, -1)  # [num_valid_envs, total_frames * num_joints]
            # Create the full output tensor.
            jp = torch.zeros(self.num_envs, total_frames * num_joints, device=self.device)
            jp[valid_ids_jp] = jp_flat
            
            # For environments without enough future frames, repeat the current frame.
            invalid_ids_jp = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            invalid_ids_jp[valid_ids_jp] = False
            if invalid_ids_jp.any():
                jp_current_invalid = self.joint_pos[invalid_ids_jp]  # [num_invalid, num_joints]
                jp_invalid = jp_current_invalid.unsqueeze(1).repeat(1, total_frames, 1).reshape(-1, total_frames * num_joints)
                jp[invalid_ids_jp] = jp_invalid
        
        # Handle multi-frame joint_vel.
        jv_multi, valid_ids_jv = self.motion_set.gather_multi_frames(self.traj_ids, self.time_steps, "joint_vel", self.cfg.num_future_frames)
        if jv_multi is None or valid_ids_jv is None:
            # If no environment has enough future frames, fill with zeros for velocity.
            num_joints = self.joint_vel.shape[1] if self.num_envs > 0 else 0
            # For velocity, zeros are more reasonable at the end, representing a stop.
            jv = torch.zeros(self.num_envs, total_frames * num_joints, device=self.device)
        else:
            # jv_multi: [num_valid_envs, total_frames, num_joints]
            num_valid = jv_multi.shape[0]
            num_joints = jv_multi.shape[2]
            jv_flat = jv_multi.reshape(num_valid, -1)  # [num_valid_envs, total_frames * num_joints]
            # Create the full output tensor.
            jv = torch.zeros(self.num_envs, total_frames * num_joints, device=self.device)
            jv[valid_ids_jv] = jv_flat
            
            # For environments without enough future frames, leave velocity as zeros.
            invalid_ids_jv = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            invalid_ids_jv[valid_ids_jv] = False
            # These environments already have zero velocity, so no extra handling is needed.
        
        return torch.cat([jp, jv], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion_set.gather(self.traj_ids, self.time_steps, "joint_pos")

    @property
    def joint_pos_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame joint_pos: ([num_valid_envs, num_frames, num_joints], [valid_env_ids])."""
        return self.motion_set.gather_multi_frames(self.traj_ids, self.time_steps, "joint_pos", self.cfg.num_future_frames)
    
    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion_set.gather(self.traj_ids, self.time_steps, "joint_vel")

    @property
    def joint_vel_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame joint_vel: ([num_valid_envs, num_frames, num_joints], [valid_env_ids])."""
        return self.motion_set.gather_multi_frames(self.traj_ids, self.time_steps, "joint_vel", self.cfg.num_future_frames)
    
    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion_set.gather(self.traj_ids, self.time_steps, "body_pos_w") + self._env.scene.env_origins[:, None, :]

    @property
    def body_pos_w_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame body_pos_w: ([num_valid_envs, num_frames, num_bodies, 3], [valid_env_ids])."""
        result, valid_ids = self.motion_set.gather_multi_frames(self.traj_ids, self.time_steps, "body_pos_w", self.cfg.num_future_frames)
        if result is not None:
            # Add env_origins to every frame.
            result = result + self._env.scene.env_origins[valid_ids, None, None, :]
        return result, valid_ids
    
    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion_set.gather(self.traj_ids, self.time_steps, "body_quat_w")

    @property
    def body_quat_w_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame body_quat_w: ([num_valid_envs, num_frames, num_bodies, 4], [valid_env_ids])."""
        return self.motion_set.gather_multi_frames(self.traj_ids, self.time_steps, "body_quat_w", self.cfg.num_future_frames)
    
    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion_set.gather(self.traj_ids, self.time_steps, "body_lin_vel_w")

    @property
    def body_lin_vel_w_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame body_lin_vel_w: ([num_valid_envs, num_frames, num_bodies, 3], [valid_env_ids])."""
        return self.motion_set.gather_multi_frames(self.traj_ids, self.time_steps, "body_lin_vel_w", self.cfg.num_future_frames)
    
    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion_set.gather(self.traj_ids, self.time_steps, "body_ang_vel_w")

    @property
    def body_ang_vel_w_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame body_ang_vel_w: ([num_valid_envs, num_frames, num_bodies, 3], [valid_env_ids])."""
        return self.motion_set.gather_multi_frames(self.traj_ids, self.time_steps, "body_ang_vel_w", self.cfg.num_future_frames)
    
    @property
    def anchor_pos_w(self) -> torch.Tensor:
        # Use anchor_body_index inside body_indexes; 0 is usually root, preserving the original logic.
        return self.body_pos_w[:, self.motion_anchor_body_index]

    @property
    def anchor_pos_w_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame anchor_pos_w: ([num_valid_envs, num_frames, 3], [valid_env_ids])."""
        body_pos_multi, valid_ids = self.body_pos_w_multi
        if body_pos_multi is not None:
            return body_pos_multi[:, :, self.motion_anchor_body_index], valid_ids
        return None, None
    
    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame anchor_quat_w: ([num_valid_envs, num_frames, 4], [valid_env_ids])."""
        body_quat_multi, valid_ids = self.body_quat_w_multi
        if body_quat_multi is not None:
            return body_quat_multi[:, :, self.motion_anchor_body_index], valid_ids
        return None, None
    
    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w[:, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame anchor_lin_vel_w: ([num_valid_envs, num_frames, 3], [valid_env_ids])."""
        body_lin_vel_multi, valid_ids = self.body_lin_vel_w_multi
        if body_lin_vel_multi is not None:
            return body_lin_vel_multi[:, :, self.motion_anchor_body_index], valid_ids
        return None, None
    
    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w[:, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w_multi(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return multi-frame anchor_ang_vel_w: ([num_valid_envs, num_frames, 3], [valid_env_ids])."""
        body_ang_vel_multi, valid_ids = self.body_ang_vel_w_multi
        if body_ang_vel_multi is not None:
            return body_ang_vel_multi[:, :, self.motion_anchor_body_index], valid_ids
        return None, None
    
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

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    # === Trajectory-level and bin-level adaptive sampling ===
    def _adaptive_sampling(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return

        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # if self._fixed_first_step:
        #     ts = torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
        #     self.time_steps.index_copy_(0, env_ids, ts)
        #     self.traj_ids[env_ids] += 1
        #     self.traj_ids = self.traj_ids % self.motion_set.traj_count
        #     return

        # 1) Count recently failed environments in their corresponding trajectory and bin.
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            failed_envs = env_ids[episode_failed]
            # Accumulate failure-bin histograms separately for each trajectory.
            for t in torch.unique(self.traj_ids[failed_envs]):
                mask = (self.traj_ids[failed_envs] == t)
                envs_t = failed_envs[mask]
                if envs_t.numel() == 0:
                    continue
                bc = self.motion_set.bin_counts[int(t.item())]
                # Current bin index.
                current_bin_index = torch.clamp(
                    (self.time_steps * bc) // torch.clamp(  # Each trajectory uses its own bc and T here.
                        (self._get_T_for_envs(self.traj_ids).clamp_min(1)), min=1
                    ),
                    0, bc - 1
                )
                fail_bins = current_bin_index[envs_t]
                self.motion_set._current_bin_failed[int(t.item())][:] = torch.bincount(
                    fail_bins, minlength=bc
                )
                # Trajectory-level failure count.
                self._traj_current_failed[int(t.item())] = float(envs_t.numel())

        # 2) Trajectory-level probability.
        # More failures increase sampling probability; add a small amount of uniform exploration.
        traj_probs = self.traj_failed_ema + self.cfg.adaptive_traj_uniform_ratio / float(self.motion_set.traj_count)
        s = traj_probs.sum()
        if s.item() <= 0:
            traj_probs = torch.ones_like(traj_probs) / traj_probs.numel()
        else:
            traj_probs = traj_probs / s

        # Sample a new trajectory for each environment.
        # --------- Cap the maximum per-trajectory sampling probability, then renormalize ----------
        cap = float(getattr(self.cfg, "adaptive_traj_prob_cap", 0.25))
        if cap <= 0.0 or cap >= 1.0:
            cap = 0.25
        traj_probs = torch.clamp(traj_probs, max=cap)
        s2 = traj_probs.sum()
        if s2.item() <= 0:
            traj_probs = torch.ones_like(traj_probs) / traj_probs.numel()
        else:
            traj_probs = traj_probs / s2

        # Record top-k (k=1..5); broadcast each value to num_envs to keep metric dimensions consistent.
        k = min(5, traj_probs.numel())
        topk_p, topk_idx = torch.topk(traj_probs, k=k, largest=True, sorted=True)

        # top1, preserving the original metric style.
        pmax, imax = traj_probs.max(dim=0)
        self.metrics["sampling_traj_top1_prob"][:] = pmax
        self.metrics["sampling_traj_top1_id"][:] = float(imax)

        # top2..top5: if fewer than k trajectories exist, fill extra positions with 0.
        for i in range(2, 6):
            metric_prob = f"sampling_traj_top{i}_prob"
            metric_id = f"sampling_traj_top{i}_id"
            if i <= k:
                # self.metrics[metric_prob][:] = topk_p[i - 1]        # topk_p index starts at 0.
                self.metrics[metric_id][:] = int(topk_idx[i - 1])
            else:
                # Fill with 0 for consistency when missing; -1 could also mark invalid values.
                # self.metrics[metric_prob][:] = 0.0
                self.metrics[metric_id][:] = 0.0

        new_traj_ids = torch.multinomial(traj_probs, len(env_ids), replacement=True)
        self.traj_ids[env_ids] = new_traj_ids

        # 3) Perform bin-level adaptive sampling on the selected trajectories to get time_steps and bins.
        new_time_steps, sampled_bins = self.motion_set.sample_time_steps_for_envs(
            env_ids,
            self.traj_ids[env_ids],
            adaptive_uniform_ratio=self.cfg.adaptive_uniform_ratio,
            adaptive_kernel_size=self.cfg.adaptive_kernel_size,
        )
        self.time_steps[env_ids] = new_time_steps

        # 4) Statistics: compute entropy and top1 once at the trajectory level.
        # pmax, imax = traj_probs.max(dim=0)
        # self.metrics["sampling_traj_top1_prob"][:] = pmax
        # self.metrics["sampling_traj_top1_id"][:] = float(imax)

        # Entropy of the bin distribution. This approximates with the current first trajectory that has environments.
        # It can be extended to per-trajectory and per-environment computation; kept lightweight here.
        t0 = int(self.traj_ids[env_ids[0]].item())
        probs0 = self.motion_set.bin_failed_count[t0] + self.cfg.adaptive_uniform_ratio / float(self.motion_set.bin_counts[t0])
        probs0 = torch.nn.functional.pad(probs0.unsqueeze(0).unsqueeze(0),
                                         (0, self.cfg.adaptive_kernel_size - 1), mode="replicate")
        probs0 = torch.nn.functional.conv1d(probs0, self.kernel.view(1, 1, -1)).view(-1)
        probs0 = probs0 / probs0.sum()
        H = -(probs0 * (probs0 + 1e-12).log()).sum()
        H_norm = H / math.log(float(probs0.numel()))
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = probs0.max()
        self.metrics["sampling_top1_bin"][:] = probs0.argmax().float() / float(probs0.numel())

        # 5) Exponential moving average update.
        alpha = self.cfg.adaptive_alpha
        for t in range(self.motion_set.traj_count):
            self.motion_set.bin_failed_count[t] = alpha * self.motion_set._current_bin_failed[t] + (1 - alpha) * self.motion_set.bin_failed_count[t]
            self.motion_set._current_bin_failed[t].zero_()

            self.traj_failed_ema[t] = alpha * self._traj_current_failed[t] + (1 - alpha) * self.traj_failed_ema[t]
            self._traj_current_failed[t] = 0.0



    def _get_T_for_envs(self, traj_ids: torch.Tensor) -> torch.Tensor:
        """Return the total length (T) of each environment's trajectory."""
        Ts = torch.zeros_like(traj_ids, dtype=torch.long, device=self.device)
        for t in torch.unique(traj_ids):
            mask = (traj_ids == t)
            Ts[mask] = self.motion_set.motions[int(t.item())].time_step_total
        return Ts


    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return

        # Check if using fixed initialization mode
        if self.use_fixed_init:
            print(f"[MotionCommand] Using fixed init: traj_id={self.fixed_init_traj_id}, timestep={self.fixed_init_timestep}")
            # Set all envs to use the same fixed trajectory and timestep
            self.traj_ids[env_ids] = self.fixed_init_traj_id
            self.time_steps[env_ids] = self.fixed_init_timestep
            
            # No random perturbations in fixed mode
            root_pos = self.body_pos_w[:, 0].clone()
            root_ori = self.body_quat_w[:, 0].clone()
            root_lin_vel = self.body_lin_vel_w[:, 0].clone()
            root_ang_vel = self.body_ang_vel_w[:, 0].clone()
            joint_pos = self.joint_pos.clone()
            joint_vel = self.joint_vel.clone()
            
            # Apply soft joint limits
            soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
            joint_pos[env_ids] = torch.clip(joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1])
            
            self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
            self.robot.write_root_state_to_sim(
                torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
                env_ids=env_ids,
            )
            return
        
        # Two-level adaptive sampling: trajectory level plus bin level.
        self._adaptive_sampling(env_ids)

        # The following matches the single-trajectory logic: randomly perturb root and joints.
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

        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()
        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1])

        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )


    def _update_command(self):
        # Increment and wrap around according to each trajectory's length; valid only for the current traj.
        self.time_steps += 1
        self.clocker  = (self.time_steps % 50) /50
        T_env = self._get_T_for_envs(self.traj_ids)
        env_ids = torch.where(self.time_steps >= T_env)[0]
        self._resample_command(env_ids)

        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)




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
                    print('name',name)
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

            # self.current_anchor_visualizer.set_visibility(True)
            # self.current_anchor_visualizer.set_visibility(False)
            self.goal_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(False)

            for i in range(len(self.cfg.body_names)):
                # self.current_body_visualizers[i].set_visibility(True)
                self.current_body_visualizers[i].set_visibility(False)
                self.goal_body_visualizers[i].set_visibility(False)
                # self.goal_body_visualizers[i].set_visibility(False)

            # print('self.cfg.body_names:',self.cfg.body_names)
            # exit(-1)
            # self.current_body_visualizers[3].set_visibility(True)
            # self.current_body_visualizers[6].set_visibility(True)

            # self.current_body_visualizers[10].set_visibility(True)
            # self.current_body_visualizers[13].set_visibility(True)


            self.goal_body_visualizers[3].set_visibility(True)
            self.goal_body_visualizers[6].set_visibility(True)
            self.goal_body_visualizers[10].set_visibility(True)
            self.goal_body_visualizers[13].set_visibility(True)




            # exit(-1)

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


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING

    motion_file: str = MISSING
    anchor_body_name: str = MISSING
    body_names: list[str] = MISSING

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)

    adaptive_kernel_size: int = 3
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_traj_uniform_ratio : float = 0.1
    adaptive_alpha: float = 0.001
    adaptive_traj_prob_cap: float = 0.25  # Maximum sampling probability cap for a single trajectory (0..1).

    num_future_frames: int = 0  # Default 0 returns only the current frame for backward compatibility.
    _fixed_first_step: bool = False
    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
