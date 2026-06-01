from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """
    Return the motion reference anchor position in the robot anchor frame.
    If num_future_frames > 0 is configured, return flattened multi-frame data.
    
    Returns:
        If num_future_frames=0: [num_envs, 3].
        If num_future_frames=N: [num_valid_envs, (N+1)*3], flattened current frame plus N future frames.
    """
    command: MotionCommand = env.command_manager.get_term(command_name)

    if command.cfg.num_future_frames == 0:
        # Single-frame mode for backward compatibility.
        pos, _ = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.anchor_pos_w,
            command.anchor_quat_w,
        )
        return pos.view(env.num_envs, -1)
    else:
        # Multi-frame mode.
        anchor_pos_multi, valid_ids = command.anchor_pos_w_multi
        num_frames = command.cfg.num_future_frames + 1
        
        if anchor_pos_multi is None or valid_ids is None:
            # If no environment has enough future frames, repeat the current frame.
            pos_current, _ = subtract_frame_transforms(
                command.robot_anchor_pos_w,
                command.robot_anchor_quat_w,
                command.anchor_pos_w,
                command.anchor_quat_w,
            )
            # Repeat the current frame to fill all future frames.
            return pos_current.unsqueeze(1).repeat(1, num_frames, 1).reshape(env.num_envs, -1)
        
        # anchor_pos_multi: [num_valid_envs, num_frames, 3]
        num_valid = anchor_pos_multi.shape[0]
        
        # Get the corresponding robot anchor state.
        robot_anchor_pos = command.robot_anchor_pos_w[valid_ids]  # [num_valid_envs, 3]
        robot_anchor_quat = command.robot_anchor_quat_w[valid_ids]  # [num_valid_envs, 4]
        
        # Get the corresponding anchor_quat_multi.
        anchor_quat_multi_data, _ = command.anchor_quat_w_multi
        
        # Compute relative position for each frame.
        pos_relative_list = []
        for frame_idx in range(num_frames):
            anchor_quat_frame = anchor_quat_multi_data[:, frame_idx] if anchor_quat_multi_data is not None else command.anchor_quat_w[valid_ids]
            pos, _ = subtract_frame_transforms(
                robot_anchor_pos,
                robot_anchor_quat,
                anchor_pos_multi[:, frame_idx],  # [num_valid_envs, 3]
                anchor_quat_frame,
            )
            pos_relative_list.append(pos)
        
        # Stack and flatten: [num_valid_envs, num_frames, 3] -> [num_valid_envs, num_frames*3].
        pos_relative = torch.stack(pos_relative_list, dim=1)  # [num_valid_envs, num_frames, 3]
        pos_flat = pos_relative.reshape(num_valid, -1)  # [num_valid_envs, num_frames*3]
        
        # Create the full output tensor.
        result = torch.zeros(env.num_envs, num_frames * 3, device=env.device)
        result[valid_ids] = pos_flat
        
        # For environments without enough future frames, repeat the current frame.
        invalid_ids = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        invalid_ids[valid_ids] = False
        if invalid_ids.any():
            pos_current_invalid, _ = subtract_frame_transforms(
                command.robot_anchor_pos_w[invalid_ids],
                command.robot_anchor_quat_w[invalid_ids],
                command.anchor_pos_w[invalid_ids],
                command.anchor_quat_w[invalid_ids],
            )
            # Repeat the current frame to fill all future frames.
            pos_invalid = pos_current_invalid.unsqueeze(1).repeat(1, num_frames, 1).reshape(-1, num_frames * 3)
            result[invalid_ids] = pos_invalid
        
        return result


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """
    Return the motion reference anchor orientation in the robot anchor frame.
    If num_future_frames > 0 is configured, return flattened multi-frame data.
    
    Returns:
        If num_future_frames=0: [num_envs, 6], the flattened first two rotation matrix columns.
        If num_future_frames=N: [num_valid_envs, (N+1)*6], flattened current frame plus N future frames.
    """
    command: MotionCommand = env.command_manager.get_term(command_name)

    if command.cfg.num_future_frames == 0:
        # Single-frame mode for backward compatibility.
        _, ori = subtract_frame_transforms(
            command.robot_anchor_pos_w,
            command.robot_anchor_quat_w,
            command.anchor_pos_w,
            command.anchor_quat_w,
        )
        mat = matrix_from_quat(ori)
        return mat[..., :2].reshape(mat.shape[0], -1)
    else:
        # Multi-frame mode.
        anchor_quat_multi, valid_ids = command.anchor_quat_w_multi
        num_frames = command.cfg.num_future_frames + 1
        
        if anchor_quat_multi is None or valid_ids is None:
            # If no environment has enough future frames, repeat the current frame.
            _, ori_current = subtract_frame_transforms(
                command.robot_anchor_pos_w,
                command.robot_anchor_quat_w,
                command.anchor_pos_w,
                command.anchor_quat_w,
            )
            mat_current = matrix_from_quat(ori_current)
            ori_flat_current = mat_current[..., :2].reshape(env.num_envs, -1)  # [num_envs, 6]
            # Repeat the current frame to fill all future frames.
            return ori_flat_current.unsqueeze(1).repeat(1, num_frames, 1).reshape(env.num_envs, -1)
        
        # anchor_quat_multi: [num_valid_envs, num_frames, 4]
        num_valid = anchor_quat_multi.shape[0]
        
        # Get the corresponding robot anchor state.
        robot_anchor_pos = command.robot_anchor_pos_w[valid_ids]  # [num_valid_envs, 3]
        robot_anchor_quat = command.robot_anchor_quat_w[valid_ids]  # [num_valid_envs, 4]
        
        # Get the corresponding anchor_pos_multi.
        anchor_pos_multi_data, _ = command.anchor_pos_w_multi
        
        # Compute relative orientation for each frame.
        ori_relative_list = []
        for frame_idx in range(num_frames):
            anchor_pos_frame = anchor_pos_multi_data[:, frame_idx] if anchor_pos_multi_data is not None else command.anchor_pos_w[valid_ids]
            _, ori = subtract_frame_transforms(
                robot_anchor_pos,
                robot_anchor_quat,
                anchor_pos_frame,
                anchor_quat_multi[:, frame_idx],  # [num_valid_envs, 4]
            )
            mat = matrix_from_quat(ori)
            ori_flat = mat[..., :2].reshape(num_valid, -1)  # [num_valid_envs, 6]
            ori_relative_list.append(ori_flat)
        
        # Stack and flatten: [num_valid_envs, num_frames, 6] -> [num_valid_envs, num_frames*6].
        ori_relative = torch.stack(ori_relative_list, dim=1)  # [num_valid_envs, num_frames, 6]
        ori_flat = ori_relative.reshape(num_valid, -1)  # [num_valid_envs, num_frames*6]
        
        # Create the full output tensor.
        result = torch.zeros(env.num_envs, num_frames * 6, device=env.device)
        result[valid_ids] = ori_flat
        
        # For environments without enough future frames, repeat the current frame.
        invalid_ids = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        invalid_ids[valid_ids] = False
        if invalid_ids.any():
            _, ori_current_invalid = subtract_frame_transforms(
                command.robot_anchor_pos_w[invalid_ids],
                command.robot_anchor_quat_w[invalid_ids],
                command.anchor_pos_w[invalid_ids],
                command.anchor_quat_w[invalid_ids],
            )
            mat_current_invalid = matrix_from_quat(ori_current_invalid)
            ori_flat_current_invalid = mat_current_invalid[..., :2].reshape(-1, 6)  # [num_invalid, 6]
            # Repeat the current frame to fill all future frames.
            ori_invalid = ori_flat_current_invalid.unsqueeze(1).repeat(1, num_frames, 1).reshape(-1, num_frames * 6)
            result[invalid_ids] = ori_invalid
        
        return result

def latent_z(env: ManagerBasedEnv, latent_dim: int) -> torch.Tensor:
    """Return a zero tensor as a placeholder for latent variable."""
    return torch.zeros((env.num_envs, latent_dim), device=env.device)
