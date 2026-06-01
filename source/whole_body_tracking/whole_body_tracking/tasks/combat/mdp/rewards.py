from __future__ import annotations

import torch
from typing import TYPE_CHECKING, List

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude, quat_apply, quat_apply_inverse
from isaaclab.assets import Articulation
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from whole_body_tracking.tasks.combat.combat_env import HumanoidCombatEnv


def _get_body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_relative_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt, env.physics_dt)[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward

def custom_action_rate_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    action_manager = env.action_managers[asset_cfg.name] if hasattr(env, "action_managers") else env.action_manager
    return torch.sum(torch.square(action_manager.action - action_manager.prev_action), dim=1)


def stand_still_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalty on XY-plane motion of the torso link (stand still)."""
    ego_agent: Articulation = env.scene[asset_cfg.name]
    torso_idx = ego_agent.body_names.index("torso_link")
    lin_vel = ego_agent.data.body_vel_w[:, torso_idx][..., :3]
    vel_xy = lin_vel[..., :2]
    speed_sq = torch.sum(torch.square(vel_xy), dim=-1)
    # Negative reward proportional to squared speed in XY plane
    return -speed_sq

def offensive_hit_reward_punch_2d(env, sensor_cfg1: SceneEntityCfg, sensor_cfg2: SceneEntityCfg, 
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), 
               threshold: float = 1.0, 
               vel_threshold: float = 1.0,
               relative_by_ego: bool = True) -> torch.Tensor: # The relative-velocity threshold can be lower because base velocity is subtracted.
    '''
    relative_by_ego: True use self torso velocity to compute relative velocity; False use opponent torso velocity to compute relative velocity.
    '''
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    contact_sensor_ego: ContactSensor = env.scene.sensors[sensor_cfg1.name]
    contact_sensor_opponent: ContactSensor = env.scene.sensors[sensor_cfg2.name]
    net_contact_forces_ego = contact_sensor_ego.data.net_forces_w_history
    net_contact_forces_opponent = contact_sensor_opponent.data.net_forces_w_history

    # --- 1. Get key link indices. ---
    # Confirm the names against your URDF; this assumes standard G1 naming.
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")

    # --- 2. Get positions and velocities. ---
    # [Batch, 3]
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :2]
    
    l_wrist_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :2]
    l_wrist_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :2]
    
    r_wrist_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :2]
    r_wrist_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :2]
    
    opp_torso_pos = opponent_agent.data.body_pos_w[:, torso_idx, :2]
    
    opp_torso_vel = opponent_agent.data.body_vel_w[:, torso_idx, :2]
    # --- 3. Compute pure punching velocity relative to the ego torso. ---
    # This filters out the robot's overall forward rushing velocity.
    # If the robot only walks forward in guard, l_wrist_vel and ego_torso_vel are nearly equal, so the result is close to 0.
    l_rel_vel = l_wrist_vel - ego_torso_vel
    r_rel_vel = r_wrist_vel - ego_torso_vel


    l_oprel_vel = opp_torso_vel - ego_torso_vel
    r_oprel_vel = opp_torso_vel - ego_torso_vel

    # --- 4. Compute attack direction from fist to opponent torso. ---
    l_dir_vec = opp_torso_pos - l_wrist_pos
    r_dir_vec = opp_torso_pos - r_wrist_pos
    
    # Normalize direction vectors.
    l_dir_norm = l_dir_vec / (torch.norm(l_dir_vec, dim=-1, keepdim=True) + 1e-6)
    r_dir_norm = r_dir_vec / (torch.norm(r_dir_vec, dim=-1, keepdim=True) + 1e-6)

    # --- 5. Compute effective attack velocity by projection. ---
    # The dot product is large only when relative velocity points toward the opponent.
    # dim: [Batch]
    l_effective_speed = torch.sum(l_rel_vel * l_dir_norm, dim=-1)
    r_effective_speed = torch.sum(r_rel_vel * r_dir_norm, dim=-1)

    l_op_effective_speed = torch.sum(l_oprel_vel * l_dir_norm, dim=-1)
    r_op_effective_speed = torch.sum(r_oprel_vel * r_dir_norm, dim=-1)

    # --- 6. Contact check. ---
    # Check whether the opponent torso and own fists receive force.
    is_opp_torso_hit = torch.max(torch.norm(net_contact_forces_opponent[:, :, sensor_cfg2.body_ids[2]], dim=-1), dim=1)[0] > threshold
    is_ego_rwrist_hit = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg1.body_ids[3]], dim=-1), dim=1)[0] > threshold
    is_ego_lwrist_hit = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg1.body_ids[2]], dim=-1), dim=1)[0] > threshold
    # --- 7. Combined check. ---
    # Criterion: opponent is hit and the hand has explosive relative velocity toward the opponent.
    if relative_by_ego:
        is_l_valid_hit = is_opp_torso_hit & is_ego_lwrist_hit & (l_effective_speed > vel_threshold)
        is_r_valid_hit = is_opp_torso_hit & is_ego_rwrist_hit & (r_effective_speed > vel_threshold)
    else:
        is_l_valid_hit = is_opp_torso_hit & is_ego_lwrist_hit & (l_op_effective_speed > vel_threshold)
        is_r_valid_hit = is_opp_torso_hit & is_ego_rwrist_hit & (r_op_effective_speed > vel_threshold)

    total_hit = (is_l_valid_hit | is_r_valid_hit).float()

    # if torch.any(total_hit > 0):
    #     idx = torch.argmax(total_hit)
    #     print(f"Hit! RelSpeed: {l_effective_speed[idx]:.2f}/{r_effective_speed[idx]:.2f}")

    return total_hit

def offensive_hit_reward_punch(env, sensor_cfg1: SceneEntityCfg, sensor_cfg2: SceneEntityCfg, 
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), 
               threshold: float = 1.0, 
               vel_threshold: float = 1.0,
               relative_by_ego: bool = True) -> torch.Tensor: # The relative-velocity threshold can be lower because base velocity is subtracted.
    '''
    relative_by_ego: True use self torso velocity to compute relative velocity; False use opponent torso velocity to compute relative velocity.
    '''
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    contact_sensor_ego: ContactSensor = env.scene.sensors[sensor_cfg1.name]
    contact_sensor_opponent: ContactSensor = env.scene.sensors[sensor_cfg2.name]
    net_contact_forces_ego = contact_sensor_ego.data.net_forces_w_history
    net_contact_forces_opponent = contact_sensor_opponent.data.net_forces_w_history

    # --- 1. Get key link indices. ---
    # Confirm the names against your URDF; this assumes standard G1 naming.
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")

    # --- 2. Get positions and velocities. ---
    # [Batch, 3]
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    
    l_wrist_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_wrist_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :3]
    
    r_wrist_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_wrist_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :3]
    
    opp_torso_pos = opponent_agent.data.body_pos_w[:, torso_idx, :3]
    opp_torso_vel = opponent_agent.data.body_vel_w[:, torso_idx, :3]

    # --- 3. Compute pure punching velocity relative to the ego torso. ---
    # This filters out the robot's overall forward rushing velocity.
    # If the robot only walks forward in guard, l_wrist_vel and ego_torso_vel are nearly equal, so the result is close to 0.
    l_rel_vel = l_wrist_vel - ego_torso_vel
    r_rel_vel = r_wrist_vel - ego_torso_vel

    l_oprel_vel = opp_torso_vel - ego_torso_vel
    r_oprel_vel = opp_torso_vel - ego_torso_vel

    # --- 4. Get positions for all target body parts. ---
    # Use sensor_cfg2.body_names to get positions for all target body parts.
    # sensor_cfg2.body_names contains: ["right_hip_roll_link", "left_hip_roll_link", "torso_link", "pelvis"].
    opp_target_positions = []
    for body_name in sensor_cfg2.body_names:
        if body_name in opponent_agent.body_names:
            target_idx = opponent_agent.body_names.index(body_name)
            opp_target_positions.append(opponent_agent.data.body_pos_w[:, target_idx, :3])
    
    if len(opp_target_positions) == 0:
        # Fallback: use torso if no target body parts were found.
        opp_target_positions = [opp_torso_pos]
    
    # Stack all target body-part positions: [num_targets, Batch, 3].
    opp_target_positions_tensor = torch.stack(opp_target_positions, dim=0)  # [num_targets, B, 3]
    
    # --- 5. Compute attack direction and effective speed for each target body part. ---
    # Compute direction vectors from each wrist to each target body part.
    # l_wrist_pos: [B, 3], opp_target_positions_tensor: [num_targets, B, 3]
    l_dir_vecs = opp_target_positions_tensor - l_wrist_pos.unsqueeze(0)  # [num_targets, B, 3]
    r_dir_vecs = opp_target_positions_tensor - r_wrist_pos.unsqueeze(0)  # [num_targets, B, 3]
    
    # Normalize direction vectors.
    l_dir_norms = l_dir_vecs / (torch.norm(l_dir_vecs, dim=-1, keepdim=True) + 1e-6)  # [num_targets, B, 3]
    r_dir_norms = r_dir_vecs / (torch.norm(r_dir_vecs, dim=-1, keepdim=True) + 1e-6)  # [num_targets, B, 3]
    
    # Compute effective attack speed for each target body part.
    # l_rel_vel: [B, 3], l_dir_norms: [num_targets, B, 3]
    l_effective_speeds = torch.sum(l_rel_vel.unsqueeze(0) * l_dir_norms, dim=-1)  # [num_targets, B]
    r_effective_speeds = torch.sum(r_rel_vel.unsqueeze(0) * r_dir_norms, dim=-1)  # [num_targets, B]
    
    l_op_effective_speeds = torch.sum(l_oprel_vel.unsqueeze(0) * l_dir_norms, dim=-1)  # [num_targets, B]
    r_op_effective_speeds = torch.sum(r_oprel_vel.unsqueeze(0) * r_dir_norms, dim=-1)  # [num_targets, B]
    
    # --- 6. Contact check. ---
    # Check each target body part separately for hits.
    # sensor_cfg2.body_ids should contain these body-part indices in the same order as body_names.
    is_opp_body_hit_list = []
    for body_id in sensor_cfg2.body_ids:
        is_hit = torch.max(torch.norm(net_contact_forces_opponent[:, :, body_id], dim=-1), dim=1)[0] > threshold
        is_opp_body_hit_list.append(is_hit)
    
    # Convert the list to a tensor: [num_targets, B].
    is_opp_body_hit_tensor = torch.stack(is_opp_body_hit_list, dim=0)  # [num_targets, B]
    
    # Check whether own fists receive force.
    # sensor_cfg1.body_ids[0] = left_wrist, sensor_cfg1.body_ids[1] = right_wrist
    if len(sensor_cfg1.body_ids) >= 2:
        is_ego_lwrist_hit = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg1.body_ids[0]], dim=-1), dim=1)[0] > threshold
        is_ego_rwrist_hit = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg1.body_ids[1]], dim=-1), dim=1)[0] > threshold
    else:
        # Fallback if body_ids structure is different
        is_ego_lwrist_hit = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        is_ego_rwrist_hit = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    
    # --- 7. Perform the combined check separately for each target body part. ---
    # For each target body part, check: target hit, fist receives force, and effective speed toward the target is sufficient.
    # l_effective_speeds: [num_targets, B]
    # is_opp_body_hit_tensor: [num_targets, B]
    # is_ego_lwrist_hit: [B]
    # is_ego_rwrist_hit: [B]
    
    if relative_by_ego:
        # Check whether the left hand effectively hits each target body part.
        # l_effective_speeds[i]: [B] - effective speed from the left hand to target body part i.
        # is_opp_body_hit_tensor[i]: [B] - whether target body part i is hit.
        is_l_valid_hit_per_target = (
            is_opp_body_hit_tensor &  # [num_targets, B] - whether each body part is hit.
            is_ego_lwrist_hit.unsqueeze(0) &  # [1, B] -> [num_targets, B] - whether the left hand receives force.
            (l_effective_speeds > vel_threshold)  # [num_targets, B] - whether effective speed to each body part is sufficient.
        )  # [num_targets, B]
        
        # Check whether the right hand effectively hits each target body part.
        is_r_valid_hit_per_target = (
            is_opp_body_hit_tensor &  # [num_targets, B]
            is_ego_rwrist_hit.unsqueeze(0) &  # [1, B] -> [num_targets, B]
            (r_effective_speeds > vel_threshold)  # [num_targets, B]
        )  # [num_targets, B]
    else:
        # Use opponent-relative speed.
        is_l_valid_hit_per_target = (
            is_opp_body_hit_tensor &
            is_ego_lwrist_hit.unsqueeze(0) &
            (l_op_effective_speeds > vel_threshold)
        )  # [num_targets, B]
        
        is_r_valid_hit_per_target = (
            is_opp_body_hit_tensor &
            is_ego_rwrist_hit.unsqueeze(0) &
            (r_op_effective_speeds > vel_threshold)
        )  # [num_targets, B]
    
    # Score if any target body part is effectively hit by either hand.
    # First OR per body part across hands, then OR across all body parts.
    is_l_valid_hit = is_l_valid_hit_per_target.any(dim=0)  # [B] - whether the left hand effectively hits any body part.
    is_r_valid_hit = is_r_valid_hit_per_target.any(dim=0)  # [B] - whether the right hand effectively hits any body part.
    total_hit = (is_l_valid_hit | is_r_valid_hit).float()

    # if torch.any(total_hit > 0):
    #     idx = torch.argmax(total_hit)
    #     print(f"Hit! RelSpeed: {l_effective_speed[idx]:.2f}/{r_effective_speed[idx]:.2f}")

    return total_hit

def defensive_hit_penalty_punch(env, sensor_cfg1: SceneEntityCfg, sensor_cfg2: SceneEntityCfg, 
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), 
               threshold: float = 1.0, 
               vel_threshold: float = 1.0,
               relative_by_ego: bool = True) -> torch.Tensor: # The relative-velocity threshold can be lower because base velocity is subtracted.
    '''
    relative_by_ego: True use self torso velocity to compute relative velocity; False use opponent torso velocity to compute relative velocity.
    '''
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    contact_sensor_ego: ContactSensor = env.scene.sensors[sensor_cfg2.name]
    contact_sensor_opponent: ContactSensor = env.scene.sensors[sensor_cfg1.name]
    net_contact_forces_ego = contact_sensor_ego.data.net_forces_w_history
    net_contact_forces_opponent = contact_sensor_opponent.data.net_forces_w_history

    # --- 1. Get key link indices. ---
    # Confirm the names against your URDF; this assumes standard G1 naming.
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")

    # --- 2. Get positions and velocities. ---
    # [Batch, 3]
    opp_torso_vel = opponent_agent.data.body_vel_w[:, torso_idx, :3]
    
    l_wrist_pos = opponent_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_wrist_vel = opponent_agent.data.body_vel_w[:, l_wrist_idx, :3]
    
    r_wrist_pos = opponent_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_wrist_vel = opponent_agent.data.body_vel_w[:, r_wrist_idx, :3]
    
    ego_torso_pos = ego_agent.data.body_pos_w[:, torso_idx, :3]
    
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]

    # --- 3. Compute pure punching velocity relative to the opponent torso. ---
    # This filters out the robot's overall forward rushing velocity.
    # If the robot only walks forward in guard, l_wrist_vel and ego_torso_vel are nearly equal, so the result is close to 0.
    l_rel_vel = l_wrist_vel - opp_torso_vel
    r_rel_vel = r_wrist_vel - opp_torso_vel


    l_oprel_vel = opp_torso_vel - ego_torso_vel
    r_oprel_vel = opp_torso_vel - ego_torso_vel

    # --- 4. Compute attack direction from fist to ego torso. ---
    l_dir_vec = ego_torso_pos - l_wrist_pos
    r_dir_vec = ego_torso_pos - r_wrist_pos
    
    # Normalize direction vectors.
    l_dir_norm = l_dir_vec / (torch.norm(l_dir_vec, dim=-1, keepdim=True) + 1e-6)
    r_dir_norm = r_dir_vec / (torch.norm(r_dir_vec, dim=-1, keepdim=True) + 1e-6)
    # --- 5. Compute effective attack velocity by projection. ---
    # The dot product is large only when relative velocity points toward the opponent.
    # dim: [Batch]
    l_effective_speed = torch.sum(l_rel_vel * l_dir_norm, dim=-1)
    r_effective_speed = torch.sum(r_rel_vel * r_dir_norm, dim=-1)

    l_op_effective_speed = torch.sum(l_oprel_vel * l_dir_norm, dim=-1)
    r_op_effective_speed = torch.sum(r_oprel_vel * r_dir_norm, dim=-1)

    # --- 6. Contact check. ---
    # Check whether the ego torso and opponent fists receive force.
    is_ego_torso_hit = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg2.body_ids[2]], dim=-1), dim=1)[0] > threshold
    is_opp_rwrist_hit = torch.max(torch.norm(net_contact_forces_opponent[:, :, sensor_cfg1.body_ids[3]], dim=-1), dim=1)[0] > threshold
    is_opp_lwrist_hit = torch.max(torch.norm(net_contact_forces_opponent[:, :, sensor_cfg1.body_ids[2]], dim=-1), dim=1)[0] > threshold
    # --- 7. Combined check. ---
    # Criterion: ego is hit and the hand has explosive relative velocity toward ego.
    if relative_by_ego:
        is_l_valid_hit = is_ego_torso_hit & is_opp_lwrist_hit & (l_effective_speed > vel_threshold)
        is_r_valid_hit = is_ego_torso_hit & is_opp_rwrist_hit & (r_effective_speed > vel_threshold)
    else:
        is_l_valid_hit = is_ego_torso_hit & is_opp_lwrist_hit & (l_op_effective_speed > vel_threshold)
        is_r_valid_hit = is_ego_torso_hit & is_opp_rwrist_hit & (r_op_effective_speed > vel_threshold)

    total_hit = (is_l_valid_hit | is_r_valid_hit).float()

    # if torch.any(total_hit > 0):
    #     idx = torch.argmax(total_hit)
    #     print(f"Hit! RelSpeed: {l_effective_speed[idx]:.2f}/{r_effective_speed[idx]:.2f}")

    return total_hit
    
def defensive_hit_penalty(env, sensor_cfg1: SceneEntityCfg, sensor_cfg2: SceneEntityCfg, 
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), threshold: float = 0.1) -> torch.Tensor:
    contact_sensor_ego: ContactSensor = env.scene.sensors[sensor_cfg1.name]
    contact_sensor_opponent: ContactSensor = env.scene.sensors[sensor_cfg2.name]
    net_contact_forces_ego = contact_sensor_ego.data.net_forces_w_history
    net_contact_forces_opponent = contact_sensor_opponent.data.net_forces_w_history
    is_contact_ego_legs = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg1.body_ids[:2]], dim=-1), dim=1)[0] > threshold
    is_contact_ego_legs = torch.any(is_contact_ego_legs, dim=-1)# TODO filter the contact with the ground ! haven't done
    
    is_contact_ego_torso = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg1.body_ids[2:]], dim=-1), dim=1)[0] > threshold
    is_contact_ego_torso = torch.any(is_contact_ego_torso, dim=-1) 
    
    is_contact_opponent_wrists = torch.max(torch.norm(net_contact_forces_opponent[:, :, sensor_cfg2.body_ids[2:]], dim=-1), dim=1)[0] > threshold
    is_contact_opponent_wrists = torch.any(is_contact_opponent_wrists, dim=-1)
    
    is_contact_opponent_legs = torch.max(torch.norm(net_contact_forces_opponent[:, :, sensor_cfg2.body_ids[:2]], dim=-1), dim=1)[0] > threshold
    is_contact_opponent_legs = torch.any(is_contact_opponent_legs, dim=-1)
    
    defensive_wrist_hit_torso = is_contact_ego_torso & is_contact_opponent_wrists
    offensive_leg_hit_torso = is_contact_ego_torso & is_contact_opponent_legs
    offensive_leg_hit_leg = is_contact_ego_legs & is_contact_opponent_legs
    # print(f"defensive_wrist_hit_torso: {defensive_wrist_hit_torso.shape}")
    
    # return -torch.sum(defensive_wrist_hit_torso, dim=-1) # TODO add the other two once filter the contact with the ground.
    return -defensive_wrist_hit_torso.float()

def target_dist(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), std: float = 0.1, min_dist: float = 0.3) -> torch.Tensor:
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    torso_index = ego_agent.body_names.index("torso_link")
    ego_agent_torso_pos = ego_agent.data.body_pos_w[:, torso_index:torso_index+1]
    opponent_agent_torso_pos = opponent_agent.data.body_pos_w[:, torso_index:torso_index+1]
    error = torch.sum(torch.square(ego_agent_torso_pos - opponent_agent_torso_pos), dim=-1)
    distance = torch.sqrt(error)
    too_close_mask = distance < min_dist
    base_reward = torch.exp(-error / std**2)
    
    penalty = torch.where(
        too_close_mask,
        (min_dist - distance) / min_dist,  # Normalized penalty term.
        torch.zeros_like(distance)
    )
    """
    penalty = torch.where(
        too_close_mask,
        torch.full_like(base_reward, -1.0),  # Larger negative reward.
        torch.zeros_like(base_reward)
    )
    """
    final_reward = base_reward - penalty
    # print(f"target_dist: {final_reward.shape}")   # num_envs, 1
    return final_reward.mean(-1)

def dodge_success_reward(env, sensor_cfg1: SceneEntityCfg, sensor_cfg2: SceneEntityCfg,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                         dist_threshold: float = 0.35,  # Distance considered dangerous.
                         vel_threshold: float = 1.0,
                         force_threshold: float = 20.0) -> torch.Tensor: # Force threshold for attack detection.
    """
    Reward dodging when an opponent's fist passes near the ego body at high speed without collision.
    """
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    # 1. Get opponent fist positions and velocities in the global frame.
    opp_l_wrist_idx = opponent_agent.body_names.index("left_wrist_yaw_link")
    opp_r_wrist_idx = opponent_agent.body_names.index("right_wrist_yaw_link")
    B = ego_agent.data.body_pos_w.shape[0]
    opp_wrists_pos = torch.stack([
        opponent_agent.data.body_pos_w[:, opp_l_wrist_idx],
        opponent_agent.data.body_pos_w[:, opp_r_wrist_idx]
    ], dim=1) # [B, 2, 3]
    
    opp_wrists_vel = torch.stack([
        opponent_agent.data.body_vel_w[:, opp_l_wrist_idx][..., :3],
        opponent_agent.data.body_vel_w[:, opp_r_wrist_idx][..., :3]
    ], dim=1) # [B, 2, 3]
    
    # 2. Get ego key dodge targets: head and torso.
    # ego_head_idx = ego_agent.body_names.index("head_link") # Assume head_link exists; otherwise use torso.
    ego_torso_idx = ego_agent.body_names.index("torso_link")
    
    ego_targets_pos = torch.stack([
        # ego_agent.data.body_pos_w[:, ego_head_idx],
        ego_agent.data.body_pos_w[:, ego_torso_idx]
    ], dim=1).view(B, -1, 3) # [B, 1, 3] # 1 for only torso, 2 for head and torso

    # 3. Compute distance matrix [B, 2 opponent wrists, 2 ego parts].
    # Expand dimensions for broadcasting.
    p1 = opp_wrists_pos.unsqueeze(2)  # [B, 2, 1, 3]
    p2 = ego_targets_pos.unsqueeze(1) # [B, 1, 1, 3]
    dist = torch.norm(p1 - p2, dim=-1) # [B, 2, 1] -> distance from each opponent fist to each ego body part.

    # 4. Check whether the fist is in a dangerous near-miss region.
    is_near = dist < dist_threshold # [B, 2, 1]

    # 5. Check whether the opponent is attacking with enough fist speed.
    # Simple version: velocity magnitude > threshold.
    # Advanced version: velocity direction points toward ego.
    wrist_torso_vec = opp_wrists_pos.unsqueeze(2) - ego_targets_pos.unsqueeze(1)  # [B, 2, 1, 3]
    
    # TODO: TORSO is A LARGE PART OF BODY. The DIR MAYBE NOT ACCURATE ENOUGH.

    wrist_torso_dir = wrist_torso_vec / (torch.norm(wrist_torso_vec, dim=-1, keepdim=True) + 1e-8)  # [B, 2, 1, 3]
    wrist_vel_dir = opp_wrists_vel.unsqueeze(2) / (torch.norm(opp_wrists_vel.unsqueeze(2), dim=-1, keepdim=True) + 1e-8)  # [B, 2, 1, 3]
    # Advanced Version
    speed_projected = torch.sum(opp_wrists_vel.unsqueeze(2) * wrist_torso_dir, dim=-1)  # [B, 2, 1]
    is_attacking = (speed_projected > vel_threshold)

    # Easy Version
    # speed = torch.norm(opp_wrists_vel, dim=-1).unsqueeze(-1) # [B, 2, 1]
    # is_attacking = speed > vel_threshold

    # 6. Check whether a collision occurred. If contact happens, no dodge reward is given.
    # Reuse the previous contact detection logic.
    contact_sensor_ego: ContactSensor = env.scene.sensors[sensor_cfg1.name]
    net_contact_forces = contact_sensor_ego.data.net_forces_w_history
    contact_sensor_opponent: ContactSensor = env.scene.sensors[sensor_cfg2.name]
    net_contact_forces_opponent = contact_sensor_opponent.data.net_forces_w_history

    # Check whether head and torso have contact force.
    # Accurate body_ids indices are required here.
    torso_ids = sensor_cfg1.body_ids[0] # ego torso. # 1
    wrist_ids_opp = sensor_cfg2.body_ids # opponent wrist (use wrist to hit) # list 2
    # TODO: If we consider the kick case, we need to add ankle ids, but we need to figure out the force is not from the ground.
    
    is_hit_torso_ego = torch.amax(torch.norm(net_contact_forces[:, :, torso_ids], dim=-1), dim=1).view(B, -1) > force_threshold # Slightly higher threshold to filter noise. # B x 1
    is_hit_wrist_opponent = torch.amax(torch.norm(net_contact_forces_opponent[:, :, wrist_ids_opp], dim=-1), dim=1) > force_threshold # Max force in His, Max Bodies Force. # B x 2

    is_hit = is_hit_torso_ego.unsqueeze(1) & is_hit_wrist_opponent.unsqueeze(2)  # [B, 2, 1]

    # 7. Combined computation.
    # Reward only when the opponent fist is fast, close to ego, and ego is not hit.
    dodge_success = (is_near & is_attacking & (~is_hit))
    
    # Reward if any body part successfully dodges any fist.
    # Result shape: [B].
    reward = torch.any(dodge_success.view(dodge_success.shape[0], -1), dim=-1).float()
    
    return reward

def offensive_initiative(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                        std: float = 0.2) -> torch.Tensor:
    """Offensive initiative reward based on how threatening the fists are to the opponent.
    Only torso punches are considered, using velocity in the local coordinate frame.
    """
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    
    # Get ego fist positions and velocities.
    left_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    right_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    
    left_wrist_pos = ego_agent.data.body_pos_w[:, left_wrist_idx]
    right_wrist_pos = ego_agent.data.body_pos_w[:, right_wrist_idx]
    left_wrist_vel = ego_agent.data.body_vel_w[:, left_wrist_idx][..., :3]
    right_wrist_vel = ego_agent.data.body_vel_w[:, right_wrist_idx][..., :3]
    
    # Get torso position and orientation as the local coordinate-frame reference.
    torso_idx = ego_agent.body_names.index("torso_link")
    torso_pos = ego_agent.data.body_pos_w[:, torso_idx]
    torso_quat = ego_agent.data.body_quat_w[:, torso_idx]
    
    # Get opponent key body-part position: torso.
    opponent_torso_idx = opponent_agent.body_names.index("torso_link")
    opponent_torso_pos = opponent_agent.data.body_pos_w[:, opponent_torso_idx]
    
    # Compute the minimum distance from fists to opponent key body parts.
    wrist_positions = torch.stack([left_wrist_pos, right_wrist_pos], dim=1)  # [batch, 2, 3]
    opponent_targets = opponent_torso_pos.unsqueeze(1)  # [batch, 1, 3]
    
    # Compute the minimum distance from each fist to each target.
    min_dist_per_wrist = []
    for i in range(2):  # Left and right hands.
        wrist_pos = wrist_positions[:, i]
        diff = wrist_pos.unsqueeze(1) - opponent_targets  # [batch, 1, 3]
        distances = torch.norm(diff, dim=-1)  # [batch, 1]
        min_dist = torch.min(distances, dim=1)[0]  # [batch]
        min_dist_per_wrist.append(min_dist)
    
    min_dist_per_wrist = torch.stack(min_dist_per_wrist, dim=1)  # [batch, 2]
    
    # Compute fist velocity components toward opponent key body parts in the local coordinate frame.
    initiative_per_wrist = []
    for i in range(2):  # Left and right hands.
        wrist_pos = wrist_positions[:, i]
        wrist_vel_global = torch.stack([left_wrist_vel, right_wrist_vel], dim=1)[:, i]
        
        # Convert velocity from the global coordinate frame to the local coordinate frame.
        # Use torso rotation as the reference coordinate frame.
        wrist_vel_local = quat_apply_inverse(torso_quat, wrist_vel_global)
        
        # Compute direction to the nearest target in the global coordinate frame.
        diff = wrist_pos.unsqueeze(1) - opponent_targets  # [batch, 2, 3]
        distances = torch.norm(diff, dim=-1)  # [batch, 2]
        min_idx = torch.argmin(distances, dim=1)  # [batch]
        
        # Get the nearest target position.
        batch_indices = torch.arange(opponent_targets.shape[0], device=opponent_targets.device)
        closest_target_pos = opponent_targets[batch_indices, min_idx]  # [batch, 3]
        
        # Compute direction to the nearest target in the global coordinate frame.
        direction_to_target_global = closest_target_pos - wrist_pos  # [batch, 3]
        direction_to_target_global = direction_to_target_global / (torch.norm(direction_to_target_global, dim=-1, keepdim=True) + 1e-6)
        
        # Convert direction from the global coordinate frame to the local coordinate frame.
        direction_to_target_local = quat_apply_inverse(torso_quat, direction_to_target_global)
        
        # Compute the velocity projection onto the target direction in the local coordinate frame.
        approach_velocity = torch.sum(wrist_vel_local * direction_to_target_local, dim=-1)  # [batch]
        
        # Only consider positive velocity toward the target.
        approach_velocity = torch.where(
            approach_velocity > 0,
            approach_velocity,
            torch.zeros_like(approach_velocity)
        )
        
        initiative_per_wrist.append(approach_velocity)
    
    initiative_per_wrist = torch.stack(initiative_per_wrist, dim=1)  # [batch, 2]
    
    # Combine initiative from both fists.
    max_initiative = torch.max(initiative_per_wrist, dim=1)[0]  # Take the most threatening fist.
    
    # Distance weight: closer distance gives higher weight.
    min_distance = torch.min(min_dist_per_wrist, dim=1)[0]  # [batch]
    distance_weight = torch.exp(-min_distance / std)
    
    # Final reward = maximum initiative times distance weight.
    offensive_reward = max_initiative * distance_weight
    
    return offensive_reward
    
def balance_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                  upright_threshold: float = 0.7, with_angular: bool = False, is_ego: bool = True) -> torch.Tensor:
    """Balance reward for staying upright and stable."""
    if is_ego:
        ego_agent: Articulation = env.scene[asset_cfg.name]
    else:
        ego_agent: Articulation = env.get_opponent(asset_cfg.name)

    # Torso uprightness: dot product between the z axis and gravity direction.
    torso_idx = ego_agent.body_names.index("torso_link")
    torso_quat = ego_agent.data.body_quat_w[:, torso_idx]
    up_vector = torch.tensor([0, 0, 1], dtype=torch.float, device=env.device).repeat(torso_quat.shape[0], 1)
    
    # Extract orientation from the quaternion.
    torso_up = quat_apply(torso_quat, up_vector)
    uprightness = torso_up[:, 2]  # z component.
    
    # Upright reward.
    upright_reward = torch.where(uprightness > upright_threshold, 
                               uprightness, torch.zeros_like(uprightness))
    
    # Stability reward; smaller angular velocity is better.
    torso_ang_vel = ego_agent.data.body_ang_vel_w[:, torso_idx]
    if with_angular:
        angular_vel_norm = torch.norm(torso_ang_vel, dim=-1)
        stability_reward = torch.exp(-angular_vel_norm)
        return upright_reward + stability_reward
    else:
        return upright_reward

def energy_efficiency(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                     energy_scale: float = 0.01) -> torch.Tensor:
    """Energy efficiency reward that encourages efficient energy use."""
    ego_agent: Articulation = env.scene[asset_cfg.name]
    
    # Compute joint-torque energy consumption.
    joint_torque = ego_agent.data.applied_torque
    joint_velocity = ego_agent.data.joint_vel
    power_consumption = torch.sum(torch.abs(joint_torque * joint_velocity), dim=-1)
    
    # Energy efficiency reward; lower consumption is better.
    energy_reward = -power_consumption * energy_scale
    
    return energy_reward.mean(-1)

def get_current_latent(env: ManagerBasedRLEnv, asset_name: str) -> torch.Tensor:
    """Get the current latent code."""
    action_manager = env.action_managers[asset_name] if hasattr(env, "action_managers") else env.action_manager
    import pdb; pdb.set_trace()
    pass

def tactic_diversity(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                    diversity_scale: float = 0.1) -> torch.Tensor: #TODO 
    """Tactical diversity reward that encourages using different latent skills."""
    # Get current and historical latent codes.
    current_latent = get_current_latent(env, asset_cfg.name)
    latent_history = get_latent_history(env, asset_cfg.name)
    
    if latent_history is not None:
        # Compute the difference from historical latent codes.
        latent_diff = torch.norm(current_latent - latent_history, dim=-1)
        diversity_reward = latent_diff * diversity_scale
    else:
        diversity_reward = torch.zeros_like(current_latent[:, 0])
    
    return diversity_reward.mean(-1)

def compute_min_distance(points_a, points_b):
    """Compute the minimum distance between two point sets."""
    # points_a: [batch, num_a, 3], points_b: [batch, num_b, 3]
    diff = points_a.unsqueeze(2) - points_b.unsqueeze(1)  # [batch, num_a, num_b, 3]
    distances = torch.norm(diff, dim=-1)  # [batch, num_a, num_b]
    min_distances = torch.min(distances, dim=2)[0]  # [batch, num_a]
    return torch.min(min_distances, dim=1)[0]  # [batch]


def distance_penalty(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), min_dist: float = 1.5, max_dist: float = 2.0, scale: float = 0.075) -> torch.Tensor:
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    torso_index = ego_agent.body_names.index("torso_link")
    ego_agent_torso_pos = ego_agent.data.body_pos_w[:, torso_index:torso_index+1]
    opponent_agent_torso_pos = opponent_agent.data.body_pos_w[:, torso_index:torso_index+1]
    error = torch.sum(torch.square(ego_agent_torso_pos - opponent_agent_torso_pos), dim=-1)
    distance = torch.sqrt(error[..., :2])
    midpoint = (min_dist + max_dist) / 2.0
    sigmoid_input = (distance - midpoint) / scale
    reward = -torch.sigmoid(sigmoid_input)
    return reward.mean(-1)

def glove_distance_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), std: float = 0.5) -> torch.Tensor:
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    left_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    right_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    opponent_torso_idx = opponent_agent.body_names.index("torso_link")
    left_wrist_pos = ego_agent.data.body_pos_w[:, left_wrist_idx]
    right_wrist_pos = ego_agent.data.body_pos_w[:, right_wrist_idx]
    opponent_torso_pos = opponent_agent.data.body_pos_w[:, opponent_torso_idx]
    left_error = torch.sum(torch.square(left_wrist_pos[:, :2] - opponent_torso_pos[:, :2]), dim=-1)
    right_error = torch.sum(torch.square(right_wrist_pos[:, :2] - opponent_torso_pos[:, :2]), dim=-1)
    error = torch.min(left_error, right_error)
    reward = torch.exp(-torch.sqrt(error) / (std**2))
    return reward

def face_opponent_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                         temperature: float = 1, sigma: float = 0.3) -> torch.Tensor:
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    
    # Get the ego forward vector, assuming the G1 torso forward direction is +x.
    torso_idx = ego_agent.body_names.index("torso_link")
    ego_quat = ego_agent.data.body_quat_w[:, torso_idx]
    ego_pos = ego_agent.data.body_pos_w[:, torso_idx]
    
    # Compute the vector pointing to the opponent.
    opp_pos = opponent_agent.data.body_pos_w[:, torso_idx] # Alternatively, use the opponent root.
    target_vec = opp_pos - ego_pos
    target_vec[..., 2] = 0.0 # Ignore height difference and only use 2D-plane heading.
    target_dir = target_vec / (torch.norm(target_vec, dim=-1, keepdim=True) + 1e-6)
    
    # Ego forward vector.
    # quaternion to rotation matrix col 0 (forward x)
    # Alternatively, use quat_apply.
    forward = torch.tensor([1.0, 0.0, 0.0], device=env.device).repeat(ego_pos.shape[0], 1)
    ego_forward = quat_apply(ego_quat, forward)
    ego_forward[..., 2] = 0.0
    ego_forward = ego_forward / (torch.norm(ego_forward, dim=-1, keepdim=True) + 1e-6)
    
    # Use dot product to compute similarity in [-1, 1].
    dot_prod = torch.sum(ego_forward * target_dir, dim=-1)
    
    # Map to [0, 1] or keep it linear.
    reward = torch.clamp(dot_prod, min=0.0) ** temperature 
    # A steeper curve can be used to force direct facing.
    # reward = 0.5 * (dot_prod + 1.0)
    # Below is the exponential mapping
    # error = 1 - dot_prod
    # reward = torch.exp(-error / sigma)
    return reward

def punch_speed(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),) -> torch.Tensor: # The relative-velocity threshold can be lower because base velocity is subtracted.
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")

    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    
    l_wrist_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_wrist_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :3]
    
    r_wrist_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_wrist_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :3]
    
    opp_torso_pos = opponent_agent.data.body_pos_w[:, torso_idx, :3]

    # --- 3. Compute pure punching velocity relative to the ego torso. ---
    # This filters out the robot's overall forward rushing velocity.
    # If the robot only walks forward in guard, l_wrist_vel and ego_torso_vel are nearly equal, so the result is close to 0.
    l_rel_vel = l_wrist_vel - ego_torso_vel
    r_rel_vel = r_wrist_vel - ego_torso_vel

    # --- 4. Compute attack direction from fist to opponent torso. ---
    l_dir_vec = opp_torso_pos - l_wrist_pos
    r_dir_vec = opp_torso_pos - r_wrist_pos
    
    # Normalize direction vectors.
    l_dir_norm = l_dir_vec / (torch.norm(l_dir_vec, dim=-1, keepdim=True) + 1e-6)
    r_dir_norm = r_dir_vec / (torch.norm(r_dir_vec, dim=-1, keepdim=True) + 1e-6)

    # --- 5. Compute effective attack velocity by projection. ---
    # The dot product is large only when relative velocity points toward the opponent.
    # dim: [Batch]
    l_effective_speed = torch.sum(l_rel_vel * l_dir_norm, dim=-1)
    r_effective_speed = torch.sum(r_rel_vel * r_dir_norm, dim=-1)

    speed = torch.square(l_effective_speed) + torch.square(r_effective_speed)

    return speed

def dense_punch_guide_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), vel_threshold: float = 5.0, distance_scale: float = 5.0,
                        ) -> torch.Tensor:
    '''
    Adding rew for the velocity of wrist with related to torso, along the dirction towards opponent.
    '''
    ego_agent: Articulation = env.scene[asset_cfg.name]
    left_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    right_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    torso_idx = ego_agent.body_names.index("torso_link")
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    opponent_torso_idx = opponent_agent.body_names.index("torso_link")

    left_wrist_rel_vel = ego_agent.data.body_vel_w[:, left_wrist_idx][..., :3] - ego_agent.data.body_vel_w[:, torso_idx][..., :3]
    right_wrist_rel_vel = ego_agent.data.body_vel_w[:, right_wrist_idx][..., :3] - ego_agent.data.body_vel_w[:, torso_idx][..., :3]
    ego_left_wrist_pos = ego_agent.data.body_pos_w[:, left_wrist_idx]
    ego_right_wrist_pos = ego_agent.data.body_pos_w[:, right_wrist_idx]
    opp_torso_pos = opponent_agent.data.body_pos_w[:, opponent_torso_idx]

    left_dir_vec = opp_torso_pos - ego_left_wrist_pos
    right_dir_vec = opp_torso_pos - ego_right_wrist_pos

    left_dir_norm = left_dir_vec / (torch.norm(left_dir_vec, dim=-1, keepdim=True) + 1e-6)
    right_dir_norm = right_dir_vec / (torch.norm(right_dir_vec, dim=-1, keepdim=True) + 1e-6)
    left_effective_speed = torch.sum(left_wrist_rel_vel * left_dir_norm, dim=-1)
    right_effective_speed = torch.sum(right_wrist_rel_vel * right_dir_norm, dim=-1)

    left_effective_speed = torch.clip(left_effective_speed, min=0.0, max=vel_threshold)
    right_effective_speed = torch.clip(right_effective_speed, min=0.0, max=vel_threshold)

    left_wrist_distance = torch.norm(ego_left_wrist_pos[...,:2] - opp_torso_pos[..., :2], dim=-1) * distance_scale
    right_wrist_distance = torch.norm(ego_right_wrist_pos[...,:2] - opp_torso_pos[...,:2], dim=-1) * distance_scale
    total_effective_speed = torch.square(left_effective_speed/left_wrist_distance.clip(min=0.05)) + torch.square(right_effective_speed/right_wrist_distance.clip(min=0.05))

    return total_effective_speed

def velocity_towards_opponent_reward(
    env, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    Encourages the x-y plane linear velocity to be directed towards the opponent’s root position.
    Formula: r = (v_xy · dir_xy)
    """
    # 1. Get agent and opponent.
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    # 2. Get root position and velocity.
    # Articulation.data.root_pos_w shape: [Batch, 3]
    # Articulation.data.root_lin_vel_w shape: [Batch, 3]
    ego_pos = ego_agent.data.root_pos_w
    ego_vel = ego_agent.data.root_lin_vel_w
    opp_pos = opponent_agent.data.root_pos_w

    # 3. Compute direction vector to the opponent using only the XY plane.
    # Target Vector: Opponent - Ego
    target_vec = opp_pos - ego_pos
    target_vec[:, 2] = 0.0  # Ignore height difference on the z-axis.

    # Normalize to get the direction unit vector.
    target_dir = target_vec / (torch.norm(target_vec, dim=-1, keepdim=True) + 1e-6)

    # 4. Get the ego XY-plane velocity.
    vel_xy = ego_vel.clone()
    vel_xy[:, 2] = 0.0

    # 5. Compute projection by dot product.
    # Result = speed magnitude * cos(angle).
    # Angle < 90 degrees, approaching, gives positive reward.
    # Angle > 90 degrees, moving away, gives negative reward as penalty.
    projected_vel = torch.sum(vel_xy * target_dir, dim=-1)

    return projected_vel
    # return torch.clamp(projected_vel, max=2.0) NOTE fast vel towards opponent is not always good

def punch_proximity_reward(
    env, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), 
    target_body_names: list[str] = ["torso_link", "head_link"], # Attack targets.
    scale: float = 10.0
) -> torch.Tensor:
    """
    Replicates the formula: r = exp(-10 * min(||p_sword - p_target||^2))
    Encourages the fists to get closer to the opponent's target body parts.
    """
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    
    # --- 1. Get fist positions as weapons. ---
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")
    
    # Shape: [Batch, 2, 3]  (2 represents Left and Right hands)
    weapon_pos = torch.stack([
        ego_agent.data.body_pos_w[:, l_wrist_idx],
        ego_agent.data.body_pos_w[:, r_wrist_idx]
    ], dim=1)
    # --- 2. Get opponent target body-part positions. ---
    # Dynamically look up opponent body-part indices.
    target_indices = [opponent_agent.body_names.index(name) for name in target_body_names]
    
    # Shape: [Batch, Num_Targets, 3] (e.g., Head and Torso)
    targets_pos = opponent_agent.data.body_pos_w[:, target_indices]

    # --- 3. Compute distance matrix. ---
    # Use broadcasting to compute the distance from each fist to each target.
    # weapon_pos: [B, 2, 1, 3]
    # targets_pos: [B, 1, T, 3]
    # diff: [B, 2, T, 3]
    diff = weapon_pos.unsqueeze(2) - targets_pos.unsqueeze(1) # B x 2 x T x 3
    # diff = weapon_pos - targets_pos
    
    # Compute squared Euclidean distance ||p - p_target||^2.
    # dist_sq: [B, 2, T]
    dist_sq = torch.sum(torch.square(diff), dim=-1)

    # --- 4. Find the nearest target with argmin/min logic. ---
    # For each hand, find the nearest body part distance.
    # min_dist_sq: [B, 2]
    min_dist_sq, _ = torch.min(dist_sq, dim=-1)

    # --- 5. Apply the exponential formula. ---
    # r = exp(-10 * dist^2)
    # Result is the reward for each hand.
    hand_rewards = torch.exp(-scale * min_dist_sq)
    
    # --- 6. Aggregation. ---
    # Use mean to encourage both hands to be close, or max to encourage at least one hand to be close.
    # For boxing, both hands are usually expected to stay in attack range, so mean is more robust.
    return hand_rewards.mean(dim=-1)  # [B]



def energy_saving_penalty(env: HumanoidCombatEnv, joint_names: List[str], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), distance_threshold: float =0.7, std: float = 0.15) -> torch.Tensor:
    """Energy-saving penalty that encourages efficient energy use."""
    ego_agent: Articulation = env.scene[asset_cfg.name]
    
    joint_acceleration = ego_agent.data.joint_acc[:, [ego_agent.joint_names.index(name) for name in joint_names]]

    opp_agent = env.get_opponent(asset_cfg.name)

    ego_torso_idx = ego_agent.body_names.index("torso_link")
    opp_torso_idx = opp_agent.body_names.index("torso_link")
    distance_vec = ego_agent.data.body_pos_w[:, ego_torso_idx] - opp_agent.data.body_pos_w[:, opp_torso_idx]
    distance_vec[:, 2] = 0.0 # ignore z axis
    distance = torch.norm(distance_vec, dim=-1) # N 
    # import pdb; pdb.set_trace()
    k_distance = 1 - torch.exp(-((distance-distance_threshold).clip(min=0.0))/(std**2))
    return torch.sum(torch.square(joint_acceleration), dim=-1) * k_distance

# 1208: SMPL OLYMPIC REWARDS:
def facing_reward(env: HumanoidCombatEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
           target_body_name: str = "torso_link", sigma: float = 0.5) -> torch.Tensor:
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_quat = ego_agent.data.root_quat_w
    opponent_target_idx = opponent_agent.body_names.index(target_body_name)
    opponent_target_pos = opponent_agent.data.body_pos_w[:, opponent_target_idx]

    tar_dir_3d = opponent_target_pos - ego_root_pos
    tar_dir_3d[:, 2] = 0.0
    tar_dir_3d = torch.nn.functional.normalize(tar_dir_3d, dim=-1)
    tar_dir_local = quat_apply_inverse(ego_root_quat, tar_dir_3d)
    rew = torch.exp(-(1-tar_dir_local[:,0])/sigma)
    return rew

def vel_reward(env: HumanoidCombatEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
               target_body_name: str = "torso_link", sigma: float = 0.25,
               tar_speed: float = 1.0) -> torch.Tensor:
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    ego_root_pos = ego_agent.data.root_pos_w
    ego_root_quat = ego_agent.data.root_quat_w
    ego_root_vel = ego_agent.data.root_lin_vel_w
    opponent_target_idx = opponent_agent.body_names.index(target_body_name)
    opponent_target_pos = opponent_agent.data.body_pos_w[:, opponent_target_idx]

    tar_dir_2d = opponent_target_pos[..., :2] - ego_root_pos[..., :2]
    tar_dir_2d = torch.nn.functional.normalize(tar_dir_2d, dim=-1)

    tar_dir_speed = torch.sum(ego_root_vel[..., :2] * tar_dir_2d, dim=-1)

    speed_mask = tar_dir_speed <= 0
    target_vel_err = tar_speed - tar_dir_speed
    target_vel_err = torch.clamp_min(target_vel_err, min=0.0)
    rew = torch.exp(-torch.square(target_vel_err)/sigma)
    rew[speed_mask] = 0.0
    return rew

def strike_reward(env: HumanoidCombatEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                    sensor_cfg_ego: SceneEntityCfg = SceneEntityCfg("contact_sensor"),
                    sensor_cfg_opponent: SceneEntityCfg = SceneEntityCfg("contact_sensor_opponent"),
                    target_body_weights: list[float] = [1.0, 1.0],
                    ) -> torch.Tensor:
    
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    contact_sensor_ego: ContactSensor = env.scene.sensors[sensor_cfg_ego.name]
    contact_sensor_opponent: ContactSensor = env.scene.sensors[sensor_cfg_opponent.name]
    net_contact_forces_ego = contact_sensor_ego.data.net_forces_w
    net_contact_forces_opponent = contact_sensor_opponent.data.net_forces_w


    target_ids = sensor_cfg_opponent.body_ids # target body ids
    strike_force = torch.norm(net_contact_forces_opponent[:, target_ids], dim=-1) - torch.norm(net_contact_forces_ego[:, target_ids], dim=-1)
    strike_force *= torch.tensor(target_body_weights, device=env.device).view(1, -1) # weight different body parts
    rew = torch.mean(strike_force, dim=-1)
    return rew

def hit_reward(env: HumanoidCombatEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                hit_body_names: list[str] = ["left_wrist_yaw_link", "right_wrist_yaw_link"],
                target_body_names: list[str] = ["torso_link"],
                sigma: float = 1.0) -> torch.Tensor:
    """
    hand-target-dis
    """
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    
    ego_body_ids = [ego_agent.body_names.index(name) for name in hit_body_names]
    target_body_ids = [opponent_agent.body_names.index(name) for name in target_body_names]
    ego_wrist_pos = ego_agent.data.body_pos_w[:, ego_body_ids]  # [B, 2, 3]
    opponent_target_pos = opponent_agent.data.body_pos_w[:, target_body_ids]  # [B, T, 3]

    hit_dist = ego_wrist_pos.unsqueeze(2) - opponent_target_pos.unsqueeze(1)  # [B, 2, T, 3]
    hit_dist = torch.norm(hit_dist, dim=-1).reshape(hit_dist.shape[0], -1)  # [B, 2*T]
    rew = torch.exp(-torch.mean(hit_dist, dim=-1) / sigma)
    return rew



def active_hit_shaping_reward(
    env: HumanoidCombatEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    hit_body_names: list[str] = ["left_wrist_yaw_link", "right_wrist_yaw_link"],
    target_body_names: list[str] = ["torso_link"],
    sigma: float = 1.0,
    vel_threshold: float = 0.8,
    gate_temperature: float = 10.0,
) -> torch.Tensor:
    """Distance shaping gated by *self* punching speed towards the opponent.

    Motivation:
    In self-play, if the opponent actively approaches, a pure distance-based reward can
    become "free reward" for the learner even without taking meaningful actions. This
    function prevents that by requiring the agent's wrists to move towards the opponent
    target(s) with sufficient relative speed (w.r.t. the agent torso).

    Returns:
        reward: [B] in [0, 1] approximately.
    """
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    torso_idx = ego_agent.body_names.index("torso_link")
    ego_torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]  # [B, 3]

    ego_body_ids = [ego_agent.body_names.index(name) for name in hit_body_names]
    target_body_ids = [opponent_agent.body_names.index(name) for name in target_body_names]

    wrist_pos = ego_agent.data.body_pos_w[:, ego_body_ids, :3]  # [B, H, 3]
    wrist_vel = ego_agent.data.body_vel_w[:, ego_body_ids, :3]  # [B, H, 3]


    targets_pos = opponent_agent.data.body_pos_w[:, target_body_ids, :3]  # [B, T, 3]

    # Vector from wrist -> target
    diff = targets_pos.unsqueeze(1) - wrist_pos.unsqueeze(2)  # [B, H, T, 3]
    dist = torch.norm(diff, dim=-1)  # [B, H, T]
    min_dist = torch.min(dist, dim=-1)[0]  # [B, H]

    dir_norm = diff / (torch.norm(diff, dim=-1, keepdim=True) + 1e-6)  # [B, H, T, 3]
    # Project wrist relative velocity onto directions towards targets
    proj_speed = torch.sum(wrist_vel.unsqueeze(2) * dir_norm, dim=-1)  # [B, H, T]
    best_proj_speed = torch.max(proj_speed, dim=-1)[0]  # [B, H]

    # Smooth gate: ~0 when speed below threshold, ~1 when above.
    gate = torch.sigmoid((best_proj_speed - vel_threshold) * gate_temperature)  # [B, H]

    # Distance shaping (per hand), gated by active punching motion.
    hand_reward = torch.exp(-min_dist / sigma) * gate  # [B, H]
    return hand_reward.mean(dim=-1)

def terminate_reward(env: HumanoidCombatEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), minimum_height: float =0.4) -> torch.Tensor:
    # Based on height:

    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)#

    ego_fallen = ego_agent.data.root_pos_w[:, 2] < minimum_height
    opponent_fallen = opponent_agent.data.root_pos_w[:, 2] < minimum_height
    rew = opponent_fallen.float() - ego_fallen.float()
    return rew

def approach_reward(env: HumanoidCombatEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                    target_distance: float = 0.8, far_distance: float = 1.5, 
                    std: float = 0.3) -> torch.Tensor:
    """
    Approach reward that encourages the robot to move toward the opponent first.
    It gives higher reward at long range and lowers reward once the target distance is reached.
    
    Args:
        target_distance: Target distance after which reward starts decreasing.
        far_distance: Long-range threshold above which high reward is given.
        std: Standard deviation of reward decay.
    """
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    
    torso_idx = ego_agent.body_names.index("torso_link")
    ego_torso_pos = ego_agent.data.body_pos_w[:, torso_idx]
    opp_torso_pos = opponent_agent.data.body_pos_w[:, torso_idx]
    
    # Compute XY-plane distance.
    distance_vec = ego_torso_pos - opp_torso_pos
    distance_vec[:, 2] = 0.0  # Ignore height.
    distance = torch.norm(distance_vec, dim=-1)
    
    # Give high reward at long range to encourage approaching.
    # Use a piecewise function: high reward if distance > far_distance, low reward if distance < target_distance.
    far_mask = distance > far_distance
    close_mask = distance < target_distance
    
    # Long-range reward: encourage approaching.
    far_reward = torch.exp(-(distance - far_distance) / std)
    
    # Close-range reward: already close enough, so lower reward.
    close_reward = torch.exp(-(target_distance - distance) / std) * 0.3
    
    # Mid-range reward: near the target distance.
    mid_reward = torch.ones_like(distance) * 0.5
    
    # Combine rewards.
    reward = torch.where(
        far_mask,
        far_reward,
        torch.where(close_mask, close_reward, mid_reward)
    )
    
    return reward

def distance_gated_hit_reward(env: HumanoidCombatEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                               hit_body_names: list[str] = ["left_wrist_yaw_link", "right_wrist_yaw_link"],
                               target_body_names: list[str] = ["torso_link"],
                               sigma: float = 1.0,
                               punch_distance_threshold: float = 0.9) -> torch.Tensor:
    """
    Distance-gated hit reward: only give hit reward when close enough.
    This avoids starting punches from long range.
    
    Args:
        punch_distance_threshold: Hit reward starts only within this distance.
    """
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    
    # Compute torso distance.
    torso_idx = ego_agent.body_names.index("torso_link")
    ego_torso_pos = ego_agent.data.body_pos_w[:, torso_idx]
    opp_torso_pos = opponent_agent.data.body_pos_w[:, torso_idx]
    distance_vec = ego_torso_pos - opp_torso_pos
    distance_vec[:, 2] = 0.0
    torso_distance = torch.norm(distance_vec, dim=-1)
    
    # Compute the raw hit reward.
    ego_body_ids = [ego_agent.body_names.index(name) for name in hit_body_names]
    target_body_ids = [opponent_agent.body_names.index(name) for name in target_body_names]
    ego_wrist_pos = ego_agent.data.body_pos_w[:, ego_body_ids]  # [B, 2, 3]
    opponent_target_pos = opponent_agent.data.body_pos_w[:, target_body_ids]  # [B, T, 3]

    hit_dist = ego_wrist_pos.unsqueeze(2) - opponent_target_pos.unsqueeze(1)  # [B, 2, T, 3]
    hit_dist = torch.norm(hit_dist, dim=-1).reshape(hit_dist.shape[0], -1)  # [B, 2*T]
    base_reward = torch.exp(-torch.mean(hit_dist, dim=-1) / sigma)
    
    # Distance gate: give reward only when close enough.
    # Use a sigmoid for a smooth transition.
    distance_factor = torch.sigmoid((punch_distance_threshold - torso_distance) * 10.0)
    gated_reward = base_reward * distance_factor
    
    return gated_reward

def distance_gated_offensive_hit_reward_punch(env, sensor_cfg1: SceneEntityCfg, sensor_cfg2: SceneEntityCfg, 
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), 
               threshold: float = 1.0, 
               vel_threshold: float = 1.0,
               relative_by_ego: bool = True,
               punch_distance_threshold: float = 0.9) -> torch.Tensor:
    """
    Distance-gated hit reward: only give hit reward when close enough.
    This avoids starting punches from long range.
    """
    # Compute raw hit reward.
    base_reward = offensive_hit_reward_punch(
        env, sensor_cfg1, sensor_cfg2, asset_cfg, threshold, vel_threshold, relative_by_ego
    )
    
    # Compute torso distance.
    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)
    torso_idx = ego_agent.body_names.index("torso_link")
    ego_torso_pos = ego_agent.data.body_pos_w[:, torso_idx]
    opp_torso_pos = opponent_agent.data.body_pos_w[:, torso_idx]
    distance_vec = ego_torso_pos - opp_torso_pos
    distance_vec[:, 2] = 0.0
    torso_distance = torch.norm(distance_vec, dim=-1)
    
    # Distance gate: give reward only when close enough.
    # Use a sigmoid for a smooth transition.
    distance_factor = torch.sigmoid((punch_distance_threshold - torso_distance) * 10.0)
    gated_reward = base_reward * distance_factor
    
    return gated_reward


def complete_punch_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_steps: int = 40,
    v_start_thresh: float = 0.75,
    base_reward: float = 1.0,
    retract_ratio: float = 0.3,
    dist_rescale: bool = True,
    min_dist: float = 0.5,
    max_dist: float = 1.0,
    scale: float = 0.04,
    penalty_shift: float = 1.01,
    # return_debug: bool = False,
# ) -> torch.Tensor | tuple[torch.Tensor, dict]:
) -> torch.Tensor:
    """Sparse reward for completing a fast out-and-back punch (velocity-based).

    This version implements a speed-window definition (per hand) on the XY plane:

    - We compute XY radial velocity relative to torso:
      ``v_r_xy = dot((v_wrist_xy - v_torso_xy), r_hat_xy)``.
      Positive means moving away from torso (punching out), negative means
      moving towards torso (retracting).

    - Start: ``v_r_xy > v_start_thresh``.
    - During the same time window (<= ``max_steps`` after start), track
      ``max_pos_speed = max(v_r_xy)``.
    - Complete: first time we see retracting strong enough:
      ``(-v_r_xy) >= retract_ratio * max_pos_speed``.

    Reward is emitted once at completion step and then the hand state resets.

    Notes:
    - ``guard_radius`` and ``min_extension`` are kept for backwards
      compatibility and debugging plots, but are not used in the completion
      condition in this speed-based definition.
    """

    device = env.device
    num_envs = env.num_envs

    ego_agent: Articulation = env.scene[asset_cfg.name]

    torso_idx = ego_agent.body_names.index("torso_link")
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")

    torso_pos = ego_agent.data.body_pos_w[:, torso_idx, :3]
    torso_vel = ego_agent.data.body_vel_w[:, torso_idx, :3]
    if dist_rescale:
        distance_pen = distance_penalty(env, asset_cfg=asset_cfg, min_dist=min_dist, max_dist=max_dist, scale=scale) + penalty_shift

    l_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]
    l_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :3]
    r_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :3]
    r_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :3]

    # Radial vectors (XY plane)
    l_vec = l_pos - torso_pos
    r_vec = r_pos - torso_pos
    l_vec_xy = l_vec[:, :2]
    r_vec_xy = r_vec[:, :2]

    # Unit radial directions (XY)
    l_dir_xy = l_vec_xy / (torch.norm(l_vec_xy, dim=-1, keepdim=True) + 1e-6)
    r_dir_xy = r_vec_xy / (torch.norm(r_vec_xy, dim=-1, keepdim=True) + 1e-6)

    # Radial velocity relative to torso on XY plane (remove body translation)
    l_rel_vel = l_vel - torso_vel
    r_rel_vel = r_vel - torso_vel
    l_rel_vel_xy = l_rel_vel[:, :2]
    r_rel_vel_xy = r_rel_vel[:, :2]
    l_radial_vel = torch.sum(l_rel_vel_xy * l_dir_xy, dim=-1)
    r_radial_vel = torch.sum(r_rel_vel_xy * r_dir_xy, dim=-1)

    # Allocate / retrieve state buffers: phase (0 idle, 1 active),
    # steps since start, and maximal positive radial speed so far.
    # Be robust to partial/hot-reload state where some attrs exist but others don't.
    needs_init_phase = (
        (not hasattr(env, "_complete_punch_phase"))
        or (getattr(env, "_complete_punch_phase").shape[0] != num_envs)
        or (getattr(env, "_complete_punch_phase").shape[1] != 2)
    )
    if needs_init_phase:
        env._complete_punch_phase = torch.zeros(num_envs, 2, device=device, dtype=torch.long)

    needs_init_steps = (
        (not hasattr(env, "_complete_punch_steps"))
        or (getattr(env, "_complete_punch_steps").shape[0] != num_envs)
        or (getattr(env, "_complete_punch_steps").shape[1] != 2)
    )
    if needs_init_steps:
        env._complete_punch_steps = torch.zeros(num_envs, 2, device=device, dtype=torch.long)

    needs_init_max_pos = (
        (not hasattr(env, "_complete_punch_max_pos_speed"))
        or (getattr(env, "_complete_punch_max_pos_speed").shape[0] != num_envs)
        or (getattr(env, "_complete_punch_max_pos_speed").shape[1] != 2)
    )
    if needs_init_max_pos:
        env._complete_punch_max_pos_speed = torch.zeros(num_envs, 2, device=device)

    phase = env._complete_punch_phase  # [num_envs, 2]
    steps = env._complete_punch_steps  # [num_envs, 2]
    max_pos_speed = env._complete_punch_max_pos_speed  # [num_envs, 2]

    # Helper to process one hand (index 0: left, 1: right)
    def _process_hand(radial_vel: torch.Tensor, hand_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hand_phase = phase[:, hand_idx]
        hand_steps = steps[:, hand_idx]
        hand_max_pos = max_pos_speed[:, hand_idx]

        # Start: outward speed above threshold.
        start_mask = (hand_phase == 0) & (radial_vel > v_start_thresh)
        if start_mask.any():
            hand_phase[start_mask] = 1
            hand_steps[start_mask] = 0
            hand_max_pos[start_mask] = radial_vel[start_mask]

        # Update active punches.
        active_mask = hand_phase == 1
        if active_mask.any():
            hand_steps[active_mask] += 1
            # Track maximal positive speed during the window.
            hand_max_pos[active_mask] = torch.maximum(hand_max_pos[active_mask], radial_vel[active_mask])

        # Completion: strong enough retract (negative radial speed)
        # within the same time window.
        success_mask = (
            active_mask
            & (radial_vel < 0.0)
            & ((-radial_vel) >= retract_ratio * hand_max_pos)
            & (hand_steps <= max_steps)
        )

        reward = torch.zeros_like(radial_vel)
        if success_mask.any():
            reward[success_mask] = base_reward

        # Timeouts: active too long without completion.
        timeout_mask = active_mask & (hand_steps > max_steps)

        # Reset state for finished (success or timeout) punches.
        reset_mask = success_mask | timeout_mask
        if reset_mask.any():
            hand_phase[reset_mask] = 0
            hand_steps[reset_mask] = 0
            hand_max_pos[reset_mask] = 0.0

        # Write back to global tensors.
        phase[:, hand_idx] = hand_phase
        steps[:, hand_idx] = hand_steps
        max_pos_speed[:, hand_idx] = hand_max_pos
        return reward, start_mask, success_mask

    reward_l, l_start, l_complete = _process_hand(l_radial_vel, hand_idx=0)
    reward_r, r_start, r_complete = _process_hand(r_radial_vel, hand_idx=1)

    total_reward = reward_l + reward_r

    # if not return_debug:
    return total_reward * distance_pen if dist_rescale else total_reward

    # Quantities below are only needed for visualization / debugging.
    l_dist = torch.norm(l_vec_xy, dim=-1)
    r_dist = torch.norm(r_vec_xy, dim=-1)

    debug_info = {
        "l_pos_xy": l_pos[:, :2],
        "r_pos_xy": r_pos[:, :2],
        "l_vel_xy": l_rel_vel[:, :2],
        "r_vel_xy": r_rel_vel[:, :2],
        "l_radial_vel": l_radial_vel,
        "r_radial_vel": r_radial_vel,
        "l_dist": l_dist,
        "r_dist": r_dist,
        "l_start": l_start,
        "r_start": r_start,
        "l_complete": l_complete,
        "r_complete": r_complete,
    }

    return total_reward, debug_info

def foot_slip_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Penalize foot planar (xy) slip when in contact with the ground"""
    asset = env.scene[asset_cfg.name]
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # check if contact force is above threshold
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    foot_planar_velocity = torch.linalg.norm(asset.data.body_lin_vel_w[:, sensor_cfg.body_ids, :2], dim=2)

    reward = is_contact * foot_planar_velocity
    return torch.sum(reward, dim=1)

def foot_lift_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, 
    contact_threshold: float = 0.5, min_height: float = 0.02, max_height: float = 0.3
) -> torch.Tensor:
    """
    Reward lifting feet off the ground to encourage proper stepping.
    This helps prevent feet from dragging/sliding on the ground.
    
    Args:
        contact_threshold: Force threshold below which foot is considered lifted
        min_height: Minimum height above ground to get reward (meters)
        max_height: Height at which reward saturates (meters)
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # Check if foot is in contact with ground
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # For each foot, check if contact force is below threshold (foot is lifted)
    # Shape: [B, num_feet] - True if foot is in contact
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > contact_threshold
    is_lifted = ~is_contact  # Foot is lifted when NOT in contact
    
    # Get foot positions (z coordinate is height above ground, assuming ground at z=0)
    foot_positions = asset.data.body_pos_w[:, sensor_cfg.body_ids, :]  # [B, num_feet, 3]
    foot_heights = foot_positions[:, :, 2]  # [B, num_feet]
    
    # Reward based on height when foot is lifted
    # Normalize height to [0, 1] range between min_height and max_height
    # Height below min_height gives 0 reward, height at max_height gives 1.0 reward
    height_above_min = torch.clamp(foot_heights - min_height, min=0.0)
    normalized_heights = torch.clamp(
        height_above_min / (max_height - min_height + 1e-6), 
        min=0.0, max=1.0
    )
    
    # Only give reward when foot is lifted AND above min_height
    # This encourages lifting feet properly instead of dragging them
    height_reward = is_lifted.float() * normalized_heights
    
    # Sum rewards across all feet (both left and right ankle)
    return torch.sum(height_reward, dim=1)


def complete_punch_classify_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg_opp: SceneEntityCfg,
    sensor_cfg_ego: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    head_height_threshold: float = 0.4,
    upward_punch_threshold: float = 0.3,
    force_threshold: float = 1.0,
    contact_dt: float = 0.1,
    reward_weight_decay_coeff: float = 0.5,
    head_weight: float = 2,
    body_weight: float = 1, 
):
    breakpoint()
    contact_sensor_torso_opp: ContactSensor = env.scene.sensors[sensor_cfg_opp.name]

    contact_forces_opp: torch.Tensor = contact_sensor_torso_opp.data.force_matrix_w[:, 0, :, :] # B x N x 3 # N is the number of the links HERE N = 2 For Left Right Wrist

    ego_agent: Articulation = env.scene[asset_cfg.name]
    opponent_agent: Articulation = env.get_opponent(asset_cfg.name)

    # Left and Right Wrist Indices
    l_wrist_idx = ego_agent.body_names.index("left_wrist_yaw_link")
    r_wrist_idx = ego_agent.body_names.index("right_wrist_yaw_link")

    l_wrist_pos = ego_agent.data.body_pos_w[:, l_wrist_idx, :3]
    r_wrist_pos = ego_agent.data.body_pos_w[:, r_wrist_idx, :3]

    opp_torso_pos = opponent_agent.data.body_pos_w[:, opponent_agent.body_names.index("torso_link"), :3]
    opp_torso_quat = opponent_agent.data.body_quat_w[:, opponent_agent.body_names.index("torso_link"), :4]

    # For Left Wrist
    force_opp_from_ego_l_wrist = contact_forces_opp[:, 0, :] # B x 3
    force_opp_from_ego_r_wrist = contact_forces_opp[:, 1, :] # B x 3

    is_contact_l = (torch.norm(force_opp_from_ego_l_wrist, dim=-1) > force_threshold)
    is_contact_r = (torch.norm(force_opp_from_ego_r_wrist, dim=-1) > force_threshold)

    # Classification of Punch: 
    # According to the position of contact point at opponent torso: head part/body part
    vec_torso_l_wrist = l_wrist_pos - opp_torso_pos
    vec_torso_r_wrist = r_wrist_pos - opp_torso_pos
    # import pdb; pdb.set_trace()
    vec_torso_l_wrist_local = quat_apply_inverse(opp_torso_quat, vec_torso_l_wrist)
    vec_torso_r_wrist_local = quat_apply_inverse(opp_torso_quat, vec_torso_r_wrist)
    
    # Head part: z > 0.2 in local frame
    head_contact_l = (vec_torso_l_wrist_local[:, 2] > head_height_threshold)
    body_contact_l = (vec_torso_l_wrist_local[:, 2] <= head_height_threshold)

    head_contact_r = (vec_torso_r_wrist_local[:, 2] > head_height_threshold)
    body_contact_r = (vec_torso_r_wrist_local[:, 2] <= head_height_threshold)
    # Classification of Punch:
    # According to the velocity dirction of the wrist at contact time: upward/other punch
    # Project the wrist velocity onto the local z axis of opponent torso
    l_wrist_vel = ego_agent.data.body_vel_w[:, l_wrist_idx, :3]
    r_wrist_vel = ego_agent.data.body_vel_w[:, r_wrist_idx, :3]

    opp_torso_z_axis = quat_apply(opp_torso_quat, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, -1)) # B x 3
    opp_torso_z_axis = opp_torso_z_axis / (torch.norm(opp_torso_z_axis, dim=-1, keepdim=True) + 1e-6)
    proj_l_wrist_vel = torch.sum(l_wrist_vel * opp_torso_z_axis, dim=-1)
    proj_r_wrist_vel = torch.sum(r_wrist_vel * opp_torso_z_axis, dim=-1)

    upward_contact_l = (proj_l_wrist_vel > upward_punch_threshold)
    other_contact_l = (proj_l_wrist_vel <= upward_punch_threshold)
    upward_contact_r = (proj_r_wrist_vel > upward_punch_threshold)
    other_contact_r = (proj_r_wrist_vel <= upward_punch_threshold)

    ego_contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg_ego.name]
    is_first_contact = ego_contact_sensor.compute_first_contact(dt = contact_dt)
    is_first_contact_l = is_first_contact[:, l_wrist_idx]
    is_first_contact_r = is_first_contact[:, r_wrist_idx]

    # Counting Number of Punch Types
    env.classify_punch_counts[asset_cfg.name]["left_upward_head"] += is_contact_l & head_contact_l & upward_contact_l & is_first_contact_l
    env.classify_punch_counts[asset_cfg.name]["left_upward_body"] += is_contact_l & body_contact_l & upward_contact_l & is_first_contact_l
    env.classify_punch_counts[asset_cfg.name]["left_other_head"] += is_contact_l & head_contact_l & other_contact_l & is_first_contact_l
    env.classify_punch_counts[asset_cfg.name]["left_other_body"] += is_contact_l & body_contact_l & other_contact_l & is_first_contact_l  
    env.classify_punch_counts[asset_cfg.name]["right_upward_head"] += is_contact_r & head_contact_r & upward_contact_r & is_first_contact_r
    env.classify_punch_counts[asset_cfg.name]["right_upward_body"] += is_contact_r & body_contact_r & upward_contact_r & is_first_contact_r
    env.classify_punch_counts[asset_cfg.name]["right_other_head"] += is_contact_r & head_contact_r & other_contact_r & is_first_contact_r
    env.classify_punch_counts[asset_cfg.name]["right_other_body"] += is_contact_r & body_contact_r & other_contact_r & is_first_contact_r

    rew_left_upward_head = head_weight * reward_weight_decay_coeff ** (env.classify_punch_counts[asset_cfg.name]["left_upward_head"] - 1) * (is_contact_l & head_contact_l & upward_contact_l).float() * force_opp_from_ego_l_wrist.norm(dim=-1)
    rew_left_upward_body = body_weight * reward_weight_decay_coeff ** (env.classify_punch_counts[asset_cfg.name]["left_upward_body"] - 1) * (is_contact_l & body_contact_l & upward_contact_l).float() * force_opp_from_ego_l_wrist.norm(dim=-1)
    rew_left_other_head = head_weight * reward_weight_decay_coeff ** (env.classify_punch_counts[asset_cfg.name]["left_other_head"] - 1) * (is_contact_l & head_contact_l & other_contact_l).float() * force_opp_from_ego_l_wrist.norm(dim=-1)
    rew_left_other_body = body_weight * reward_weight_decay_coeff ** (env.classify_punch_counts[asset_cfg.name]["left_other_body"] - 1) * (is_contact_l & body_contact_l & other_contact_l).float() * force_opp_from_ego_l_wrist.norm(dim=-1)
    rew_right_upward_head = head_weight * reward_weight_decay_coeff ** (env.classify_punch_counts[asset_cfg.name]["right_upward_head"] - 1) * (is_contact_r & head_contact_r & upward_contact_r).float() * force_opp_from_ego_r_wrist.norm(dim=-1)
    rew_right_upward_body = body_weight * reward_weight_decay_coeff ** (env.classify_punch_counts[asset_cfg.name]["right_upward_body"] - 1) * (is_contact_r & body_contact_r & upward_contact_r).float() * force_opp_from_ego_r_wrist.norm(dim=-1)
    rew_right_other_head = head_weight * reward_weight_decay_coeff ** (env.classify_punch_counts[asset_cfg.name]["right_other_head"] - 1) * (is_contact_r & head_contact_r & other_contact_r).float() * force_opp_from_ego_r_wrist.norm(dim=-1)
    rew_right_other_body = body_weight * reward_weight_decay_coeff ** (env.classify_punch_counts[asset_cfg.name]["right_other_body"] - 1) * (is_contact_r & body_contact_r & other_contact_r).float() * force_opp_from_ego_r_wrist.norm(dim=-1)

    total_rew = rew_left_upward_head + rew_left_upward_body + rew_left_other_head + rew_left_other_body + \
                rew_right_upward_head + rew_right_upward_body + rew_right_other_head + rew_right_other_body

    return total_rew
