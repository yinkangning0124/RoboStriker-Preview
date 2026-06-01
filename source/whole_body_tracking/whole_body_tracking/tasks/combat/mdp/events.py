from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from whole_body_tracking.tasks.combat.combat_env import HumanoidCombatEnv

def reset_punch_counts(
    env: HumanoidCombatEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """
    Reset the punch counts, for all agents.
    """
    
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device)
    for s1 in ["left", "right"]:
        for s2 in ["upward", "other"]:
            for s3 in ["head", "body"]:
                key = f"{s1}_{s2}_{s3}"
                env.classify_punch_counts[asset_cfg.name][key][env_ids] = 0
                
def randomize_joint_default_pos(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """
    Randomize the joint default positions which may be different from URDF due to calibration errors.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # save nominal value for export
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos
        # update the offset in action since it is not updated automatically
        env.action_managers[asset_cfg.name].get_term("joint_pos")._offset[env_ids, joint_ids] = pos


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """Randomize the center of mass (CoM) of rigid bodies by adding a random value sampled from the given ranges.

    .. note::
        This function uses CPU tensors to assign the CoM. It is recommended to use this function
        only during the initialization of the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # sample random CoM values
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu").unsqueeze(1)

    # get the current com of the bodies (num_assets, num_bodies)
    coms = asset.root_physx_view.get_coms().clone()

    # Randomize the com in range
    coms[:, body_ids, :3] += rand_samples

    # Set the new coms
    asset.root_physx_view.set_coms(coms, env_ids)

def maintain_contact(
    env: HumanoidCombatEnv,
    env_ids: torch.Tensor | None,
    sensor_cfg1: SceneEntityCfg, sensor_cfg2: SceneEntityCfg, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
    check_time_interval: float = 0.5,
) -> None:
    """
    Terminate when the contact sensor of the agent maintains contact for a certain duration.
    """
    
    contact_sensor_ego: ContactSensor = env.scene.sensors[sensor_cfg1.name]
    contact_sensor_opponent: ContactSensor = env.scene.sensors[sensor_cfg2.name]
    
    net_contact_forces_ego = contact_sensor_ego.data.net_forces_w_history
    net_contact_forces_opponent = contact_sensor_opponent.data.net_forces_w_history

    is_opp_torso_hit = torch.max(torch.norm(net_contact_forces_opponent[:, :, sensor_cfg2.body_ids[0]], dim=-1), dim=1)[0] > threshold
    is_ego_rwrist_hit = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg1.body_ids[1]], dim=-1), dim=1)[0] > threshold
    is_ego_lwrist_hit = torch.max(torch.norm(net_contact_forces_ego[:, :, sensor_cfg1.body_ids[0]], dim=-1), dim=1)[0] > threshold
    
    is_contact = is_opp_torso_hit & (is_ego_rwrist_hit | is_ego_lwrist_hit)
    # update buffer
    # import pdb; pdb.set_trace()
    # print(sensor_cfg1.name, sensor_cfg2.name, "CONTACT: ", is_contact)
    env.continuous_time_buffers[asset_cfg.name][is_contact] += check_time_interval
    env.continuous_time_buffers[asset_cfg.name] [~is_contact] = 0.0


def reset_contact_time_buffer(
    env: HumanoidCombatEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """
    Reset the contact time buffer, for all agents.
    """
    
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device)
    env.continuous_time_buffers[asset_cfg.name][env_ids] = 0.0
    opp = env.get_opponent_id(asset_cfg.name)
    env.continuous_time_buffers[opp][env_ids] = 0.0
# def custom_randomize_rigid_body_material()
