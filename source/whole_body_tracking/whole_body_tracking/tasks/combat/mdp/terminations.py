from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers.command_manager import CommandTerm
    from whole_body_tracking.tasks.combat.combat_env import HumanoidCombatEnv

def time_termination(env: HumanoidCombatEnv, threshold: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """
    Terminate when the distance (of torso) between ego and opp is below a threshold for a certain duration.
    """
    # extract the used quantities (to enable type-hinting)
    time_out_buf = env.continuous_time_buffers[asset_cfg.name]
    timeout = time_out_buf >= threshold
    return timeout