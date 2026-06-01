from typing import Dict

import torch

from isaaclab.assets import Articulation
from isaaclab.envs.common import AgentID, ActionType, EnvStepReturn

from whole_body_tracking.envs.mix_marl_env import MixMarlEnv
from .combat_env_cfg import EnvCfg


class HumanoidCombatEnv(MixMarlEnv):

    cfg: EnvCfg
    
    def get_opponent(self, agent_id: str) -> Articulation:
        return self.opponent[agent_id]
    def get_opponent_id(self, agent_id: str) -> str:
        idx = self.cfg.possible_agents.index(agent_id)
        opponent_id = self.cfg.possible_agents[1 - idx]
        return opponent_id
    
    def _setup_scene(self):
        # retrive robots and contact sensors here
        self.robots: Dict[AgentID, Articulation] = self.scene.articulations
        self.robot_contact_sensors = {agent: self.scene.sensors[f"contact_sensor_{agent}"] for agent in self.cfg.possible_agents}
        self.opponent: Dict[AgentID, Articulation] = {}
        self.continuous_time_buffers: Dict[AgentID, torch.Tensor] = {}
        self.classify_punch_counts: Dict[AgentID, Dict[str, torch.Tensor]] = {}

        for idx, agent in enumerate(self.cfg.possible_agents):
            opponent_id = self.cfg.possible_agents[1 - idx]
            self.opponent[agent] = self.robots[opponent_id]
            self.continuous_time_buffers[agent] = torch.zeros(self.num_envs, device=self.device)

            self.classify_punch_counts[agent] = {}
            for s1 in ["left", "right"]:
                for s2 in ["upward", "other"]:
                    for s3 in ["head", "body"]:
                        key = f"{s1}_{s2}_{s3}"
                        self.classify_punch_counts[agent][key] = torch.zeros(self.num_envs, device=self.device)