from typing import Dict

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from isaaclab.envs.common import AgentID

from rsl_rl.env import RslVecMAEnvWrapper
from rsl_rl.algorithms import CTDE
from rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    ActorCriticMoe,
    EmpiricalNormalization,
    StudentTeacher,
    StudentTeacherRecurrent,
)



AVA_POLICY_CLS = ActorCritic | ActorCriticMoe | ActorCriticRecurrent | StudentTeacher | StudentTeacherRecurrent

@configclass
class RslRLMARLOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
    pass


class MARLOnPolicyRunner():

    def __init__(
        self, env: RslVecMAEnvWrapper, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve training type depending on the algorithm
        if self.alg_cfg["class_name"] == "PPO":
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] == "Distillation":
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")
        
        obs, extras = self.env.get_observations()
        num_obs = {agent: _obs.shape[1] for agent, _obs in obs.items()}

        if self.training_type == 'rl':
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None

        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        # resolve dimensions of privileged observations
        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs

        policy_class = eval(self.policy_cfg.pop("class_name"))
        
        policies: Dict[AgentID, AVA_POLICY_CLS] = {
            agent: policy_class(
                num_obs[agent],
                num_privileged_obs[agent],
                self.env.num_actions[agent],
                **self.policy_cfg).to(self.device) for agent in self.env.possible_agents
            }
        
        alg_class = eval(self.alg_cfg.pop("class_name"))
        self.alg: CTDE = alg_class(
            policies, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg
        )

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.privileged_obs_normalizer = EmpiricalNormalization(shape=[num_privileged_obs], until=1.0e8).to(
                self.device
            )
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

        # init storage and model
        self.alg.init_storage(
            self.training_type,
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_privileged_obs],
            [self.env.num_actions],
        )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    
