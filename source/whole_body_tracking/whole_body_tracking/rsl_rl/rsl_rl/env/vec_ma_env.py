from typing import Dict

import gymnasium as gym
import torch

from rsl_rl.env import VecEnv

from whole_body_tracking.envs import mix_marl_env


class RslVecMAEnvWrapper(VecEnv):

    def __init__(self, env: mix_marl_env.MixMarlEnv, clip_actions: float | None = None):
        # check that input is valid
        if not isinstance(env.unwrapped, mix_marl_env.MixMarlEnv):
            raise ValueError(
                "The environment must be inherited from ManagerBasedRLEnv or DirectRLEnv. Environment type:"
                f" {type(env.unwrapped)}"
            )

        # initialize the wrapper
        self.env = env
        self.possible_agents = self.unwrapped.possible_agents
        self.clip_actions = clip_actions

        # store information required by wrapper
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length
        self.has_critic: bool = False

        # obtain dimensions of the environment
        if hasattr(self.unwrapped, "action_managers"):
            self.num_actions = {agent: manager.total_action_dim for agent, manager in self.unwrapped.action_managers.items()}
        else:
            self.num_actions = self.unwrapped.cfg.num_actions

        if hasattr(self.unwrapped, "observation_managers"):
            self.num_obs = {agent: manager.group_obs_dim['task_policy'][0] for agent, manager in self.unwrapped.observation_managers.items()}
        else:
            self.num_obs = self.unwrapped.cfg.num_observations
        
        # -- privileged observations
        any_agent = self.possible_agents[0]
        if (
            hasattr(self.unwrapped, "observation_managers")
            and "critic" in self.unwrapped.observation_managers[any_agent].group_obs_dim
        ):
            self.has_critic = True
            self.num_privileged_obs = {agent: manager.group_obs_dim['critic'][0] for agent, manager in self.unwrapped.observation_managers.items()}
        elif self.unwrapped.state_manager is not None and "critic" in self.unwrapped.observation_managers[any_agent].group_obs_dim:
            raise NotImplementedError
        else:
            self.num_privileged_obs = 0

        # modify the action space to the clip range
        self._modify_action_space()

        # reset at the start since the RSL-RL runner does not call reset
        self.env.reset()

    def __str__(self):
        """Returns the wrapper name and the :attr:`env` representation string."""
        return f"<{type(self).__name__}{self.env}>"

    def __repr__(self):
        """Returns the string representation of the wrapper."""
        return str(self)
    
    """
    Properties -- Gym.Wrapper
    """

    @property
    def cfg(self) -> object:
        """Returns the configuration class instance of the environment."""
        return self.unwrapped.cfg

    @property
    def render_mode(self) -> str | None:
        """Returns the :attr:`Env` :attr:`render_mode`."""
        return self.env.render_mode

    @property
    def observation_space(self) -> Dict[any, gym.Space]:
        """Returns the :attr:`Env` :attr:`observation_space`."""
        return self.unwrapped.observation_spaces
    
    @property
    def action_space(self) -> Dict[any, gym.Space]:
        """Returns the :attr:`Env` :attr:`action_space`."""
        return self.unwrapped.action_spaces
    
    @classmethod
    def class_name(cls) -> str:
        """Returns the class name of the wrapper."""
        return cls.__name__

    @property
    def unwrapped(self) -> mix_marl_env.MixMarlEnv:
        """Returns the base environment of the wrapper.

        This will be the bare :class:`gymnasium.Env` environment, underneath all layers of wrappers.
        """
        return self.env.unwrapped
    
    """
    Properties
    """

    def get_observations(self) -> tuple[Dict[object, torch.Tensor], dict]:
        """Returns the current observations of the environment."""
        extras = {}
        agent_obs = {agent: manager.compute() for agent, manager in self.unwrapped.observation_managers.items()}
        extras["observations"] = agent_obs
        recompute_obs = {}
        recompute_obs['policy'] = {agent: obs['task_policy'] for agent, obs in agent_obs.items()}
        if self.has_critic:
            recompute_obs['critic'] = {agent: obs['critic'] for agent, obs in agent_obs.items()}
        return recompute_obs['policy'], extras

    @property
    def episode_length_buf(self) -> torch.Tensor:
        """The episode length buffer."""
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        """Set the episode length buffer.

        Note:
            This is needed to perform random initialization of episode lengths in RSL-RL.
        """
        self.unwrapped.episode_length_buf = value

    """
    Operations - MDP
    """

    def seed(self, seed: int = -1) -> int:  # noqa: D102
        return self.unwrapped.seed(seed)

    def reset(self) -> tuple[torch.Tensor, dict]:  # noqa: D102
        # reset the environment
        obs_dict, _ = self.env.reset()
        extras = {}
        extras["observations"] = obs_dict
        # return observations
        recompute_obs = {}
        recompute_obs['policy'] = {agent: obs['task_policy'] for agent, obs in obs_dict.items()}
        if self.has_critic:
            recompute_obs['critic'] = {agent: obs['critic'] for agent, obs in obs_dict.items()}
        return recompute_obs['policy'], extras

    def step(self, actions: torch.Tensor) -> tuple[Dict[object, torch.Tensor], Dict[object, torch.Tensor], torch.Tensor, dict]:
        # clip actions
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        # record step information
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        # compute dones for compatibility with RSL-RL
        dones = {agent: (terminated[agent] | truncated[agent]).to(dtype=torch.long) for agent in self.possible_agents}
        dones = sum(dones.values()) > 0
        # move extra observations to the extras dict
        recompute_obs = {}
        recompute_obs['policy'] = {agent: obs["task_policy"] for agent, obs in obs_dict.items()}
        if self.has_critic:
            recompute_obs['critic'] = {agent: obs['critic'] for agent, obs in obs_dict.items()}
        extras["observations"] = obs_dict
        # move time out information to the extras dict
        # this is only needed for infinite horizon tasks
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated

        # return the step information
        return recompute_obs['policy'], rew, dones, extras

    def close(self):  # noqa: D102
        return self.env.close()

    """
    Helper functions
    """

    def _modify_action_space(self):
        """Modifies the action space to the clip range."""
        if self.clip_actions is None:
            return

        # modify the action space to the clip range
        # note: this is only possible for the box action space. we need to change it in the future for other action spaces.
        self.env.unwrapped.single_action_spaces = {agent: gym.spaces.Box(
            low=-self.clip_actions, high=self.clip_actions, shape=(num_actions,)) for agent, num_actions in self.num_actions.items()}
        self.env.unwrapped.action_spaces = {agent: gym.vector.utils.batch_space(
            space, self.num_envs
        ) for agent, space in self.env.unwrapped.single_action_spaces.items()} 
