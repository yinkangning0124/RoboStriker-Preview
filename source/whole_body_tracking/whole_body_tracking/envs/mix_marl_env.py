from typing import Dict
from dataclasses import MISSING
import builtins
import inspect
import math
import torch
import omni.log
import gymnasium as gym
import numpy as np

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import ActionType, AgentID, EnvStepReturn, ObsType, StateType
from isaaclab.managers import ObservationManager, RewardManager, TerminationManager, ActionManager, CommandManager, EventManager
from isaaclab.envs.direct_marl_env import DirectMARLEnv, sample_space, DirectMARLEnvCfg
from isaaclab.sim.utils import attach_stage_to_usd_context, use_stage
from isaaclab.managers import EventManager
from isaaclab.assets import Articulation, RigidObject
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab.utils.noise import NoiseModel
from isaaclab.utils.timer import Timer
from .viewport_camera_controller import ViewportCameraController

from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)


default_joint_pos = [-0.312, -0.312, 0, 0, 0, 0, 0, 0, 0, 0.669, 0.669, 
                     0.2, 0.2, -0.363, -0.363, 0.2, -0.2, 0, 0, 0, 0, 0.6, 0.6,
                     0, 0, 0, 0, 0, 0]

pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        }

velocity_range = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}

joint_position_range=(-0.1, 0.1)

def dict_data_gym_space(spec):
    spaces = {}
    for k, v in spec.items():
        if isinstance(v, dict):
            spaces[k] = dict_data_gym_space(v)
        elif isinstance(v, torch.Tensor):
            spaces[k] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=v.shape)
    return gym.spaces.Dict(spaces)

    

class MixMarlEnvCfg(DirectMARLEnvCfg):

    observations: Dict[AgentID, object] = MISSING
    """Configuration for observation manager"""

    actions: Dict[AgentID, object] = MISSING
    """Configuration for action manager"""

    rewards: Dict[AgentID, object] = MISSING
    """Configuration for reward manager"""

    terminations: Dict[AgentID, object] = MISSING
    """Configuration for termination manager"""

    commands: Dict[AgentID, object] = MISSING
    
    event: Dict[AgentID, object] = MISSING

    reset_with_noise: bool = True

class MixMarlEnv(DirectMARLEnv):
    """MixMarlEnv is a mixture of direct and manager-based environment"""

    cfg: MixMarlEnvCfg

    def __init__(self, cfg, render_mode = None, **kwargs):
        self.robots: Dict[AgentID, object] = None
        self.robot_contact_sensors: Dict[AgentID, object] = None
        # ===========
        cfg.validate()
        # store inputs to class
        self.cfg = cfg
        # store the render mode
        self.render_mode = render_mode
        # initialize internal variables
        self._is_closed = False

        # set the seed for the environment
        if self.cfg.seed is not None:
            self.cfg.seed = self.seed(self.cfg.seed)
        else:
            omni.log.warn("Seed not set for the environment. The environment creation may not be deterministic.")

        # create a simulation context to control the simulator
        if SimulationContext.instance() is None:
            self.sim: SimulationContext = SimulationContext(self.cfg.sim)
        else:
            raise RuntimeError("Simulation context already exists. Cannot create a new one.")

        # make sure torch is running on the correct device
        if "cuda" in self.device:
            torch.cuda.set_device(self.device)

        # print useful information
        print("[INFO]: Base environment:")
        print(f"\tEnvironment device    : {self.device}")
        print(f"\tEnvironment seed      : {self.cfg.seed}")
        print(f"\tPhysics step-size     : {self.physics_dt}")
        print(f"\tRendering step-size   : {self.physics_dt * self.cfg.sim.render_interval}")
        print(f"\tEnvironment step-size : {self.step_dt}")

        if self.cfg.sim.render_interval < self.cfg.decimation:
            msg = (
                f"The render interval ({self.cfg.sim.render_interval}) is smaller than the decimation "
                f"({self.cfg.decimation}). Multiple render calls will happen for each environment step."
                "If this is not intended, set the render interval to be equal to the decimation."
            )
            omni.log.warn(msg)

        # generate scene
        with Timer("[INFO]: Time taken for scene creation", "scene_creation"):
            with use_stage(self.sim.get_initial_stage()):
                self.scene = InteractiveScene(self.cfg.scene)
                self._setup_scene()
                attach_stage_to_usd_context()
        print("[INFO]: Scene manager: ", self.scene)

        # set up camera viewport controller
        # viewport is not available in other rendering modes so the function will throw a warning
        # FIXME: This needs to be fixed in the future when we unify the UI functionalities even for
        # non-rendering modes.
        if self.sim.render_mode >= self.sim.RenderMode.PARTIAL_RENDERING:
            self.viewport_camera_controller = ViewportCameraController(self, self.cfg.viewer)
        else:
            self.viewport_camera_controller = None
        # create event manager
        # note: this is needed here (rather than after simulation play) to allow USD-related randomization events
        #   that must happen before the simulation starts. Example: randomizing mesh scale
        # ==========
        self.event_managers: Dict[AgentID, EventManager] = {agent: EventManager(cfg, self) for agent, cfg in self.cfg.event.items()}
        if self.cfg.event:
            for event_manager in self.event_managers.values():
                if "prestartup" in event_manager.available_modes:
                    event_manager.apply(mode="prestartup")
        
        # play the simulator to activate physics handles
        # note: this activates the physics simulation view that exposes TensorAPIs
        # note: when started in extension mode, first call sim.reset_async() and then initialize the managers
        if builtins.ISAAC_LAUNCHED_FROM_TERMINAL is False:
            print("[INFO]: Starting the simulation. This may take a few seconds. Please wait...")
            with Timer("[INFO]: Time taken for simulation start", "simulation_start"):
                with use_stage(self.sim.get_initial_stage()):
                    self.sim.reset()
                # update scene to pre populate data buffers for assets and sensors.
                # this is needed for the observation manager to get valid tensors for initialization.
                # this shouldn't cause an issue since later on, users do a reset over all the environments so the lazy buffers would be reset.
                self.scene.update(dt=self.physics_dt)

        # check if debug visualization is has been implemented by the environment
        source_code = inspect.getsource(self._set_debug_vis_impl)
        self.has_debug_vis_implementation = "NotImplementedError" not in source_code
        self._debug_vis_handle = None

        # extend UI elements
        # we need to do this here after all the managers are initialized
        # this is because they dictate the sensors and commands right now
        if self.sim.has_gui() and self.cfg.ui_window_class_type is not None:
            self._window = self.cfg.ui_window_class_type(self, window_name="IsaacLab")
        else:
            # if no window, then we don't need to store the window
            self._window = None

        # allocate dictionary to store metrics
        self.extras = {agent: {} for agent in self.cfg.possible_agents}

        # initialize data and constants
        # -- counter for simulation steps
        self._sim_step_counter = 0
        # -- counter for curriculum
        self.common_step_counter = 0
        # -- init buffers
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.sim.device)

        # setup the observation, state and action spaces
        self._configure_env_spaces()
        if self.cfg.action_noise_model:
            self._action_noise_model: dict[AgentID, NoiseModel] = {
                agent: noise_model.class_type(noise_model, num_envs=self.num_envs, device=self.device)
                for agent, noise_model in self.cfg.action_noise_model.items()
                if noise_model is not None
            }
        if self.cfg.observation_noise_model:
            self._observation_noise_model: dict[AgentID, NoiseModel] = {
                agent: noise_model.class_type(noise_model, num_envs=self.num_envs, device=self.device)
                for agent, noise_model in self.cfg.observation_noise_model.items()
                if noise_model is not None
            }
        if self.cfg.event:
            for event_manager in self.event_managers.values():
                if "startup" in event_manager.available_modes:
                    event_manager.apply(mode="startup")
        

    def load_managers(self):
        """Load observation / action / reward / termination and basic managers here"""

        # set managers here
        # self.command_managers: Dict[AgentID, CommandManager] = {agent: CommandManager(cfg, self) for agent, cfg in self.cfg.commands.items()}
        self.action_managers: Dict[str, ActionManager] = {agent: ActionManager(cfg, self) for agent, cfg in self.cfg.actions.items()}

        self.observation_managers = {agent: ObservationManager(cfg, self) for agent, cfg in self.cfg.observations.items()}

        self.reward_managers: Dict[AgentID, RewardManager] = {agent: RewardManager(cfg, self) for agent, cfg in self.cfg.rewards.items()}
        self.termination_managers: Dict[AgentID,TerminationManager] = {agent: TerminationManager(cfg, self) for agent, cfg in self.cfg.terminations.items()}
        self.state_manager: ObservationManager = None

    def _reset_idx(self, env_ids):
        self.scene.reset(env_ids)
        
        self.reset_robots(env_ids)
        # apply events such as randomization for environments that need a reset
        if self.cfg.event:
            for event_manager in self.event_managers.values():
                if "reset" in event_manager.available_modes:
                    env_step_count = self._sim_step_counter // self.cfg.decimation
                    event_manager.apply(mode="reset", env_ids=env_ids, global_env_step_count=env_step_count)

        # reset noise models
        if self.cfg.action_noise_model:
            for noise_model in self._action_noise_model.values():
                noise_model.reset(env_ids)
        if self.cfg.observation_noise_model:
            for noise_model in self._observation_noise_model.values():
                noise_model.reset(env_ids)

        # reset the episode length buffer
        self.episode_length_buf[env_ids] = 0
        # for manager in self.command_managers.values():
        #     manager.reset(env_ids)
        self.extras["log"] = dict()
        for key, manager in self.observation_managers.items():
            info = manager.reset(env_ids)
            self.extras["log"].update({key: info})
        for key, manager in self.action_managers.items():
            info = manager.reset(env_ids)
            self.extras["log"].update({key: info})
        for key, manager in self.termination_managers.items():
            info = manager.reset(env_ids)
            self.extras["log"].update({key: info})
        for key, manager in self.event_managers.items():
            info = manager.reset(env_ids)
            self.extras["log"].update({key: info})
        for key, manager in self.reward_managers.items():
            info = manager.reset(env_ids)
            self.extras["log"].update({key: info})
            
        if self.state_manager is not None:
            self.state_manager.reset(env_ids)

    def reset_robots(self, env_ids):
        default_joint_pos_tensor = torch.tensor(default_joint_pos, device=self.device).repeat(len(env_ids), 1)
        default_joint_vel = torch.zeros((len(env_ids), default_joint_pos_tensor.shape[-1]), device=self.device)
        default_root_pos_robotA = torch.tensor([-1, 0, 0.76], device=self.device).repeat(len(env_ids), 1) + self.scene.env_origins[env_ids, :]
        default_root_pos_robotB = torch.tensor([1, 0, 0.76], device=self.device).repeat(len(env_ids), 1)+ self.scene.env_origins[env_ids, :]
        default_root_ori_robotA = torch.tensor([1, 0, 0, 0], device=self.device).repeat(len(env_ids), 1)
        default_root_ori_robotB = torch.tensor([0, 0, 0, -1], device=self.device).repeat(len(env_ids), 1)
        root_lin_vel = torch.zeros((len(env_ids), 3), device=self.device)
        root_ang_vel = torch.zeros((len(env_ids), 3), device=self.device)
        # below is for robotA
        pr = torch.tensor([pose_range.get(k, (0.0, 0.0)) for k in ["x","y","z","roll","pitch","yaw"]],
                          device=self.device)
        if self.cfg.reset_with_noise:
            default_root_pos_robotA, default_root_ori_robotA, default_joint_pos_robotA = self.apply_noise_to_initstate(env_ids, self.robots["robot_A"], pr,
                                            default_root_pos_robotA, default_root_ori_robotA, default_joint_pos_tensor)
            # below is for robotB
            default_root_pos_robotB, default_root_ori_robotB, default_joint_pos_robotB = self.apply_noise_to_initstate(env_ids, self.robots["robot_B"], pr,
                                            default_root_pos_robotB, default_root_ori_robotB, default_joint_pos_tensor)
        else:
            default_joint_pos_robotA = default_joint_pos_tensor
            default_joint_pos_robotB = default_joint_pos_tensor
        self.robots["robot_A"].write_joint_state_to_sim(default_joint_pos_robotA, default_joint_vel, env_ids=env_ids)
        self.robots["robot_B"].write_joint_state_to_sim(default_joint_pos_robotB, default_joint_vel, env_ids=env_ids)
        self.robots["robot_A"].write_root_state_to_sim(torch.cat([default_root_pos_robotA, default_root_ori_robotA, root_lin_vel, root_ang_vel], dim=-1)
                                                       , env_ids=env_ids)
        self.robots["robot_B"].write_root_state_to_sim(torch.cat([default_root_pos_robotB, default_root_ori_robotB, root_lin_vel, root_ang_vel], dim=-1)
                                                       , env_ids=env_ids)

    def apply_noise_to_initstate(self, env_ids, robot_asset, 
                                 root_noise_range, default_root_pos, default_root_ori, default_joint_pos):
        
        pose_rand = sample_uniform(root_noise_range[:,0], root_noise_range[:,1], (len(env_ids), 6), device=self.device)
        default_root_pos += pose_rand[:, :3]
        ori_delta = quat_from_euler_xyz(pose_rand[:,3], pose_rand[:,4], pose_rand[:,5])
        default_root_ori = quat_mul(ori_delta, default_root_ori)
        default_joint_pos += sample_uniform(*joint_position_range, default_joint_pos.shape, self.device)
        soft_joint_pos_limits = robot_asset.data.soft_joint_pos_limits[env_ids]
        default_joint_pos = torch.clip(default_joint_pos, soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1])
        return default_root_pos, default_root_ori, default_joint_pos

    def _configure_env_spaces(self):
        """Compute env spaces on live"""

        self.agents = self.cfg.possible_agents
        self.possible_agents = self.cfg.possible_agents

        self.load_managers()

        # show d1recation message and overwrite configuration
        if self.cfg.num_actions is not None:
            omni.log.warn("DirectMARLEnvCfg.num_actions is deprecated. Use DirectMARLEnvCfg.action_spaces instead.")
            if isinstance(self.cfg.action_spaces, type(MISSING)):
                self.cfg.action_spaces = self.cfg.num_actions
        else:
            self.cfg.action_spaces = None
    
        if self.cfg.num_observations is not None:
            omni.log.warn(
                "DirectMARLEnvCfg.num_observations is deprecated. Use DirectMARLEnvCfg.observation_spaces instead."
            )
            if isinstance(self.cfg.observation_spaces, type(MISSING)):
                self.cfg.observation_spaces = self.cfg.num_observations
        else:
            self.cfg.observation_spaces = None

        if self.cfg.num_states is not None:
            omni.log.warn("DirectMARLEnvCfg.num_states is deprecated. Use DirectMARLEnvCfg.state_space instead.")
            if isinstance(self.cfg.state_space, type(MISSING)):
                self.cfg.state_space = self.cfg.num_states
        else:
            self.cfg.state_space = None

        if self.cfg.observation_spaces is None:
            # compute according to the observation managers
            observation_spaces = {}
            for agent, manager in self.observation_managers.items():
                observation_buffer = manager.compute()
                # parse buffer to gym.Space
                observation_spaces[agent] = observation_buffer
            self.cfg.observation_spaces = observation_spaces
        
        if self.cfg.action_spaces is None:
            action_spaces = {}
            for agent, manager in self.action_managers.items():
                action_spaces[agent] = manager.action.clone()
            self.cfg.action_spaces = action_spaces

        # set up observation and action spaces
        self.observation_spaces = {
            agent: dict_data_gym_space(self.cfg.observation_spaces[agent]) for agent in self.cfg.possible_agents
        }
        self.action_spaces = {
            agent: gym.spaces.Box(low=-np.inf, high=np.inf, shape=self.cfg.action_spaces[agent].shape) for agent in self.cfg.possible_agents
        }
        self.single_action_spaces = {agent: gym.spaces.Box(low=-np.inf, high=np.inf, shape=space.shape[1:]) for agent, space in self.cfg.action_spaces.items()}

        # set up state space
        if not self.cfg.state_space:
            self.state_space = None
        
        if self.cfg.state_space is None:
            pass
        elif isinstance(self.cfg.state_space, int) and self.cfg.state_space < 0:
            raise NotImplementedError

        # instantiate actions (needed for tasks for which the observations computation is dependent on the actions)
        self.actions = {
            agent: sample_space(self.action_spaces[agent], self.sim.device, batch_size=self.num_envs, fill_value=0)
            for agent in self.cfg.possible_agents
        }

    def _pre_physics_step(self, actions):
        for agent, action in actions.items():
            self.action_managers[agent].process_action(action)

    def _apply_action(self):
        for agent, manager in self.action_managers.items():
            manager.apply_action()

    def _get_states(self):
        if self.state_manager is None:
            return None
        else:
            return self.state_manager.compute(update_history=True)
    
    def _get_observations(self):
        obs_buf = {}
        for agent, manager in self.observation_managers.items():
            obs = manager.compute(update_history=True)

            # Fast NaN/Inf guard (handles tensor or dict of tensors)
            tensors = []
            if isinstance(obs, torch.Tensor):
                tensors.append(obs)
            elif isinstance(obs, dict):
                tensors.extend([v for v in obs.values() if isinstance(v, torch.Tensor)])
            if tensors:
                flat = torch.cat([t.view(t.shape[0], -1) for t in tensors], dim=1)
                if not torch.isfinite(flat).all():
                    bad_keys = []
                    if isinstance(obs, dict):
                        bad_keys = [k for k, v in obs.items() if isinstance(v, torch.Tensor) and not torch.isfinite(v).all()]
                    raise ValueError(f"Non-finite observation for {agent}; bad terms: {bad_keys or 'obs'}")

            obs_buf[agent] = obs
        return obs_buf
    
    def _get_rewards(self):
        reward_buf = {}
        for agent, manager in self.reward_managers.items():
            reward_buf[agent] = manager.compute(self.step_dt)
        return reward_buf    

    def _get_dones(self):
        reset_buf: Dict[AgentID, torch.Tensor] = {agent: manager.compute() for agent, manager in self.termination_managers.items()}
        reset_time_outs: Dict[AgentID, torch.Tensor] = {agent: manager.time_outs for agent, manager in self.termination_managers.items()}
        for agent, manager in self.termination_managers.items():
            self.extras[agent]['dones'] = manager._term_dones.copy()

        return reset_buf, reset_time_outs
    
    def step(self, actions: dict[AgentID, ActionType]) -> EnvStepReturn:
        """Execute one time-step of the environment's dynamics.

        The environment steps forward at a fixed time-step, while the physics simulation is decimated at a
        lower time-step. This is to ensure that the simulation is stable. These two time-steps can be configured
        independently using the :attr:`DirectMARLEnvCfg.decimation` (number of simulation steps per environment step)
        and the :attr:`DirectMARLEnvCfg.sim.physics_dt` (physics time-step). Based on these parameters, the environment
        time-step is computed as the product of the two.

        This function performs the following steps:

        1. Pre-process the actions before stepping through the physics.
        2. Apply the actions to the simulator and step through the physics in a decimated manner.
        3. Compute the reward and done signals.
        4. Reset environments that have terminated or reached the maximum episode length.
        5. Apply interval events if they are enabled.
        6. Compute observations.

        Args:
            actions: The actions to apply on the environment (keyed by the agent ID).
                Shape of individual tensors is (num_envs, action_dim).

        Returns:
            A tuple containing the observations, rewards, resets (terminated and truncated) and extras (keyed by the agent ID).
        """
        actions = {agent: action.to(self.device) for agent, action in actions.items()}

        # add action noise
        if self.cfg.action_noise_model:
            for agent, action in actions.items():
                if agent in self._action_noise_model:
                    actions[agent] = self._action_noise_model[agent].apply(action)
        # process actions
        self._pre_physics_step(actions)

        # check if we need to do rendering within the physics loop
        # note: checked here once to avoid multiple checks within the loop
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        # perform physics stepping
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            # set actions into buffers
            self._apply_action()
            # set actions into simulator
            self.scene.write_data_to_sim()
            # simulate
            self.sim.step(render=False)
            # render between steps only if the GUI or an RTX sensor needs it
            # note: we assume the render interval to be the shortest accepted rendering interval.
            #    If a camera needs rendering at a faster frequency, this will lead to unexpected behavior.
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            # update buffers at sim dt
            self.scene.update(dt=self.physics_dt)

        # post-step:
        # -- update env counters (used for curriculum generation)
        self.episode_length_buf += 1  # step in current episode (per env)
        self.common_step_counter += 1  # total step (common for all envs)

        self.terminated_dict, self.time_out_dict = self._get_dones()
        self.reset_buf[:] = 0
        for _term in self.terminated_dict.values():
            self.reset_buf |= _term
        for _time_out in self.time_out_dict.values():
            self.reset_buf |= _time_out
        # self.reset_buf[:] = math.prod(self.terminated_dict.values()) | math.prod(self.time_out_dict.values())
        self.reward_dict = self._get_rewards()

        # -- reset envs that terminated/timed-out and log the episode information
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self._reset_idx(reset_env_ids)
        # post-step: step interval event
        if self.cfg.event:
            for event_manager in self.event_managers.values():
                if "interval" in event_manager.available_modes:
                    event_manager.apply(mode="interval", dt=self.step_dt)

        # update observations and the list of current agents (sorted as in possible_agents)
        self.obs_dict = self._get_observations()
        self.agents = [agent for agent in self.possible_agents if agent in self.obs_dict]

        # add observation noise
        # note: we apply no noise to the state space (since it is used for centralized training or critic networks)
        if self.cfg.observation_noise_model:
            for agent, obs in self.obs_dict.items():
                if agent in self._observation_noise_model:
                    self.obs_dict[agent] = self._observation_noise_model[agent].apply(obs)

        # return observations, rewards, resets and extras
        return self.obs_dict, self.reward_dict, self.terminated_dict, self.time_out_dict, self.extras

    def _set_debug_vis_impl(self, debug_vis):
        pass
    
    def render(self, recompute: bool = False) -> np.ndarray | None:
        """Run rendering without stepping through the physics.

        By convention, if mode is:

        - **human**: Render to the current display and return nothing. Usually for human consumption.
        - **rgb_array**: Return a numpy.ndarray with shape (x, y, 3), representing RGB values for an
          x-by-y pixel image, suitable for turning into a video.

        Args:
            recompute: Whether to force a render even if the simulator has already rendered the scene.
                Defaults to False.

        Returns:
            The rendered image as a numpy array if mode is "rgb_array". Otherwise, returns None.

        Raises:
            RuntimeError: If mode is set to "rgb_data" and simulation render mode does not support it.
                In this case, the simulation render mode must be set to ``RenderMode.PARTIAL_RENDERING``
                or ``RenderMode.FULL_RENDERING``.
            NotImplementedError: If an unsupported rendering mode is specified.
        """
        # run a rendering step of the simulator
        # if we have rtx sensors, we do not need to render again sin
        if not self.sim.has_rtx_sensors() and not recompute:
            self.sim.render()
        # decide the rendering mode
        if self.render_mode == "human" or self.render_mode is None:
            return None
        elif self.render_mode == "rgb_array":
            # check that if any render could have happened
            if self.sim.render_mode.value < self.sim.RenderMode.PARTIAL_RENDERING.value:
                raise RuntimeError(
                    f"Cannot render '{self.render_mode}' when the simulation render mode is"
                    f" '{self.sim.render_mode.name}'. Please set the simulation render mode to:"
                    f"'{self.sim.RenderMode.PARTIAL_RENDERING.name}' or '{self.sim.RenderMode.FULL_RENDERING.name}'."
                    " If running headless, make sure --enable_cameras is set."
                )
            # Delegate actual frame capture to the base class implementation.
            return super().render(recompute=recompute)
        else:
            raise NotImplementedError(f"Unsupported render mode: {self.render_mode}")

    def close(self):
        """Cleanup for the environment."""
        if not self._is_closed:
            # close entities related to the environment
            # note: this is order-sensitive to avoid any dangling references
            if self.cfg.event:
                del self.event_managers
            del self.scene
            if self.viewport_camera_controller is not None:
                del self.viewport_camera_controller
            # clear callbacks and instance
            self.sim.clear_all_callbacks()
            self.sim.clear_instance()
            # destroy the window
            if self._window is not None:
                self._window = None
            # update closing status
            self._is_closed = True