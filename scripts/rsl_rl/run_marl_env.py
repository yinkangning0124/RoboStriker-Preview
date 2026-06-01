import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Combating-G1-v0", help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--motion_file", type=str, default=None, help="Motion file path")
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


"""Rest everything follows."""

import gymnasium as gym
import os
import torch

from datetime import datetime
from loguru import logger


from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from rsl_rl.env import RslVecMAEnvWrapper  # isort: skip
from whole_body_tracking.envs.mix_marl_env import MixMarlEnvCfg
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyVQRunnerPPOStage3 as OnPolicyRunnerStage3VQ
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunnerPPOStage3 as OnPolicyRunnerStage3
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: MixMarlEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    
    # for command_cfg in env_cfg.commands.values():
    #     command_cfg.motion.motion_file = args_cli.motion_file

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_marl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    logger.info(f"Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        logger.info("Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslVecMAEnvWrapper(env)
    device = env.device
    env.reset() # NOTE need reset here?
    if "VQ" in args_cli.task:
        runner = OnPolicyRunnerStage3VQ(
            env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device
        )
    else:
        runner = OnPolicyRunnerStage3(
            env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device
        )
    runner.add_git_repo_to_log(__file__)
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)
        
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)
    
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    
    env.close()
    
    # while simulation_app.is_running():
    #     actions = {agent: torch.tensor(space.sample(), device=device) for agent, space in env.action_space.items()}
    #     obs, rewards, dones, infos = env.step(actions)
    #     # NOTE env.unwrapped.robot_contact_sensors["robot_A"].data.net_forces_w
        
    #     # rewards in mean
    #     rewards = {agent: r.mean() for agent, r in rewards.items()}
    #     # dones in count
    #     # breakpoint()
    #     dones = sum(dones)
    #     print("rewards", rewards, "dones", dones)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
