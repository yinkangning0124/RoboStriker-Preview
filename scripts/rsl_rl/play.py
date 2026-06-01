"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""
import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip
import time

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to the motion file.")
parser.add_argument("--is_stage2", action="store_true", default=False, help="Whether the model is stage2 distillation.")
parser.add_argument("--fixed_init", action="store_true", default=False, help="Use fixed initial state instead of random sampling from dataset.")
parser.add_argument("--init_timestep", type=int, default=0, help="Timestep to use for fixed initialization (default: 0, i.e., start of motion).")
parser.add_argument("--init_traj_id", type=int, default=0, help="Trajectory ID (NPZ file index) to use for fixed initialization (default: 0, i.e., first NPZ file).")
parser.add_argument("--global_view", action="store_true", default=False, help="Use global view (world origin) instead of following the robot.")
parser.add_argument("--export_only", action="store_true", default=False, help="Only export the model without running.")
parser.add_argument("--fixed_init_step", action="store_true", default=False, help="Use fixed initial step when fixed_init is enabled.")
parser.add_argument("--terminate_on_completion", action="store_true", default=False, help="Terminate the simulation once the motion replay is complete.")
parser.add_argument("--episode_length_s", type=float, default=3600.0, help="Override the episode length in seconds.")
parser.add_argument("--record_vq_code", action="store_true", default=False, help="Record VQ code sequence during stage2 latent execution.")

# append RSL-RL cli arguments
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
import pathlib
import torch

from rsl_rl.runners import OnPolicyRunner
from rsl_rl.runners import OnPolicyRunnerDistillationStage2Latent
from whole_body_tracking.tasks.tracking.mdp import MotionCommand

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config
import tqdm

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx, export_motion_moe_policy_as_onnx
import numpy as np


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.episode_length_s = args_cli.episode_length_s
    agent_cfg.policy.record_code = args_cli.record_vq_code

    if args_cli.global_view:
        print("[INFO] Using global view (world origin)")
        env_cfg.viewer.origin_type = "world"
        env_cfg.viewer.eye = (7.5, 7.5, 7.5)  # Higher and further for overview
        env_cfg.viewer.lookat = (0.0, 0.0, 0.0)  # Look at world center
    else:
        print("[INFO] Using local view (following robot)")
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.eye = (1.5, 1.5, 1.5)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    if args_cli.wandb_path:
        import wandb

        run_path = args_cli.wandb_path

        api = wandb.Api()
        if "model" in args_cli.wandb_path:
            run_path = "/".join(args_cli.wandb_path.split("/")[:-1])
        wandb_run = api.run(run_path)
        # loop over files in the run
        files = [file.name for file in wandb_run.files() if "model" in file.name]
        # files are all model_xxx.pt find the largest filename
        if "model" in args_cli.wandb_path:
            file = args_cli.wandb_path.split("/")[-1]
        else:
            file = max(files, key=lambda x: int(x.split("_")[1].split(".")[0]))

        wandb_file = wandb_run.file(str(file))
        wandb_file.download("./logs/rsl_rl/temp", replace=True)

        print(f"[INFO]: Loading model checkpoint from: {run_path}/{file}")
        resume_path = f"./logs/rsl_rl/temp/{file}"
        if args_cli.motion_file is not None:
            print(f"[INFO]: Using motion file from CLI: {args_cli.motion_file}")
            env_cfg.commands.motion.motion_file = args_cli.motion_file

        art = next((a for a in wandb_run.used_artifacts() if a.type == "motions"), None)
        if art is None:
            print("[WARN] No model artifact found in the run.")
        else:
            env_cfg.commands.motion.motion_file = str(pathlib.Path(art.download()) / "motion.npz")

    else:
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        env_cfg.commands.motion.motion_file = args_cli.motion_file
    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if hasattr(env.unwrapped, 'command_manager'):
        motion_cmd: MotionCommand = env.unwrapped.command_manager.get_term("motion")
        motion_ends = motion_cmd.motion_set.get_motion_ends()
        motion_cmd.fixed_first_step = args_cli.fixed_init_step
        if args_cli.fixed_init:
            print(f"[INFO] Using fixed initial state: traj_id={args_cli.init_traj_id}, timestep={args_cli.init_timestep}")
            motion_cmd.use_fixed_init = True
            motion_cmd.fixed_init_timestep = args_cli.init_timestep
            motion_cmd.fixed_init_traj_id = args_cli.init_traj_id
    else:
        print("[WARN] Environment does not have command_manager, fixed_init may not work")
    log_dir = os.path.dirname(resume_path)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # load previously trained model
    if args_cli.is_stage2:
        ppo_runner = OnPolicyRunnerDistillationStage2Latent(
            env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device, is_train=False
        )
    else:
        ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = ppo_runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = ppo_runner.alg.actor_critic

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    if not args_cli.is_stage2:
        export_motion_policy_as_onnx(
            env.unwrapped,
            policy_nn, normalizer=ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.onnx",
            # data_slice=(0, 250),
        )
        attach_onnx_metadata(env.unwrapped, "play", path=export_model_dir, filename="policy.onnx")
        if args_cli.export_only:
            print(f"[INFO] Exported the model to {export_model_dir}, exiting as --export_only is set.")
            env.close()
            return
    dt = env.unwrapped.step_dt

    # reset environment
    obs, extras = env.get_observations()
    
    timestep = 0
    # simulate environment
    prior_latent = torch.zeros((env.unwrapped.num_envs, 32), device=env.unwrapped.device) # HARDCODE
    pbar = tqdm.tqdm(total=motion_ends[-1])
    motion_index = 0
    print("[INFO] Motion ends at:", motion_ends)
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            if args_cli.is_stage2:
                actions, prior_latent = policy(obs, extras, prior_latent)
            else:
                actions = policy(obs)
            # env stepping
            obs, _, _, extras = env.step(actions)
        timestep += 1
        pbar.update(1)
        if timestep >= motion_ends[motion_index]:
            if hasattr(ppo_runner.alg.policy, 'vq_code_sequence'):
                code_sequence = np.concatenate(ppo_runner.alg.policy.vq_code_sequence, axis=0)
                os.makedirs(os.path.join(log_dir, "code_sequence"), exist_ok=True)
                save_path = os.path.join(log_dir, "code_sequence", f"code_sequence_{args_cli.motion_file.split('/')[-1]}_{motion_index}.npz")
                np.savez_compressed(
                    save_path,
                    code_sequence=code_sequence,
                )
                print(f"Saved VQ code sequence to npz: {save_path}; motion index: {motion_index}; shape: {code_sequence.shape}, motion ends: {motion_ends[motion_index]}")
                ppo_runner.alg.policy.vq_code_sequence = []
            motion_index += 1
        if args_cli.video:
            # Exit the play loop after recording one video
            if args_cli.video_length != -1 and timestep == args_cli.video_length:
                break
        if motion_index >= len(motion_ends):
            if args_cli.terminate_on_completion:
                print("[INFO] Motion replay completed, exiting as --terminate_on_completion is set.")
                break
            else:
                print("[INFO] Motion replay completed, continuing simulation.")
                motion_index = 0  # reset for continuous replay
        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
