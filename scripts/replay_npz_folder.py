"""This script replays all npz files in a folder sequentially.

.. code-block:: bash

    # Usage
    python scripts/replay_npz_folder.py --motion_folder source/whole_body_tracking/whole_body_tracking/motions/boxing_20251226
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import numpy as np
import torch
from pathlib import Path

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Replay all motions in a folder.")
parser.add_argument("--motion_folder", type=str, required=True, help="Folder containing npz files")
parser.add_argument("--loop", action="store_true", help="Loop through all motions continuously")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import tqdm

##
# Pre-defined configs
##
from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.mdp import MotionSetLoader


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # articulation
    robot: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    # Extract scene entities
    robot: Articulation = scene["robot"]
    # Define simulation stepping
    sim_dt = sim.get_physics_dt()

    # Get all npz files from the folder
    motion_folder = Path(args_cli.motion_folder)
    npz_files = sorted(motion_folder.glob("*.npz"))
    
    if not npz_files:
        print(f"No npz files found in {motion_folder}")
        return
    
    print(f"Found {len(npz_files)} npz files:")
    for i, f in enumerate(npz_files):
        print(f"  {i+1}. {f.name}")
    print()

    # Simulation loop
    current_file_idx = 0
    
    while simulation_app.is_running():
        motion_file_path = str(npz_files[current_file_idx])
        print(f"\n[{current_file_idx + 1}/{len(npz_files)}] Playing: {npz_files[current_file_idx].name}")
        
        motion = MotionSetLoader(
            motion_file_path,
            torch.tensor([0,1,10,18,2,11,19,9,16,22,28,17,23,29], dtype=torch.long, device=sim.device),
            torch.tensor([0], dtype=torch.long, device=sim.device),
            device = sim.device,
            decimation = 4,
            adaptive_kernel_size = 3,
            adaptive_lambda = 0.8,
            sim_dt = sim_dt,
        )
        
        time_steps = torch.zeros(scene.num_envs, dtype=torch.long, device=sim.device)
        
        for m in motion.motions:
            time_step_total = m.time_step_total
            body_pos_w = m.body_pos_w
            body_quat_w = m.body_quat_w
            body_lin_vel_w = m.body_lin_vel_w
            body_ang_vel_w = m.body_ang_vel_w
            joint_pos = m.joint_pos
            joint_vel = m.joint_vel
        
        pbar = tqdm.tqdm(total=time_step_total, desc=f"Motion {current_file_idx + 1}/{len(npz_files)}")
        
        # Play current motion
        motion_finished = False
        while simulation_app.is_running() and not motion_finished:
            time_steps += 1
            pbar.update(1)
            
            reset_ids = time_steps >= time_step_total
            if reset_ids.any():
                motion_finished = True
                pbar.close()
                break
                
            root_states = robot.data.default_root_state.clone()
            root_states[:, :3] = body_pos_w[time_steps][:, 0] + scene.env_origins[:, None, :]
            root_states[:, 3:7] = body_quat_w[time_steps][:, 0]
            root_states[:, 7:10] = body_lin_vel_w[time_steps][:, 0]
            root_states[:, 10:] = body_ang_vel_w[time_steps][:, 0]

            robot.write_root_state_to_sim(root_states)
            robot.write_joint_state_to_sim(joint_pos[time_steps], joint_vel[time_steps])
            scene.write_data_to_sim()
            sim.render()  # We don't want physic (sim.step())
            scene.update(sim_dt)

            pos_lookat = root_states[0, :3].cpu().numpy()
            sim.set_camera_view(pos_lookat + np.array([2.0, 2.0, 0.5]), pos_lookat)
        
        # Move to next file
        current_file_idx += 1
        if current_file_idx >= len(npz_files):
            if args_cli.loop:
                print("\n=== Looping back to first motion ===\n")
                current_file_idx = 0
            else:
                print("\n=== All motions played ===")
                break


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 0.02
    sim = SimulationContext(sim_cfg)

    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    # Run the simulator
    run_simulator(sim, scene)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()