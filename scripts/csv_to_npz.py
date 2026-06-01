"""This script replay a motion from a csv file and output it to a npz file

.. code-block:: bash

    # Usage
    python csv_to_npz.py --input_file LAFAN/dance1_subject2.csv --input_fps 30 --frame_range 122 722 \
    --output_file ./motions/dance1_subject2.npz --output_fps 50
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import numpy as np

from isaaclab.app import AppLauncher

# ============ argument parsing ============
parser = argparse.ArgumentParser(description="Replay motion(s) from csv file(s) and output to npz file(s).")
parser.add_argument("--input_path", type=str, required=True, help="Path to input file or folder containing csvs.")
parser.add_argument("--input_fps", type=int, default=30, help="FPS of input motion(s).")
parser.add_argument(
    "--frame_range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    help="Frame range: START END (both inclusive). If not provided, all frames will be loaded.",
)
# parser.add_argument("--output_name", type=str, required=True, help="Output name prefix for npz or wandb artifact.")
parser.add_argument("--output_fps", type=int, default=50, help="FPS of output motion(s).")

# append AppLauncher args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
"""Rest everything follows."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp
import os
##
# Pre-defined configs
##
from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG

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
    robot: ArticulationCfg = G1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


# ============ MotionLoader class (same as before) ============
class MotionLoader:
    def __init__(self, motion_file, input_fps, output_fps, device, frame_range=None):
        self.motion_file = motion_file
        self.input_fps = input_fps
        self.output_fps = output_fps
        self.device = device
        self.input_dt = 1.0 / input_fps
        self.output_dt = 1.0 / output_fps
        self.frame_range = frame_range
        self._load_motion()
        self._interpolate_motion()
        self._compute_velocities()
        self.current_idx = 0

    def _load_motion(self):
        if self.frame_range is None:
            motion = torch.from_numpy(np.loadtxt(self.motion_file, delimiter=","))
        else:
            motion = torch.from_numpy(
                np.loadtxt(
                    self.motion_file,
                    delimiter=",",
                    skiprows=self.frame_range[0] - 1,
                    max_rows=self.frame_range[1] - self.frame_range[0] + 1,
                )
            )
        motion = motion.to(torch.float32).to(self.device)
        self.motion_base_poss_input = motion[:, :3]
        self.motion_base_rots_input = motion[:, 3:7][:, [3, 0, 1, 2]]  # convert to wxyz
        self.motion_dof_poss_input = motion[:, 7:]
        self.input_frames = motion.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt
        print(f"[INFO] Loaded {self.motion_file} | Frames: {self.input_frames} Duration: {self.duration:.2f}s")

    def _interpolate_motion(self):
        times = torch.arange(0, self.duration, self.output_dt, device=self.device, dtype=torch.float32)
        self.output_frames = times.shape[0]
        index_0, index_1, blend = self._compute_frame_blend(times)
        self.motion_base_poss = self._lerp(self.motion_base_poss_input[index_0], self.motion_base_poss_input[index_1], blend.unsqueeze(1))
        self.motion_base_rots = self._slerp(self.motion_base_rots_input[index_0], self.motion_base_rots_input[index_1], blend)
        self.motion_dof_poss = self._lerp(self.motion_dof_poss_input[index_0], self.motion_dof_poss_input[index_1], blend.unsqueeze(1))

    def _lerp(self, a, b, blend): return a * (1 - blend) + b * blend
    def _slerp(self, a, b, blend):
        slerped_quats = torch.zeros_like(a)
        for i in range(a.shape[0]):
            slerped_quats[i] = quat_slerp(a[i], b[i], blend[i])
        return slerped_quats
    def _compute_frame_blend(self, times):
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1))
        blend = phase * (self.input_frames - 1) - index_0
        return index_0, index_1, blend
    def _compute_velocities(self):
        self.motion_base_lin_vels = torch.gradient(self.motion_base_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_dof_vels = torch.gradient(self.motion_dof_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)
    def _so3_derivative(self, rotations, dt):
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))
        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
        omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)
        return omega
    def get_next_state(self):
        state = (
            self.motion_base_poss[self.current_idx:self.current_idx+1],
            self.motion_base_rots[self.current_idx:self.current_idx+1],
            self.motion_base_lin_vels[self.current_idx:self.current_idx+1],
            self.motion_base_ang_vels[self.current_idx:self.current_idx+1],
            self.motion_dof_poss[self.current_idx:self.current_idx+1],
            self.motion_dof_vels[self.current_idx:self.current_idx+1],
        )
        self.current_idx += 1
        reset_flag = self.current_idx >= self.output_frames
        if reset_flag: self.current_idx = 0
        return state, reset_flag


# ============ Simulation runner ============
def run_single_csv(input_csv, output_npz, sim, scene, joint_names):
    """Run one CSV file and save the motion as .npz"""
    motion = MotionLoader(
        motion_file=input_csv,
        input_fps=args_cli.input_fps,
        output_fps=args_cli.output_fps,
        device=sim.device,
        frame_range=args_cli.frame_range,
    )

    robot = scene["robot"]
    robot_joint_indexes = robot.find_joints(joint_names, preserve_order=True)[0]
    log = {"fps": [args_cli.output_fps], "joint_pos": [], "joint_vel": [],
           "body_pos_w": [], "body_quat_w": [], "body_lin_vel_w": [], "body_ang_vel_w": []}
    file_saved = False

    while simulation_app.is_running():
        (state, reset_flag) = motion.get_next_state()
        (
            motion_base_pos, motion_base_rot,
            motion_base_lin_vel, motion_base_ang_vel,
            motion_dof_pos, motion_dof_vel
        ) = state

        root_states = robot.data.default_root_state.clone()
        root_states[:, :3] = motion_base_pos
        root_states[:, :2] += scene.env_origins[:, :2]
        root_states[:, 3:7] = motion_base_rot
        root_states[:, 7:10] = motion_base_lin_vel
        root_states[:, 10:] = motion_base_ang_vel
        robot.write_root_state_to_sim(root_states)

        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()
        joint_pos[:, robot_joint_indexes] = motion_dof_pos
        joint_vel[:, robot_joint_indexes] = motion_dof_vel
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        sim.render()
        scene.update(sim.get_physics_dt())

        if not file_saved:
            for k, v in zip(
                ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"),
                (robot.data.joint_pos, robot.data.joint_vel, robot.data.body_pos_w,
                 robot.data.body_quat_w, robot.data.body_lin_vel_w, robot.data.body_ang_vel_w)
            ):
                log[k].append(v[0, :].cpu().numpy().copy())

        if reset_flag and not file_saved:
            file_saved = True
            for k in log.keys():
                if isinstance(log[k], list): log[k] = np.stack(log[k], axis=0)
            np.savez(output_npz, **log)
            print(f"[SAVED] {output_npz}")
            break


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / args_cli.output_fps
    sim = SimulationContext(sim_cfg)
    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    print("[INFO] Setup complete...")

    joint_names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
        "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ]

    # determine input mode
    input_path = args_cli.input_path
    if os.path.isfile(input_path):
        output_npz = os.path.splitext(input_path)[0] + ".npz"
        run_single_csv(input_path, output_npz, sim, scene, joint_names)
    elif os.path.isdir(input_path):
        csv_files = [f for f in os.listdir(input_path) if f.endswith(".csv")]
        if not csv_files:
            print(f"[WARN] No CSV files found in {input_path}")
            return
        for csv_file in csv_files:
            input_csv = os.path.join(input_path, csv_file)
            output_npz = os.path.splitext(input_csv)[0] + ".npz"
            print(f"[PROCESSING] {input_csv}")
            run_single_csv(input_csv, output_npz, sim, scene, joint_names)
    else:
        raise FileNotFoundError(f"Invalid input path: {input_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
