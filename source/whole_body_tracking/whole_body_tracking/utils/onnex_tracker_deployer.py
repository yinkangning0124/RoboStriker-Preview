from __future__ import annotations
import os
import pathlib
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms, quat_from_matrix
from dataclasses import dataclass


@dataclass
class MotionPolicyEgoStates:
    root_ang_vel: np.ndarray  # (3,)
    joint_pos: np.ndarray     # (num_joints,)
    joint_vel: np.ndarray     # (num_joints,)
    robot_anchor_quat_w: np.ndarray  # (4,)
    robot_anchor_pos_w: Optional[np.ndarray] = None  # (3,)
    root_lin_vel: Optional[np.ndarray] = None # (3,)


@dataclass
class Sim2MotionPolicyMapping:
    ctrl_idx_mapping: np.ndarray  # select from policy output to sim control input
    inv_ctrl_idx_mapping: np.ndarray  # select from sim control input to policy output
    ctrl_idx_sign: np.ndarray  # sign mapping for control inputs, +1 or -1
    actuator_map: Optional[dict[str, int]] = None
    qpos_idx_mapping: Optional[dict[str, int]] = None   # for replay
    qvel_idx_mapping: Optional[dict[str, int]] = None   # for replay
    


def _ensure_imports():
    try:
        import wandb  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "wandb is required for download_onnx_from_wandb. Install with `pip install wandb`."
        ) from exc

    try:
        import onnxruntime as ort  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "onnxruntime is required to initialize the ONNX policy. Install with `pip install onnxruntime`"
        ) from exc


def download_onnx_from_wandb(run_path: str, dest_dir: str = "/tmp/wandb_onnx") -> str:
    """
    Download a .onnx file from a Weights & Biases run or its logged artifacts.

    Mirrors the logic in launch/wandb.launch.py:
    1) try run files; 2) then try logged artifacts.

    Args:
        run_path: W&B run path like "entity/project/run_id" or a run URL.
        dest_dir: directory to place downloaded onnx.

    Returns:
        Absolute path to the downloaded .onnx file.
    """
    _ensure_imports()
    import wandb

    api = wandb.Api()
    run = api.run(run_path)

    os.makedirs(dest_dir, exist_ok=True)
    # check if the file already exists

    # 1) Look in run files first
    for f in run.files():
        if f.name.endswith(".onnx"):
            if os.path.exists(os.path.join(dest_dir, f.name)):
                return str(pathlib.Path(dest_dir) / f.name)
            f.download(root=dest_dir, replace=True)
            return str(pathlib.Path(dest_dir) / f.name)
    # 2) Look in logged artifacts (fallback)
    try:
        for art in run.logged_artifacts():
            try:
                for af in art.files():
                    if af.name.endswith(".onnx"):
                        art.download(root=dest_dir)
                        return str(pathlib.Path(dest_dir) / af.name)
            except Exception:
                artifact_dir = art.download(root=dest_dir)
                for p in pathlib.Path(artifact_dir).rglob("*.onnx"):
                    return str(p)
    except Exception:
        pass

    raise RuntimeError(f"No .onnx file found in run {run_path}")

def _parse_csv_floats(csv_str: str) -> Union[np.ndarray, List[str]]:
    arr = [s.strip() for s in str(csv_str).split(",") if s.strip()]
    if not arr:
        return np.zeros((0,), dtype=np.float32)
    try:
        return np.array([float(x) for x in arr], dtype=np.float32)
    except:
        return arr

def _to_float_array(data: Union[np.ndarray, List[str]]) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data.astype(np.float32)
    if not data:
        return np.zeros((0,), dtype=np.float32)
    return np.array([float(x) for x in data], dtype=np.float32)


# --------- helpers ----------
def ensure_xyzw(q, order="wxyz"):
    q = np.asarray(q, dtype=float)
    if order == "xyzw":
        return q
    # wxyz -> xyzw
    w,x,y,z = q
    return np.array([x,y,z,w], dtype=float)

def to_order_xyzw(q_xyzw, order):
    if order == "xyzw":
        return q_xyzw
    # xyzw -> wxyz
    x,y,z,w = q_xyzw
    return np.array([w,x,y,z], dtype=float)

def yaw_from_quat(q_xyzw):
    # Convention: the world Z axis is up; Euler order ZYX -> yaw, pitch, roll.
    return R.from_quat(q_xyzw).as_euler('ZYX', degrees=False)[0]

def quat_replace_yaw_xyzw(q_xyzw, yaw_new):
    # Decompose the original quaternion, replace yaw, and preserve pitch/roll.
    yaw, pitch, roll = R.from_quat(q_xyzw).as_euler('ZYX', degrees=False)
    return R.from_euler('ZYX', [yaw_new, pitch, roll], degrees=False).as_quat()

# --------- Compute the yaw-only W2->W1 transform ----------
def compute_yaw_transform_W2_to_W1(p1A, q1A, p2A, q2A, quat_order="wxyz"):
    """
    Input: the pose of the same object A in W1 and W2.
    Output: Rz12 (Z-only rotation as a SciPy Rotation), t12 (translation vector, 3).
    """
    p1A = np.asarray(p1A, dtype=float).reshape(3)
    p2A = np.asarray(p2A, dtype=float).reshape(3)
    q1A_xyzw = ensure_xyzw(q1A, quat_order)
    q2A_xyzw = ensure_xyzw(q2A, quat_order)

    yaw1 = yaw_from_quat(q1A_xyzw)
    yaw2 = yaw_from_quat(q2A_xyzw)
    yaw12 = yaw1 - yaw2                      # Align yaw only.

    Rz12 = R.from_euler('Z', yaw12, degrees=False)
    t12  = p1A - Rz12.apply(p2A)             # Align translation with a Z-only rotation.
    return Rz12, t12, yaw12

# --------- Apply the yaw+position-only transform ----------
def apply_yaw_transform_W2_to_W1(p2, q2, Rz12, t12, quat_order="wxyz"):
    """
    Transform any (p2, q2) in W2 to W1, changing only position and yaw:
    - position: p1 = Rz12 * p2 + t12
    - orientation: yaw1 = yaw12 + yaw2, while pitch/roll remain unchanged
    """
    p2 = np.asarray(p2, dtype=float).reshape(3)
    q2_xyzw = ensure_xyzw(q2, quat_order)

    p1 = Rz12.apply(p2) + t12

    yaw2 = yaw_from_quat(q2_xyzw)
    yaw12 = Rz12.as_euler('ZYX', degrees=False)[0]  # Take the returned yaw component.
    yaw1 = yaw12 + yaw2

    q1_xyzw = quat_replace_yaw_xyzw(q2_xyzw, yaw1)   # Preserve pitch/roll and only replace yaw.
    q1 = to_order_xyzw(q1_xyzw, quat_order)
    return p1, q1

class MotionOnnxPolicyPy:
    """
    Lightweight Python wrapper for the ONNX policy used in sim2sim.

    Responsibilities (aligned with C++ MotionOnnxPolicy):
    - load ONNX model and manage I/O
    - parse metadata: anchor_body_name, body_names
    - maintain a time_step input
    - run forward inference and expose outputs
    """

    def __init__(
        self,
        model_path: str,
        start_step: int = 0,
        providers: Optional[Iterable[str]] = None,
        main_input_name: Optional[str] = None,
    ) -> None:
        _ensure_imports()
        import onnxruntime as ort

        self.model_path = os.path.abspath(os.path.expanduser(os.path.expandvars(model_path)))
        self.start_step = int(start_step)
        self.time_step = int(start_step)

        if providers is None:
            providers = ("CPUExecutionProvider",)
        self.session = ort.InferenceSession(self.model_path, providers=list(providers))

        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Determine main observation input name (exclude time_step)
        if main_input_name is None:
            candidates = [n for n in self.input_names if n.lower() != "time_step"]
            if len(candidates) != 1:
                raise ValueError(
                    "Cannot infer main input name. Specify main_input_name. "
                    f"Inputs: {self.input_names}"
                )
            self.main_input_name = candidates[0]
        else:
            if main_input_name not in self.input_names:
                raise ValueError(f"Unknown input name: {main_input_name}; available: {self.input_names}")
            self.main_input_name = main_input_name

        # Cache input dtypes
        self._inp_types: Dict[str, np.dtype] = {}
        for i in self.session.get_inputs():
            np_dtype = _ort_type_to_numpy(i.type)
            if np_dtype is None:
                np_dtype = np.dtype(np.float32)
            self._inp_types[i.name] = np_dtype

        # Parse model metadata
        meta = self.session.get_modelmeta()
        custom = getattr(meta, "custom_metadata_map", None) or {}
        self.anchor_body_name = custom["anchor_body_name"]
        self.body_names = _parse_csv_floats(custom["body_names"])
        self.default_joint_pos = _parse_csv_floats(custom["default_joint_pos"])
        self.action_scale = _parse_csv_floats(custom["action_scale"])
        self._joint_stiffness = _parse_csv_floats(custom["joint_stiffness"])
        self._joint_damping = _parse_csv_floats(custom["joint_damping"])
        self.joint_names = _parse_csv_floats(custom["joint_names"])
        self.motion_anchor_idx = self.body_names.index(self.anchor_body_name)
        self.default_joint_vel = np.zeros_like(self.default_joint_pos, dtype=np.float32) if custom.get("default_joint_vel") is None else _parse_csv_floats(custom["default_joint_vel"])
        self.last_outputs = {}
        self._world_init_transform = None
        sess_inp = [i for i in self.session.get_inputs() if i.name == self.main_input_name][0]
        shape = list(sess_inp.shape)
        self.model_obs_dim = int(shape[-1])
        self.motion_ends = _parse_csv_floats(custom['motion_ends']).astype(np.int32)
        print("Motion ends at steps:", self.motion_ends)
        print(f"Onnx file attached with total {len(self.motion_ends)} motion files")
        self.motion_ptr = 0

    def reset(self) -> None:
        self.time_step = int(self.start_step)
        self.last_outputs.clear()
        self._world_init_transform = None
        self.index_mapping = None

    def forward(self, observations: np.ndarray) -> Dict[str, Any]:
        obs = np.asarray(observations)
        if obs.ndim == 1:
            obs = obs[None, :]

        feeds = {
            self.main_input_name: obs.astype(self._inp_types.get(self.main_input_name, np.float32), copy=False)
        }
        if "time_step" in self._inp_types:
            feeds["time_step"] = np.array([[self.time_step]], dtype=self._inp_types["time_step"])
            self.time_step += 1

        outputs = self.session.run(self.output_names, feeds)
        self.last_outputs = {name: out for name, out in zip(self.output_names, outputs)}
        return self.last_outputs

    # Convenience getters mirroring C++ names
    def get_actions(self) -> Optional[np.ndarray]:
        return self.last_outputs.get("actions")

    def get_joint_position(self) -> Optional[np.ndarray]:
        return self.last_outputs.get("joint_pos")

    def get_joint_velocity(self) -> Optional[np.ndarray]:
        return self.last_outputs.get("joint_vel")

    def get_body_positions(self) -> Optional[np.ndarray]:
        return self.last_outputs.get("body_pos_w")

    def get_body_orientations(self) -> Optional[np.ndarray]:
        return self.last_outputs.get("body_quat_w")
    
    def get_anchor_body_position(self, robot_id=0) -> Optional[np.ndarray]:
        return self.get_body_positions()[robot_id, self.motion_anchor_idx]

    def get_anchor_body_orientation(self, robot_id=0) -> Optional[np.ndarray]:
        return self.get_body_orientations()[robot_id, self.motion_anchor_idx]
        

    def policy_init(
        self,
        index_mapping: Sim2MotionPolicyMapping,
    ):
        self.forward(np.zeros((1, self.model_obs_dim), dtype=np.float32))
        self.index_mapping = index_mapping
        self.joint_stiffness = self._joint_stiffness[self.index_mapping.inv_ctrl_idx_mapping]
        self.joint_damping = self._joint_damping[self.index_mapping.inv_ctrl_idx_mapping]
        print(f"Current motion file: {self.motion_ptr + 1}/{len(self.motion_ends)}, ends at step {self.motion_ends[self.motion_ptr]}, total steps: {self.motion_ends[-1]}")

    def set_world_init_transform(
        self, 
        root_init_pos: np.ndarray,
        root_init_quat: np.ndarray,
        root_body_name: str,
    ):
        """
        Calculate world init pose transform with the init pose of the root body and the starting pose of the reference motion root.
        """
        root_id = self.body_names.index(root_body_name)
        motion_root_pos = self.get_body_positions()[0, root_id]
        motion_root_quat = self.get_body_orientations()[0, root_id]
        # print(root_init_pos.shape, root_init_quat.shape, motion_root_pos.shape, motion_root_quat.shape)
        Rz12, t12, yaw12 = compute_yaw_transform_W2_to_W1(root_init_pos, root_init_quat, motion_root_pos, motion_root_quat, quat_order="wxyz")
        self._world_init_transform = (Rz12, t12)

    def _reference_motion_transform(
        self, 
        motion_anchor_pos_w: np.ndarray,
        motion_anchor_quat_w: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply world init transform to reference motion anchor.
        Returns transformed anchor position and orientation.
        """
        motion_anchor_pos_w, motion_anchor_quat_w = apply_yaw_transform_W2_to_W1(motion_anchor_pos_w, motion_anchor_quat_w, *self._world_init_transform, quat_order="wxyz")
        return motion_anchor_pos_w, motion_anchor_quat_w
    
    def _build_reference_motion(
        self,
        robot_ego_states: MotionPolicyEgoStates,
    ):
        robot_anchor_pos_w = robot_ego_states.robot_anchor_pos_w
        robot_anchor_quat_w = robot_ego_states.robot_anchor_quat_w
        motion_anchor_pos_w = self.get_anchor_body_position()
        motion_anchor_quat_w = self.get_anchor_body_orientation()
        if self._world_init_transform is not None:
            motion_anchor_pos_w, motion_anchor_quat_w = self._reference_motion_transform(
                motion_anchor_pos_w,
                motion_anchor_quat_w,
            )
        if robot_anchor_pos_w is None:
            robot_anchor_pos_w = np.zeros((3,), dtype=np.float32)
        anchor_rel_pos, anchor_rel_quat_w = subtract_frame_transforms(
            torch.as_tensor(robot_anchor_pos_w).unsqueeze(0),
            torch.as_tensor(robot_anchor_quat_w).unsqueeze(0),
            torch.as_tensor(motion_anchor_pos_w).unsqueeze(0),
            torch.as_tensor(motion_anchor_quat_w).unsqueeze(0),
        )
        anchor_rel_R = matrix_from_quat(anchor_rel_quat_w).squeeze(0)
        anchor_rel_ori = anchor_rel_R[..., :2].reshape(-1).numpy()
        anchor_rel_pos = anchor_rel_pos.squeeze(0).numpy()
        return anchor_rel_pos, anchor_rel_ori
        
    
    def inference(
        self, 
        robot_ego_states: MotionPolicyEgoStates,
    ) -> Tuple[np.ndarray, np.ndarray]:
        is_done = False
        root_lin_vel = robot_ego_states.root_lin_vel
        root_ang_vel = robot_ego_states.root_ang_vel
        joint_pos = robot_ego_states.joint_pos
        joint_vel = robot_ego_states.joint_vel
        joint_pos_ref = self.get_joint_position().reshape(-1)
        joint_vel_ref = self.get_joint_velocity().reshape(-1)
        joint_pos_rel = joint_pos[self.index_mapping.ctrl_idx_mapping] - self.default_joint_pos
        joint_vel_rel = joint_vel[self.index_mapping.ctrl_idx_mapping] - self.default_joint_vel
        anchor_rel_pos, anchor_rel_ori = self._build_reference_motion(robot_ego_states)
        if self.model_obs_dim == 154:
            obs = np.concatenate(
                [
                    joint_pos_ref,  # from processed motion data, in isaacsim order
                    joint_vel_ref,  # from processed motion data, in isaacsim order
                    anchor_rel_ori,
                    root_ang_vel,
                    joint_pos_rel,  # joint pose in isaacsim order
                    joint_vel_rel,  # joint velocity in isaacsim order
                    self.get_actions().reshape(-1),
                ],
                axis=0,
            )[None, :]
        else:
            obs = np.concatenate(
                [
                    joint_pos_ref,  # from processed motion data, in isaacsim order
                    joint_vel_ref,  # from processed motion data, in isaacsim order
                    anchor_rel_pos,
                    anchor_rel_ori,
                    root_lin_vel, 
                    root_ang_vel,
                    joint_pos_rel,  # joint pose in isaacsim order
                    joint_vel_rel,  # joint velocity in isaacsim order
                    self.get_actions().reshape(-1),
                ],
                axis=0,
            )[None, :]
        self.forward(obs)
        actions = self.get_actions().reshape(-1)
        q_target = self.default_joint_pos + actions * self.action_scale
        self.q_target = q_target[self.index_mapping.inv_ctrl_idx_mapping]   # map from policy order to sim order
        is_done = self.time_step >= self.motion_ends[-1]
        local_done = self.time_step >= self.motion_ends[self.motion_ptr]
        if local_done:
            self.motion_ptr += 1
        return q_target, local_done, is_done
    
    def apply_pd(self, joint_pos: np.ndarray, joint_vel: np.ndarray, q_target: Optional[np.ndarray] = None):
        """
            Inputs:
                joint_pos: current joint positions, in sim order
                joint_vel: current joint velocities, in sim order
                q_target: target joint positions, in sim order; if None, use self.q_target from last inference
            Returns:
                tau: computed joint torques, in sim order
        """
        if q_target is None:
            q_target = self.q_target
        q_meas = joint_pos
        dq_meas = joint_vel
        tau = self.joint_stiffness * (q_target - q_meas) - self.joint_damping * dq_meas
        return tau

def init_policy_from_path(
    onnx_path: str,
    start_step: int = 0,
    providers: Optional[Iterable[str]] = None,
    main_input_name: Optional[str] = None,
) -> MotionOnnxPolicyPy:
    return MotionOnnxPolicyPy(
        model_path=onnx_path,
        start_step=start_step,
        providers=providers,
        main_input_name=main_input_name,
    )


def init_policy_from_wandb(
    run_path: str,
    dest_dir: str = "/tmp/wandb_onnx",
    start_step: int = 0,
    providers: Optional[Iterable[str]] = None,
    main_input_name: Optional[str] = None,
) -> MotionOnnxPolicyPy:
    onnx_path = download_onnx_from_wandb(run_path=run_path, dest_dir=dest_dir)
    return init_policy_from_path(
        onnx_path=onnx_path,
        start_step=start_step,
        providers=providers,
        main_input_name=main_input_name,
    )


def _ort_type_to_numpy(ort_type: str) -> Optional[np.dtype]:
    # Minimal mapping for common types
    if not ort_type:
        return None
    t = ort_type.lower()
    if "float16" in t:
        return np.dtype(np.float16)
    if "float32" in t or "float" in t:
        return np.dtype(np.float32)
    if "float64" in t or "double" in t:
        return np.dtype(np.float64)
    if "int64" in t:
        return np.dtype(np.int64)
    if "int32" in t:
        return np.dtype(np.int32)
    if "int16" in t:
        return np.dtype(np.int16)
    if "int8" in t:
        return np.dtype(np.int8)
    if "uint64" in t:
        return np.dtype(np.uint64)
    if "uint32" in t:
        return np.dtype(np.uint32)
    if "uint16" in t:
        return np.dtype(np.uint16)
    if "uint8" in t:
        return np.dtype(np.uint8)
    if "bool" in t:
        return np.dtype(np.bool_)
    return None
