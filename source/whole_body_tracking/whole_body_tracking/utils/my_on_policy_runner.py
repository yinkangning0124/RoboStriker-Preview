import os

from rsl_rl.env import VecEnv
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
from rsl_rl.runners.on_policy_lowlevel_latent_runner import OnPolicyLowlevelLatentRunner
from rsl_rl.runners.on_policy_runner_distillation_stage2_latent import OnPolicyRunnerDistillationStage2Latent
from rsl_rl.runners.on_policy_runner_stage3 import OnPolicyRunnerStage3
from rsl_rl.runners.on_policy_vq_runner_stage3 import OnPolicyVQRunnerStage3
from isaaclab_rl.rsl_rl import export_policy_as_onnx

import wandb
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx

 
class MyOnPolicyRunner(OnPolicyRunner):
    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        policty_path = path.split("model")[0]
        file_name = policty_path.split("/")[-2] + ".onnx"
        export_motion_policy_as_onnx(self.alg.policy, normalizer=self.obs_normalizer, path=policty_path, filename=file_name)
        try:
            attach_onnx_metadata(self.env.unwrapped, "none", path=policty_path, filename=file_name)
        except Exception as e:
            print(f"Failed to attach ONNX metadata: {e}")
        # if self.logger_type in ["wandb"]:
        #     policy_path = path.split("model")[0]
        #     filename = policy_path.split("/")[-2] + ".onnx"
        #     export_policy_as_onnx(self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=filename)
        #     attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
        #     wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))


class MotionOnPolicyRunner(OnPolicyRunner):
    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu", registry_name: str = None
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        # policy_path = path.split("model")[0]
        # file_name = policy_path.split("/")[-2] + ".onnx"
        # export_motion_policy_as_onnx(self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=file_name)
        # try:
        #     attach_onnx_metadata(self.env.unwrapped, "none", path=policy_path, filename=file_name)
        # except Exception as e:
        #     print(f"Failed to attach ONNX metadata: {e}")
        # self.registry_name = None
        
        # if self.logger_type in ["wandb"]:
        #     policy_path = path.split("model")[0]
        #     filename = policy_path.split("/")[-2] + ".onnx"
        #     export_motion_policy_as_onnx(
        #         self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=filename
        #     )
        #     attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
        #     wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

        #     # link the artifact registry to this run
        #     if self.registry_name is not None:
        #         wandb.run.use_artifact(self.registry_name)
        #         self.registry_name = None

class MotionOnPolicyLowlevelLatentRunner(OnPolicyLowlevelLatentRunner):
    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu", registry_name: str = None
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        policy_path = path.split("model")[0]
        file_name = policy_path.split("/")[-2] + ".onnx"
        export_motion_policy_as_onnx(self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=file_name)
        try:
            attach_onnx_metadata(self.env.unwrapped, "none", path=policy_path, filename=file_name)
        except Exception as e:
            print(f"Failed to attach ONNX metadata: {e}")
        self.registry_name = None
    
    
class MotionOnPolicyStage2Latent(OnPolicyRunnerDistillationStage2Latent):
    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu", registry_name: str = None
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        # policy_path = path.split("model")[0]
        # file_name = policy_path.split("/")[-2] + ".onnx"
        # export_motion_policy_as_onnx(self.env.unwrapped, self.alg.policy, normalizer=self.obs_normalizer, path=policy_path, filename=file_name)
        # try:
        #     attach_onnx_metadata(self.env.unwrapped, "none", path=policy_path, filename=file_name)
        # except Exception as e:
        #     print(f"Failed to attach ONNX metadata: {e}")
        # self.registry_name = None
        
class MotionOnPolicyRunnerPPOStage3(OnPolicyRunnerStage3):
    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        pass

class MotionOnPolicyVQRunnerPPOStage3(OnPolicyVQRunnerStage3):
    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)
        pass