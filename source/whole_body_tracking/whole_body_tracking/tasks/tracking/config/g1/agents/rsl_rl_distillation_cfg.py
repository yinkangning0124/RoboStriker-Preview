from isaaclab.utils import configclass
from dataclasses import MISSING
from typing import Literal
from isaaclab_rl.rsl_rl.distillation_cfg import RslRlDistillationAlgorithmCfg, RslRlDistillationStudentTeacherCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg



@configclass
class RslRlDistillationStage2LatentStudentTeacherCfg:
    """Configuration for the distillation student-teacher networks."""

    class_name: str = "StudentTeacher"
    """The policy class name. Default is StudentTeacher."""

    init_noise_std: float = MISSING
    """The initial noise standard deviation for the student policy."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    student_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student network."""

    teacher_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the teacher network."""
    
    encoder_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the encoder network."""
    
    prior_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the prior network."""
    
    latent_dim: int = MISSING
    """The dimension of the latent variable."""
    encoder_history_length: int = MISSING
    """The history length for the encoder input."""
    prior_history_length: int = MISSING
    """The history length for the prior input."""
    normalize_z: bool = MISSING
    """Whether to normalize the latent variable z."""
    activation: str = MISSING
    """The activation function for the student and teacher networks."""
    use_fsq: bool = False
    """Whether to use Finite Scalar Quantization (FSQ) for latent codes."""
    fsq_levels: list[int] | None = None
    """FSQ quantization levels for each dimension. E.g., [8, 8, 8] creates 512 codes."""
    use_prior: bool = True
    """Whether to use a learnable prior network and KL regularization."""
    prior_obs_w_latent: bool = False
    """Whether to condition the prior on observations along with latent codes."""
    encoder_vae: bool | None = None
    """Whether encoder outputs (mu, logvar) for a VAE-style latent. If None, defaults to use_prior."""
    use_vq: bool = False
    """Whether to use a VQ-VAE style codebook quantizer on the encoder latent (mutually exclusive with use_fsq)."""
    vq_num_codes: int = 512
    """Number of codes in the VQ codebook."""
    vq_beta: float = 0.25
    """Commitment loss weight for VQ-VAE."""
    record_code: bool = False
    """Whether to record the latent code indices during rollouts."""
    
@configclass
class RslRlDistillationStage2LatentAlgorithmCfg:
    """Configuration for the distillation algorithm."""

    class_name: str = "Distillation"
    """The algorithm class name. Default is Distillation."""

    num_learning_epochs: int = MISSING
    """The number of updates performed with each sample."""

    learning_rate: float = MISSING
    """The learning rate for the student policy."""
    learning_rate_encoder: float = MISSING
    """The learning rate for the encoder policy."""
    learning_rate_prior: float = MISSING
    """The learning rate for the prior policy."""
    gradient_length: int = MISSING
    """The number of environment steps the gradient flows back."""
    max_grad_norm: float | None = None
    """The maximum gradient norm."""
    start_kl: float = MISSING
    """The coefficient for the KL divergence loss."""
    end_kl: float = MISSING
    """The coefficient for the KL divergence loss. """
    warmup_iters: int = MISSING 
    """The number of iterations to warm up the KL divergence loss."""
    anneal_iters: int = MISSING
    """The number of iterations to anneal the KL divergence loss."""
    loss_type: Literal["L2", "L1"] = "L1"
    """The type of loss function to use. Default is L1."""
    latent_reg: bool = MISSING
    """Whether to use latent regularization."""
    latent_ref_coef: float = MISSING
    standard_gaussian_kl: bool = False
    """If True and use_prior=False, apply KL(q(z|x) || N(0, I)) on encoder outputs."""
    vq_commit_coef: float = 0.0
    """Weight for VQ commitment loss (encoder side)."""
    vq_codebook_coef: float = 0.0
    """Weight for VQ codebook loss (codebook side)."""
    inverse_kl: bool = False
    """ KL(Encoder || Prior) -> KL(Prior || Encoder) if True """
    
@configclass
class RslRlDistillationRunnerCfg:
    """Configuration of the runner for on-policy algorithms."""

    seed: int = 42
    """The seed for the experiment. Default is 42."""

    device: str = "cuda:0"
    """The device for the rl-agent. Default is cuda:0."""

    num_steps_per_env: int = MISSING
    """The number of steps per environment per update."""

    max_iterations: int = MISSING
    """The maximum number of iterations."""

    empirical_normalization: bool = MISSING
    """Whether to use empirical normalization."""

    policy: RslRlDistillationStage2LatentStudentTeacherCfg = MISSING
    """The policy configuration."""

    algorithm: RslRlDistillationStage2LatentAlgorithmCfg = MISSING
    """The algorithm configuration."""

    clip_actions: float | None = None
    """The clipping value for actions. If ``None``, then no clipping is done.

    .. note::
        This clipping is performed inside the :class:`RslRlVecEnvWrapper` wrapper.
    """

    save_interval: int = MISSING
    """The number of iterations between saves."""

    experiment_name: str = MISSING
    """The experiment name."""

    run_name: str = ""
    """The run name. Default is empty string.

    The name of the run directory is typically the time-stamp at execution. If the run name is not empty,
    then it is appended to the run directory's name, i.e. the logging directory's name will become
    ``{time-stamp}_{run_name}``.
    """

    logger: Literal["tensorboard", "neptune", "wandb"] = "tensorboard"
    """The logger to use. Default is tensorboard."""

    neptune_project: str = "isaaclab"
    """The neptune project name. Default is "isaaclab"."""

    wandb_project: str = "isaaclab"
    """The wandb project name. Default is "isaaclab"."""

    resume: bool = False
    """Whether to resume. Default is False."""

    load_run: str = ".*"
    """The run directory to load. Default is ".*" (all).

    If regex expression, the latest (alphabetical order) matching run will be loaded.
    """

    load_checkpoint: str = "model_.*.pt"
    """The checkpoint file to load. Default is ``"model_.*.pt"`` (all).

    If regex expression, the latest (alphabetical order) matching file will be loaded.
    """
    checkpoint_path: str | None = None
    """The checkpoint file path to load. If specified, this will override load_run and load"""

@configclass
class G1FlatDistillationRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 40000
    save_interval = 2000
    experiment_name = "g1_flat_stage2_noraml_distill"
    empirical_normalization = True
    # checkpoint_path = "logs/rsl_rl/g1_flat/2025-10-22_18-24-25_Boxing_Skill_Policy/model_29999.pt"
    load_run = "logs/rsl_rl/g1_flat/stage1_20251106_1104boxingmotion"
    load_checkpoint = "model_29500.pt"
    policy: RslRlDistillationStudentTeacherCfg = RslRlDistillationStudentTeacherCfg(
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=0.01,
        noise_std_type="scalar",
    )
    
    algorithm: RslRlDistillationAlgorithmCfg = RslRlDistillationAlgorithmCfg(
        class_name="Distillation",
        num_learning_epochs=4,
        learning_rate=3e-4,
        gradient_length=1
    )
    
    

@configclass
class G1FlatDistillationStage2LatentRunnerCfg(RslRlDistillationRunnerCfg):
    """Configuration for the G1 flat distillation stage2 latent PPO runner."""

    num_steps_per_env = 24
    max_iterations = 40000
    save_interval = 2000
    experiment_name = "g1_flat_stage2_latent"
    empirical_normalization = True
    checkpoint_path = "logs/rsl_rl/g1_flat/stage1_20251227_01/model_24000.pt"
    
    policy: RslRlDistillationStage2LatentStudentTeacherCfg = RslRlDistillationStage2LatentStudentTeacherCfg(
        class_name="StudentTeacherStage2Latent",
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        encoder_hidden_dims=[512, 256, 128],
        prior_hidden_dims=[512, 256, 128],
        latent_dim=32,
        encoder_history_length=2,
        prior_history_length=10,
        activation="elu",
        init_noise_std=0.01,
        noise_std_type="scalar",
        normalize_z=True,
        prior_obs_w_latent=False,
    )
    """The policy configuration."""

    algorithm: RslRlDistillationStage2LatentAlgorithmCfg = RslRlDistillationStage2LatentAlgorithmCfg(
        class_name="DistillationStage2Latent",
        num_learning_epochs=4,
        learning_rate=5e-4,
        learning_rate_encoder=3e-4,
        learning_rate_prior=3e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        start_kl=0.01,
        end_kl=0.001,
        warmup_iters=3000,
        anneal_iters=6000,
        loss_type="L2",
        latent_reg=True,
        latent_ref_coef=0.005,
    )

@configclass
class G1FlatDistillationStage2InverseKLLatentRunnerCfg(RslRlDistillationRunnerCfg):
    """Configuration for the G1 flat distillation stage2 latent PPO runner."""

    num_steps_per_env = 24
    max_iterations = 40000
    save_interval = 2000
    experiment_name = "g1_flat_stage2_latent"
    empirical_normalization = True
    checkpoint_path = "logs/rsl_rl/g1_flat/stage1_20251106_1104boxingmotion/model_28000.pt"
    
    policy: RslRlDistillationStage2LatentStudentTeacherCfg = RslRlDistillationStage2LatentStudentTeacherCfg(
        class_name="StudentTeacherStage2Latent",
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        encoder_hidden_dims=[512, 256, 128],
        prior_hidden_dims=[512, 256, 128],
        latent_dim=32,
        encoder_history_length=2,
        prior_history_length=10,
        activation="elu",
        init_noise_std=0.01,
        noise_std_type="scalar",
        normalize_z=True,
        prior_obs_w_latent=False,
    )
    """The policy configuration."""

    algorithm: RslRlDistillationStage2LatentAlgorithmCfg = RslRlDistillationStage2LatentAlgorithmCfg(
        class_name="DistillationStage2Latent",
        num_learning_epochs=4,
        learning_rate=5e-4,
        learning_rate_encoder=3e-4,
        learning_rate_prior=3e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        start_kl=0.01,
        end_kl=0.001,
        warmup_iters=3000,
        anneal_iters=6000,
        loss_type="L2",
        latent_reg=True,
        latent_ref_coef=0.005,
        inverse_kl=True,
    )

@configclass
class G1FlatDistillationStage2LatentFSQRunnerCfg(RslRlDistillationRunnerCfg):
    """Configuration for the G1 flat distillation stage2 latent with FSQ."""

    num_steps_per_env = 24
    max_iterations = 40000
    save_interval = 2000
    experiment_name = "g1_flat_stage2_latent_fsq"
    empirical_normalization = True
    checkpoint_path = "logs/rsl_rl/g1_flat/stage1_20251106_1104boxingmotion/model_28000.pt"
    
    policy: RslRlDistillationStage2LatentStudentTeacherCfg = RslRlDistillationStage2LatentStudentTeacherCfg(
        class_name="StudentTeacherStage2Latent",
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        encoder_hidden_dims=[512, 256, 128],
        prior_hidden_dims=[512, 256, 128],
        latent_dim=32,
        encoder_history_length=2,
        prior_history_length=10,
        activation="elu",
        init_noise_std=0.01,
        noise_std_type="scalar",
        normalize_z=True,
        use_fsq=True,
        use_prior=True,
        # FSQ levels for 32-dim latent: mixed levels strategy
        # First 12 dims: higher levels for capturing main information
        # Remaining 20 dims: lower levels for fine details
        # Theoretical codebook size: 8^2 * 6^2 * 5^3 * 4^5 * 3^20 ≈ 10^6
        # But actual usage will be much smaller (~1-10% typically)
        fsq_levels=[8, 8, 6, 6, 5, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        prior_obs_w_latent=False,
    )
    """The policy configuration with FSQ enabled."""

    algorithm: RslRlDistillationStage2LatentAlgorithmCfg = RslRlDistillationStage2LatentAlgorithmCfg(
        class_name="DistillationStage2Latent",
        num_learning_epochs=4,
        learning_rate=5e-4,
        learning_rate_encoder=3e-4,
        learning_rate_prior=3e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        start_kl=0.01,
        end_kl=0.001,
        warmup_iters=2000,
        anneal_iters=5000,
        loss_type="L2",
        latent_reg=True,
        latent_ref_coef=0.005,
    )
    """The algorithm configuration."""    

@configclass
class G1FlatDistillationStage2LatentFSQNoPriorRunnerCfg(RslRlDistillationRunnerCfg):
    """Configuration for the G1 flat distillation stage2 latent with FSQ."""

    num_steps_per_env = 24
    max_iterations = 40000
    save_interval = 2000
    experiment_name = "g1_flat_stage2_latent_fsq_noprior"
    empirical_normalization = True
    checkpoint_path = "logs/rsl_rl/g1_flat/stage1_20251106_1104boxingmotion/model_28000.pt"
    
    policy: RslRlDistillationStage2LatentStudentTeacherCfg = RslRlDistillationStage2LatentStudentTeacherCfg(
        class_name="StudentTeacherStage2Latent",
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        encoder_hidden_dims=[512, 256, 128],
        prior_hidden_dims=[512, 256, 128],
        latent_dim=32,
        encoder_history_length=2,
        prior_history_length=10,
        activation="elu",
        init_noise_std=0.01,
        noise_std_type="scalar",
        normalize_z=False,
        use_fsq=True,
        use_prior=False,
        # FSQ levels for 32-dim latent: mixed levels strategy
        # First 12 dims: higher levels for capturing main information
        # Remaining 20 dims: lower levels for fine details
        # Theoretical codebook size: 8^2 * 6^2 * 5^3 * 4^5 * 3^20 ≈ 10^6
        # But actual usage will be much smaller (~1-10% typically)
        fsq_levels=[8, 8, 6, 6, 5, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        prior_obs_w_latent=False,
    )
    """The policy configuration with FSQ enabled."""

    algorithm: RslRlDistillationStage2LatentAlgorithmCfg = RslRlDistillationStage2LatentAlgorithmCfg(
        class_name="DistillationStage2Latent",
        num_learning_epochs=4,
        learning_rate=5e-4,
        learning_rate_encoder=3e-4,
        learning_rate_prior=3e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        start_kl=0.01,
        end_kl=0.001,
        warmup_iters=2000,
        anneal_iters=5000,
        loss_type="L2",
        latent_reg=False,
        latent_ref_coef=0.005,
    )
    """The algorithm configuration."""  

@configclass
class G1FlatDistillationStage2LatentGaussianNoPriorRunnerCfg(RslRlDistillationRunnerCfg):
    """Stage2 latent distillation without prior, encoder as VAE, KL to standard Gaussian."""

    num_steps_per_env = 24
    max_iterations = 40000
    save_interval = 2000
    experiment_name = "g1_flat_stage2_latent_gauss_noprior"
    empirical_normalization = True
    checkpoint_path = "logs/rsl_rl/g1_flat/stage1_20251106_1104boxingmotion/model_28000.pt"

    policy: RslRlDistillationStage2LatentStudentTeacherCfg = RslRlDistillationStage2LatentStudentTeacherCfg(
        class_name="StudentTeacherStage2Latent",
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        encoder_hidden_dims=[512, 256, 128],
        prior_hidden_dims=[512, 256, 128],
        latent_dim=32,
        encoder_history_length=2,
        prior_history_length=10,
        activation="elu",
        init_noise_std=0.01,
        noise_std_type="scalar",
        normalize_z=True,
        # No learnable prior network in the loss, but keep encoder as VAE.
        use_prior=False,
        encoder_vae=True,
        use_fsq=False,
        use_vq=False,
        prior_obs_w_latent=False,
    )

    algorithm: RslRlDistillationStage2LatentAlgorithmCfg = RslRlDistillationStage2LatentAlgorithmCfg(
        class_name="DistillationStage2Latent",
        num_learning_epochs=4,
        learning_rate=5e-4,
        learning_rate_encoder=3e-4,
        learning_rate_prior=3e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        start_kl=0.01,
        end_kl=0.001,
        warmup_iters=3000,
        anneal_iters=6000,
        loss_type="L2",
        latent_reg=True,
        latent_ref_coef=0.005,
        standard_gaussian_kl=True,
    )

@configclass
class G1FlatDistillationStage2LatentVQNoPriorRunnerCfg(RslRlDistillationRunnerCfg):
    """Stage2 latent distillation without prior, using VQ-VAE instead of FSQ."""

    num_steps_per_env = 24
    max_iterations = 40000
    save_interval = 2000
    experiment_name = "g1_flat_stage2_latent_vq_noprior"
    empirical_normalization = True
    checkpoint_path = "logs/rsl_rl/g1_flat/stage1_20251106_1104boxingmotion/model_28000.pt"

    policy: RslRlDistillationStage2LatentStudentTeacherCfg = RslRlDistillationStage2LatentStudentTeacherCfg(
        class_name="StudentTeacherStage2Latent",
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        encoder_hidden_dims=[512, 256, 128],
        prior_hidden_dims=[512, 256, 128],
        latent_dim=32,
        encoder_history_length=2,
        prior_history_length=10,
        activation="elu",
        init_noise_std=0.01,
        noise_std_type="scalar",
        normalize_z=False,
        use_prior=False,
        encoder_vae=False,  # deterministic encoder for VQ
        use_fsq=False,
        use_vq=True,
        vq_num_codes=512,
        vq_beta=0.25,
        prior_obs_w_latent=False,
        record_code=False,
    )

    algorithm: RslRlDistillationStage2LatentAlgorithmCfg = RslRlDistillationStage2LatentAlgorithmCfg(
        class_name="DistillationStage2Latent",
        num_learning_epochs=4,
        learning_rate=5e-4,
        learning_rate_encoder=3e-4,
        learning_rate_prior=3e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        start_kl=0.0,
        end_kl=0.0,
        warmup_iters=0,
        anneal_iters=0,
        loss_type="L2",
        latent_reg=False,
        latent_ref_coef=0.0,
        standard_gaussian_kl=False,
        vq_commit_coef=0.25,
        vq_codebook_coef=1.0,
    )
