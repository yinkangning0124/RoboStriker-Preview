import gymnasium as gym

from . import agents
from . import g1_vs_g1_env_cfg

##
# Register Gym environments.
##

gym.register(
    id="Combating-G1-v0",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsG1EnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Combat-Stage3",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsG1EnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3Cfg",
    },
)

gym.register(
    id="CombatSandbag-Stage3",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3Cfg",
    },
)

gym.register(
    id="CombatSandbag-Stage3-SMPLOLYMPICRewards",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg_SMPLREW,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3Cfg",
    },
)

gym.register(
    id="Combat-Stage3-SMPLOLYMPICRewards",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsG1EnvCfg_SMPLREW,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3Cfg",
    },
)

gym.register(
    id="Combat-Stage3-Selfplay",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsG1EnvCfg_SMPLREW,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3Cfg",
    },
)

gym.register(
    id="Combat-Stage3-FSQ",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsG1EnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3FSQCfg",
    },
)

gym.register(
    id="CombatSandbag-Stage3-FSQ",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3FSQCfg",
    },
)

gym.register(
    id="Combat-Stage3-VQ",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsG1EnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3VQCfg",
    },
)

gym.register(
    id="CombatSandbag-Stage3-VQ",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3VQCfg",
    },
)

gym.register(
    id="CombatSandbag-Stage3-VQ-SMPLOLYMPICRewards",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg_SMPLREW,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3VQCfg",
    },
)

gym.register(
    id="CombatSandbag-Stage3-VQIndex",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3VQIndexCfg",
    },
)

gym.register(
    id="CombatSandbag-Stage3-VQIndex-SMPLOLYMPICRewards",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg_SMPLREW,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3VQIndexCfg",
    },
)


gym.register(
    id="CombatSandbag-Stage3-VQIndex-KO",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg_KO,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3VQIndexCfg",
    },
)

gym.register(
    id="Combat-Stage3-Selfplay-BoxingRing",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsG1EnvCfg_SMPLREW_BoxingRing,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3Cfg",
    },
)

gym.register(
    id="CombatSandbag-Stage3-BoxingRing",
    entry_point="whole_body_tracking.tasks.combat.combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": g1_vs_g1_env_cfg.G1vsSandbagEnvCfg_SMPLREW_BoxingRing,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerStage3Cfg",
    },
)
