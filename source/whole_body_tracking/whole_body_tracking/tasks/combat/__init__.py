import gymnasium as gym

from .config.g1_vs_g1 import agents


gym.register(
    id="G1-Combat-Direct-v0",
    entry_point=f"{__name__}.g1_combat_env:HumanoidCombatEnv",
    disable_env_checker=True,
    kwargs=dict(
        env_cfg_entry_point=f"{__name__}.g1_combat_env_cfg:HumanoidCombatEnvCfg",
        rsl_rl_cfg_entry_point=f"{agents.__name__}.rsl_rl_ppo_cfg:G1PPORunnerCfg"
    )
)