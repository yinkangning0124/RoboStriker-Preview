from gymnasium import spaces


from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg



class MotionCommandPolicy(MotionCommand):

    cfg: MotionCommandCfg

    @property
    def command_space(self) -> spaces.Space:
        """Command space, total bins or m_bin_count?"""

        return spaces.Discrete(self.total_bins)
    
    @property
    def observation_space(self) -> spaces.Space:
        raise NotImplementedError
    
    @property
    def termination_manager(self):
        return self._env.termination_managers[self.cfg.asset_name]
