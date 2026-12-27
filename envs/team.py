import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from game.config import TRAIN_LIMIT
from game.core import Arena


class TeamEnv(ParallelEnv):
    metadata = {"name": "arena_team_v1", "render_modes": [], "is_parallelizable": True}
    possible_agents = ["blue_0", "orange_0", "blue_1", "orange_1"]

    def __init__(self, shared=True):
        self.shared = shared
        self.obs = spaces.Box(-1.0, 1.0, (50,), np.float32)
        self.actions = spaces.Discrete(30)
        self.rng = np.random.default_rng()

    def observation_space(self, agent):
        return self.obs

    def action_space(self, agent):
        return self.actions

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opts = options or {}
        self.game = Arena(
            opts.get("map", "M"),
            int(opts.get("scene", self.rng.integers(TRAIN_LIMIT))),
            True,
        )
        self.agents = self.possible_agents.copy()
        return {k: self.game.observe(i) for i, k in enumerate(self.agents)}, {
            k: {} for k in self.agents
        }

    def step(self, actions):
        ids = {k: self.possible_agents.index(k) for k in self.agents}
        self.game.step({i: actions[k] for k, i in ids.items()})
        obs = {k: self.game.observe(i) for k, i in ids.items()}
        rewards = {k: self.game.reward(i, self.shared) for k, i in ids.items()}
        end = {k: self.game.done or self.game.tanks[i].hp == 0 for k, i in ids.items()}
        trunc = {k: False for k in ids}
        infos = {
            k: dict(winner=self.game.winner, blocks=self.game.blocks[i % 2])
            for k, i in ids.items()
        }
        self.agents = [k for k in ids if not end[k]]
        return obs, rewards, end, trunc, infos
