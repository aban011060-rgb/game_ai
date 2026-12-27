import gymnasium as gym
import numpy as np

from agents.controllers import controller
from game.config import TRAIN_LIMIT
from game.core import Arena


class DuelEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, opponent="rule", continuous=False, maps=("M",), sampler=None):
        self.maps, self.opponent, self.sampler = maps, opponent, sampler
        self.frozen = {}
        self.action_space = (
            gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
            if continuous
            else gym.spaces.Discrete(30)
        )
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (38,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        self.side = int(opts.get("side", self.np_random.integers(2)))
        layout = str(opts.get("map", self.np_random.choice(self.maps)))
        scene = int(opts.get("scene", self.np_random.integers(TRAIN_LIMIT)))
        self.game = Arena(layout, scene)
        self.name = self.sampler(self.np_random) if self.sampler else self.opponent
        if str(self.name).endswith(".zip"):
            if self.name not in self.frozen:
                from training.train import preserve_rng

                with preserve_rng():
                    self.frozen[self.name] = controller(self.name, scene, layout)
            self.bot = self.frozen[self.name]
        else:
            self.bot = controller(self.name, scene, layout)
        self.info = dict(
            side=self.side, map=layout, scene=scene, opponent=str(self.name)
        )
        return self.game.observe(self.side), self.info.copy()

    def step(self, action):
        i = self.side
        events = self.game.step(
            {i: action, 1 - i: self.bot.act(self.game.observe(1 - i))}
        )
        parts = self.game.reward_parts(i)
        info = dict(**self.info, events=events, winner=self.game.winner, parts=parts)
        return self.game.observe(i), sum(parts.values()), self.game.done, False, info
