import unittest

from agents.controllers import controller
from agents.refined import RefinedAgent
from agents.patrol import PatrolAgent
import numpy as np
from agents.tactical import TacticalAgent
from game.core import Arena, decode
from game.view import candidates, title
from training.refine import parent
from training.train import check_saved


class RefinedTests(unittest.TestCase):
    def test_patrol_versions(self):
        choices = candidates(False)
        for prefix in ("巡逻 V4", "巡逻 PPO V5", "巡搜 V6"):
            models = [p for p in choices if title(p).startswith(prefix)]
            self.assertEqual(len(models), 3)
            for path in models:
                bot = check_saved(path)
                self.assertIsInstance(bot, PatrolAgent)
                for side in (0,1):
                    obs = Arena(seed=41).observe(side)
                    self.assertEqual(decode(bot.act(obs))[3], 0)
                    obs[14] = 1
                    obs[9] = .1 if side==0 else -.1
                    np.testing.assert_allclose(bot.act(obs), TacticalAgent.act(bot,obs))

    def test_search_breaks_stalemate(self):
        paths = [p for p in candidates(False) if title(p).startswith("巡搜 V6")]
        bots = [controller(p,41) for p in paths[:2]]
        game = Arena(seed=41)
        while not game.done and not any(t.shots for t in game.tanks):
            game.step({i:bot.act(game.observe(i)) for i,bot in enumerate(bots)})
        self.assertTrue(any(t.shots for t in game.tanks))

    def test_menu_and_reload(self):
        choices = candidates(False)
        self.assertIn(str(parent(11)), choices)
        self.assertIs(type(controller(parent(11),41)), TacticalAgent)
        models = [p for p in choices if title(p).startswith("战术 V3")]
        self.assertEqual(len(models), 3)
        for path in models:
            bot = check_saved(path)
            self.assertIsInstance(bot, RefinedAgent)
            arena = Arena(seed=41)
            obs = arena.observe(0)
            obs[9:15] = 0
            self.assertEqual(decode(bot.act(obs))[3], 0)
            obs[9:15] = [.12,0,0,0,1,1]
            obs[4:6] = [0,1]
            self.assertEqual(decode(bot.act(obs))[3], 1)
            obs[4:6] = [1,0]
            self.assertEqual(decode(bot.act(obs))[3], 0)
