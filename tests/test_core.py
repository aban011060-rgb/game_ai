import math
import tempfile
import unittest

from gymnasium.utils.env_checker import check_env

from envs.duel import DuelEnv
from envs.team import TeamEnv
from game.config import LIMIT
from game.core import MOVES, Arena, Bullet, decode, encode
from game.replay import Recording, replay


class Mechanics(unittest.TestCase):
    def test_actions(self):
        for i in range(30):
            x, y, r, f = decode(i)
            self.assertEqual(i, encode(MOVES.index((x, y)), r + 1, f))
        g = Arena()
        g.walls = ()
        t = g.tanks[0]
        initial_angle = t.angle
        g.step({0: [1, 1, 1, 0], 1: 2})
        self.assertAlmostEqual(math.hypot(t.vx, t.vy), 150)
        self.assertAlmostEqual(t.angle, (initial_angle+math.pi / 10) % math.tau)

    def test_thin_wall(self):
        g = Arena()
        g.walls = ()
        a, b = g.tanks
        a.x, b.x, b.y = 120, 840, a.y
        g.walls = ((479, a.y - 10, 480, a.y + 10),)
        g.bullets = [Bullet(0, 476, a.y, 360, 0)]
        self.assertFalse(g.observe(1)[9:15].any())
        self.assertFalse(g.observe(1)[23:].any())
        g.step({0: 2, 1: 2})
        self.assertEqual(len(g.bullets),1)
        self.assertEqual((g.bullets[0].x,g.bullets[0].vx),(446,-360))
        self.assertEqual(b.hp, 3)

    def test_simultaneous(self):
        for order in (0, 1):
            g = Arena()
            g.walls = ()
            a, b = g.tanks
            a.hp = b.hp = 1
            if order:
                a.x, b.x = b.x, a.x
            v = -360 if order else 360
            g.bullets = [
                Bullet(1, a.x + v / 18, a.y, -v, 0),
                Bullet(0, b.x - v / 18, b.y, v, 0),
            ]
            g.step({1: 2, 0: 2})
            self.assertEqual(
                (g.frame, g.winner, g.reward(0), g.reward(1)), (1, -1, 0, 0)
            )

    def test_win_reward(self):
        g = Arena()
        g.walls = ()
        b = g.tanks[1]
        b.hp = 1
        g.bullets = [Bullet(0, b.x - 18, b.y, 360, 0)]
        g.step({0: 2, 1: 2})
        self.assertEqual((g.reward(0), g.reward(1)), (12, -12))

    def test_collision(self):
        g = Arena()
        g.walls = ()
        a, b = g.tanks
        a.x, b.x = 120, 154
        b.y = a.y
        g.step({0: 26, 1: 20})
        self.assertEqual((a.x, b.x), (120, 154))
        a.x = 16
        for reward in (-0.02, 0):
            g.step({0: 20, 1: 2})
            self.assertEqual(g.reward(0), reward)

    def test_fire_timeout(self):
        g = Arena()
        g.walls = ()
        g.step({0: 3, 1: 2})
        self.assertEqual(g.tanks[0].shots, 1)
        g.step({0: 3, 1: 2})
        self.assertEqual(g.tanks[0].shots, 1)
        for _ in range(7):
            g.step({0: 3, 1: 2})
        self.assertEqual(g.tanks[0].shots, 2)
        env = DuelEnv()
        env.reset(seed=41)
        env.game.frame = LIMIT - 6
        env.game.tanks[1].hp = 2
        _, r, d, tr, _ = env.step(2)
        self.assertEqual((d, tr), (True, False))

    def test_tape(self):
        for seed in (41, 42):
            g = Arena(seed=seed)
            tape = Recording(g, ["test", "test"])
            while not g.done:
                g.step({0: 3, 1: 3})
                tape.append([3, 3], ["", ""])
            with tempfile.TemporaryDirectory() as folder:
                self.assertEqual(replay(tape.save(folder)).snapshot(), g.snapshot())

    def test_env(self):
        for continuous in (False, True):
            check_env(DuelEnv(continuous=continuous), skip_render_check=True)

    def test_team(self):
        env = TeamEnv()
        env.reset(seed=11)
        env.game.walls = ()
        for j in [1, 3]:
            t = env.game.tanks[j]
            t.hp = 1
            env.game.bullets.append(Bullet(j - 1, t.x - 18, t.y, 360, 0))
            obs, r, d, _, _ = env.step({k: 2 for k in env.agents})
            self.assertTrue(d[env.possible_agents[j]])
            self.assertEqual(r["blue_0"], 2 if j == 1 else 12)
            self.assertEqual(len(env.agents), 3 if j == 1 else 0)
            self.assertTrue(all(v.shape == (50,) for v in obs.values()))
