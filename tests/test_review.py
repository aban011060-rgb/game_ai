import unittest
from unittest.mock import Mock

import numpy as np
import pygame as pg

from game.compare import DEFAULT, SIZE, cases, draw, highlights, seek
from game.view import App
from training.visibility import VisibleFire, run


class ViewModeTests(unittest.TestCase):
    def test_mask_only_fire(self):
        agent = Mock()
        masked = VisibleFire(agent)
        obs = np.zeros(38, dtype=np.float32)
        for visible in (0, 1):
            obs[14] = visible
            for action in range(30):
                agent.act.return_value = action
                self.assertEqual(masked.act(obs), action if visible else action & ~1)
        with self.assertRaises(ValueError):
            run(DEFAULT, first=200000000)

    def test_local_and_full(self):
        for full in (True, False):
            app = App(seed=41)
            app.change(0, 1)
            app.full_view = full
            app.start()
            self.assertEqual(app.recording.data["view"], "full" if full else "local")
            for i, bot in enumerate(app.bots):
                bot.act = Mock(return_value=2)
                bot.reason = "test"
            expected = [app.g.observe(i, full_view=full) for i in range(2)]
            app.advance([], False)
            for i, bot in enumerate(app.bots):
                np.testing.assert_array_equal(bot.act.call_args.args[0], expected[i])
            app.command("view")
            self.assertEqual(app.full_view, full)

    def test_missing_model(self):
        app = App(seed=41)
        app.names.append("missing.zip")
        app.choices[2] = len(app.names) - 1
        app.start()
        self.assertEqual(app.mode, "menu")
        self.assertIn("改选其他", app.message)
        app.choices[2] = 0
        app.start()
        self.assertEqual(app.mode, "play")


@unittest.skipUnless((DEFAULT / "matches.csv").exists(), "需要原始正式评测")
class ComparisonTests(unittest.TestCase):
    def test_matching(self):
        for left, right, n in [("pool", "ppo", 900), ("rule", "dqn", 900),
                               ("ppo", "random", 900), ("random", "rule", 300)]:
            items = cases(DEFAULT, left, right)
            self.assertEqual(len(items), n)
            for c in items:
                for k in ("side", "opponent", "seed"):
                    self.assertEqual(c.left[k], c.right[k])
        with self.assertRaises(ValueError):
            cases(DEFAULT, seed=0)

    def test_navigation(self):
        pg.font.init()
        screen = pg.Surface(SIZE)
        items = highlights(DEFAULT)
        self.assertEqual(len(items), 6)
        for item in items:
            panels = item.open()
            seek(panels, pg.K_RIGHT)
            expected = [p.g.snapshot() for p in panels]
            seek(panels, pg.K_LEFT)
            self.assertTrue(all(p.g.frame == 0 for p in panels))
            seek(panels, pg.K_RIGHT)
            self.assertEqual(expected, [p.g.snapshot() for p in panels])
            seek(panels, pg.K_h)
            draw(screen, panels, True)
            seek(panels, pg.K_END)
            for p in panels:
                self.assertTrue(p.g.done)
                self.assertEqual(p.g.snapshot(), p.data["final"])
            seek(panels, pg.K_LEFT)
            seek(panels, pg.K_RIGHT)
            self.assertTrue(all(p.g.done for p in panels))

