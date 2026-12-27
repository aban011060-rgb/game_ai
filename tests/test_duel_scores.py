import tempfile
import unittest
from unittest.mock import patch

from agents.commander import Profile
from game.config import LIMIT
from game.core import Arena, Bullet
from game.view import App, FrameClock, LOCAL_MODELS, Score
from game.replay import replay
import pygame as pg
from copy import deepcopy


class DuelTests(unittest.TestCase):
    def test_frame_pacing(self):
        clock = FrameClock()
        self.assertEqual([clock.steps(dt, False) for dt in (.015,.018)*20], [1]*40)
        self.assertLessEqual(clock.steps(.5, False), 2)
        clock.reset()
        self.assertEqual(sum(clock.steps(1/60, True) for _ in range(60)), 15)

    def test_player_input_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            app = App(seed=41, replay_folder=folder)
            app.choices[2] = 1
            app.start()
            keys = [0]*512
            t = app.g.tanks[0]
            x = t.x
            for key in (pg.K_d, pg.K_a, None):
                keys = [0]*512
                if key:
                    keys[key] = 1
                app.advance(keys, False)
                self.assertAlmostEqual(t.x, x + (2.5 if key == pg.K_d else 0))
            while app.mode == "play":
                app.advance(keys, False)
            self.assertEqual(app.scores[("player", "human")].games, 1)
            self.assertEqual(replay(app.latest).snapshot(), app.g.snapshot())
            app.command("replay")
            while app.mode == "play":
                app.advance([], False)
            self.assertEqual(app.scores[("player", "human")].games, 1)

    @patch("game.view.replay.Recording.save")
    def test_player_wins_on_both_sides(self, save):
        app = App(seed=41)
        app.choices[2] = 1
        for side in (0, 1):
            app.choices[1] = side
            app.start()
            app.advance([0]*512, False)
            app.g.tanks[1-side].hp = 1
            app.g.frame = LIMIT-1
            app.advance([0]*512, False)
            app.leave()
        self.assertEqual(app.scores[("player", "human")], Score(wins=2))
        self.assertEqual(app.scores[("local", "rush")], Score(losses=2))

    def test_projectile_edge_and_consumption(self):
        for owner in (0, 1):
            for reflected in (False, True):
                g = Arena()
                g.walls = ()
                target = g.tanks[1-owner]
                target.x = target.y = 100
                other = Bullet(owner, 10, 10, 360, 0)
                g.bullets = [Bullet(owner, 90, 119, 360, 0, reflected=reflected), other]
                g._shots()
                self.assertEqual(g.bullets, [other])
                self.assertEqual(g.ammo(owner), 4)
                g._shots()
                self.assertEqual(target.hp, 2)

    def test_session_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            app = App(seed=41, replay_folder=folder)
            self.assertEqual(app.scores, {})
            self.assertIn(len(LOCAL_MODELS), (2, 3))
            for mode in (1, 0, 1):
                app.change(0, 1)
                self.assertEqual(app.choices[0], mode)
                self.assertFalse(app.preview.team)
            app.start()
            while app.mode == "play":
                app.advance([], False)
            wins = deepcopy(app.scores)
            self.assertEqual(len(wins), 2)
            self.assertEqual(sum(s.wins for s in wins.values()), int(app.g.winner != -1))
            self.assertTrue(all(s.games == 1 for s in wins.values()))
            self.assertEqual(sum(s.losses for s in wins.values()), int(app.g.winner != -1))
            app.command("replay")
            while app.mode == "play":
                app.advance([], False)
            self.assertEqual(app.scores, wins)

    @patch("game.view.replay.Recording.save")
    def test_model_id_across_sides_and_slots(self, save):
        app = App(seed=41)
        app.profiles = {n: Profile("https://example.invalid/chat/completions", "example")
                        for n in ("api:A", "api:B")}
        with patch("game.view.Commander.poll"), patch("game.view.Commander.act", return_value=2):
            for side, slot in enumerate(("api:A", "api:B")):
                app.choices[1] = 1-side
                app.choices[2] = app.names.index(slot)
                app.start()
                app.bots[side].policy.plan = object()
                app.advance([0]*512, False)
                app.bots[side].failed_requests = 2
                app.bots[side].fallbacks = 1
                app.g.tanks[1-side].hp = 1
                app.g.frame = LIMIT-1
                app.advance([0]*512, False)
                app.advance([], False)
                self.assertEqual(app.scores[("API", "example")], Score(wins=side+1, failures=2*(side+1), fallbacks=side+1))
                self.assertEqual(app.scores[("player", "human")], Score(losses=side+1))
                app.command("menu")
            app.start()
            app.bots[1].policy.plan = object()
            app.advance([0]*512, False)
            app.g.frame = LIMIT-1
            app.advance([0]*512, False)
            self.assertEqual(app.g.winner, -1)
            self.assertEqual(app.scores[("API", "example")], Score(wins=2, draws=1, failures=4, fallbacks=2))
            self.assertEqual(app.scores[("player", "human")], Score(losses=2, draws=1))
            self.assertEqual(app.scores[("API", "example")].rate, "66.7%")
