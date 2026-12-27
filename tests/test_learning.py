import unittest
from unittest.mock import Mock

import numpy as np
import pygame as pg
import torch

from game.view import App
from training.team import TeamPolicy, advantages, update
from training.train import Pool, preserve_rng


class LearningTests(unittest.TestCase):
    def test_pool(self):
        rng = Mock()
        pool = Pool()
        pool.paths = ["early", "latest"]
        rng.random.return_value = 0.55
        pool.steps = 49999
        self.assertEqual(pool(rng), "rule")
        pool.steps = 50000
        self.assertEqual(pool(rng), "latest")
        rng.random.return_value = 0.1
        self.assertEqual(pool(rng), "rule")
        rng.random.return_value = 0.9
        rng.integers.return_value = 0
        self.assertEqual(pool(rng), "early")
        pool.paths = ["latest"]
        self.assertEqual(pool(rng), "rule")

    def test_rng_isolation(self):
        torch.manual_seed(41)
        before = torch.get_rng_state()
        with preserve_rng():
            torch.rand(8)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_gae_stops_at_death(self):
        trace = [
            (None, 0, 0, 1.0, 2.0, False),
            (None, 0, 0, 3.0, 8.0, True),
            (None, 0, 0, 0.0, 100.0, False),
        ]
        result = advantages(trace, 10.0, gamma=0.5, lam=1.0)
        self.assertEqual([r[-1] for r in result], [6.0, 8.0, 105.0])

    def test_team_update(self):
        torch.set_num_threads(1)
        model = TeamPolicy()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        rows = [
            (np.ones(50, dtype=np.float32), i, -3.4, i - 1, i + 1) for i in range(3)
        ]
        before = model.actor.weight.detach().clone()
        loss, count = update(model, optimizer, rows, 1)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(count, 1)
        self.assertFalse(torch.equal(before, model.actor.weight))

    def test_reverse_mode_wraps_to_duel(self):
        pg.font.init()
        a = App(seed=11)
        a.change(0, -1)
        a.draw()
        self.assertEqual(len(a.preview.tanks), 2)
        a.start()
        for _ in range(20):
            a.advance([], False)
        a.draw()
        self.assertEqual(len(a.actions), 2)
        self.assertEqual(a.g.frame, 20)
