import unittest
import math

import pygame as pg

from agents.controllers import controller, maze_graph
from game.art import arena, terrain
from game.config import H, W
from game.core import Arena, Bullet
from game.geometry import blocked


class MazeTests(unittest.TestCase):
    def test_irregular_spawns(self):
        for seed in range(100):
            g = Arena(seed=seed,team=True)
            self.assertNotEqual(set(g.walls), {(W-r,t,W-l,b) for l,t,r,b in g.walls})
            again = Arena(seed=seed,team=True,spawn_seed=seed+1)
            self.assertEqual(g.walls,again.walls)
            self.assertNotEqual(g.tanks,again.tanks)
            for i,t in enumerate(g.tanks):
                self.assertFalse(blocked(t.x,t.y,g.walls))
                for j,u in enumerate(g.tanks[:i]):
                    enemy = i%2 != j%2
                    self.assertGreaterEqual(math.hypot(t.x-u.x,t.y-u.y),340 if enemy else 100)
                    if enemy:
                        self.assertFalse(g.visible(i,u))

    def test_connected_and_reproducible(self):
        for seed in range(100):
            g = Arena("M", seed)
            self.assertEqual(g.walls, Arena("M", seed).walls)
            self.assertNotEqual(g.walls, Arena("M", seed + 1).walls)
            for t in g.tanks:
                self.assertFalse(blocked(t.x, t.y, g.walls))
            self.assertFalse(g.visible(0, g.tanks[1]))
            graph = maze_graph(g.walls)
            seen = set()
            todo = [(40, 40)]
            while todo:
                p = todo.pop()
                if p not in seen:
                    seen.add(p)
                    todo.extend(graph[p])
            self.assertEqual(len(seen), 96)

    def test_full_view_behind_wall(self):
        g = Arena("M", 41)
        surface = pg.Surface((W, H))
        background = terrain(g.layout, g.walls)
        for side in (0, 1):
            enemy = g.tanks[1 - side]
            bullet = Bullet(1 - side, enemy.x, enemy.y + 48, 0, 360)
            g.bullets = [bullet]
            self.assertFalse(g.visible(side, enemy))
            self.assertFalse(g.visible(side, bullet))
            # The local training observation still masks objects behind cover.
            self.assertFalse(g.observe(side)[9:15].any())
            self.assertFalse(g.observe(side)[23:].any())
            obs = g.observe(side, full_view=True)
            self.assertEqual((obs[14], obs[27]), (1, 1))
            arena(surface, g, side)
            for obj in (enemy, bullet):
                pos = (round(obj.x), round(obj.y))
                self.assertNotEqual(surface.get_at(pos), background.get_at(pos))

    def test_combat_around_cover(self):
        g = Arena("M", 41)
        bot = controller("rule", 42, "M", walls=g.walls)
        for _ in range(300):
            action = bot.act(g.observe(1, full_view=True))
            if not g.visible(1, g.tanks[0]):
                self.assertEqual(action % 2, 0)
            g.step({0: 2, 1: action})
            if g.done:
                break
        self.assertEqual(g.winner, 1)
