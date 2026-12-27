import unittest
from unittest.mock import patch

import pygame as pg

from game.maze import maze
from game.replay import Recording
from game.view import FIELD, SIZE, App


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pg.display.init()
        pg.font.init()
        pg.display.set_mode(SIZE, pg.HIDDEN)
        pg.key.stop_text_input()

    @classmethod
    def tearDownClass(cls):
        pg.quit()

    def setUp(self):
        self.app = App(seed=41)
        self.app.draw()

    def press(self, key, **kwargs):
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=key, **kwargs))
        for event in pg.event.get(pg.KEYDOWN):
            self.app.handle(event)
        self.app.draw()

    def test_preview_and_start(self):
        a = self.app
        last = a.preview.walls
        for _ in range(5):
            pixels = pg.image.tobytes(a.s.subsurface((40, 201, 588, 392)), "RGB")
            self.press(pg.K_n)
            self.assertNotEqual(last, a.preview.walls)
            last = a.preview.walls
            self.assertNotEqual(
                pixels, pg.image.tobytes(a.s.subsurface((40, 201, 588, 392)), "RGB")
            )
        a.mouse = (500, 620)
        a.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1))
        self.assertNotEqual(last, a.preview.walls)
        self.press(pg.K_RETURN)
        self.assertEqual(a.preview.walls, a.g.walls)

    def check_new_game(self, previous):
        a = self.app
        self.assertEqual(a.mode, "play")
        self.assertEqual(a.g.frame, 0)
        self.assertNotEqual(a.g.walls, previous)
        self.assertEqual(a.g.walls, maze(a.seed))
        self.assertEqual(a.preview.walls, a.g.walls)
        self.assertEqual(a.recording.data["walls"], a.g.walls)
        self.assertTrue(all(bot is None or bot.walls == a.g.walls for bot in a.bots))
        self.assertFalse(a.g.bullets)
        self.assertTrue(all(t.hp == 3 for t in a.g.tanks))

    @patch.object(Recording, "save")
    def test_rematch_and_styles(self, save):
        a = self.app
        self.press(pg.K_RIGHT)
        self.press(pg.K_RETURN)
        self.assertEqual(a.players, ["orbit","rush"])
        initial = a.g.snapshot()
        walls = a.g.walls
        while a.mode == "play":
            a.advance([],False)
        self.press(pg.K_RETURN)
        self.assertEqual(a.g.walls,walls)
        self.assertNotEqual(initial,a.g.snapshot())
        self.assertEqual(a.preview.snapshot(),a.g.snapshot())

    @patch.object(Recording, "save")
    def test_play_pause_watch_and_result(self, save):
        a = self.app
        self.press(pg.K_RETURN)
        for _ in range(7):
            a.advance([0] * 512, True)
        walls = a.g.walls
        pixels = pg.image.tobytes(a.draw().subsurface(FIELD), "RGB")
        self.press(pg.K_n)
        self.check_new_game(walls)
        save.assert_called_once()
        self.assertNotEqual(pixels, pg.image.tobytes(a.s.subsurface(FIELD), "RGB"))
        self.press(pg.K_ESCAPE)
        self.assertEqual(a.mode, "paused")
        walls = a.g.walls
        self.press(pg.K_UNKNOWN, scancode=pg.KSCAN_N)
        self.check_new_game(walls)
        self.press(pg.K_ESCAPE)
        self.press(pg.K_m)
        self.press(pg.K_RIGHT)
        self.press(pg.K_RETURN)
        walls = a.g.walls
        self.press(pg.K_n)
        self.check_new_game(walls)
        self.assertIsNone(a.player)
        walls = a.g.walls
        for _ in range(5400):
            a.advance([], False)
            if a.mode == "end":
                break
        self.assertEqual(a.mode, "end")
        self.press(pg.K_n)
        self.check_new_game(walls)
