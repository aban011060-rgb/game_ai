import unittest
from unittest.mock import Mock
import numpy as np
import pygame as pg
from game.view import App

class PlayerMenu(unittest.TestCase):
    def test_rules(self):
        app=App(seed=1205)
        app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_h))
        self.assertEqual(app.mode,'rules')
        app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_ESCAPE))
        self.assertEqual(app.mode,'menu')
        self.assertEqual(app.rows[2][2],3)

    def test_live_full_view(self):
        for watch in (0,1):
            for i in range(3):
                app=App(seed=1205)
                app.choices=[watch,0,i,i]
                for key in (pg.K_v,pg.K_g):
                    app.handle(pg.event.Event(pg.KEYDOWN,key=key))
                app.start()
                self.assertEqual(app.mode,'play')
                self.assertTrue(app.assist)
                for bot in app.bots:
                    if bot:
                        bot.act=Mock(return_value=2)
                        bot.reason='test'
                expected=app.g.observe(1,full_view=True)
                self.assertTrue(expected[14])
                app.advance([0]*512,False)
                np.testing.assert_array_equal(expected,app.bots[1].act.call_args.args[0])
