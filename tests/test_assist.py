import unittest
from unittest.mock import Mock,patch

from agents.assist import AssistedAgent
from game.core import Arena,decode
from game.view import App


class AssistanceTests(unittest.TestCase):
    def test_rapid_reversals(self):
        from agents.motion import MotionFilter
        from math import hypot
        smoother = MotionFilter()
        x = y = r = 0.
        for sign in [1,-1]*20:
            a,b,t,fire = smoother.apply([sign,0,sign,0])
            self.assertLessEqual(hypot(a-x,b-y),.461)
            self.assertLessEqual(abs(t-r),.451)
            x,y,r = a,b,t

    def test_blind_fire_and_no_motion(self):
        for full in (True, False):
            for action in (3,[0,0,0,1]):
                game = Arena(seed=41)
                bot = AssistedAgent(Mock(act=Mock(return_value=action)), game.walls,41)
                start = game.tanks[0].x,game.tanks[0].y
                for _ in range(10):
                    cmd = bot.act(game.observe(0,full_view=full))
                    if not game.visible(0,game.tanks[1]):
                        self.assertEqual(decode(cmd)[3],0)
                    game.step({0:cmd,1:2})
                self.assertNotEqual(start,(game.tanks[0].x,game.tanks[0].y))

    @patch("game.view.controller")
    def test_toggle(self, factory):
        app = App(seed=41)
        app.names.append("example.zip")
        app.choices[2] = len(app.names)-1
        app.start()
        self.assertIsInstance(app.bots[1],AssistedAgent)
        self.assertTrue(app.recording.data["assisted"])
        app.leave()
        app.command("assist")
        app.start()
        self.assertIs(app.bots[1],factory.return_value)
        self.assertFalse(app.recording.data["assisted"])
