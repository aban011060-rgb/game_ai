import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
import pygame as pg

from agents.commander import Commander,Profile
from game.core import Arena
from game.replay import replay
from game.view import App


class ApiTest(unittest.TestCase):
    def test_duel(self):
        seen = []
        gate = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = body["model"]
                seen.append((model,self.headers["Authorization"],json.loads(body["messages"][1]["content"])["enemy"]))
                gate.wait(2)
                plan = dict(tactic="push" if model=="one" else "orbit",
                            flank="right",fire=model=="one",search="east")
                result = json.dumps(dict(choices=[dict(message=dict(content=json.dumps(plan)))])).encode()
                self.send_response(200)
                self.send_header("Content-Length",str(len(result)))
                self.end_headers()
                self.wfile.write(result)

        server = ThreadingHTTPServer(("127.0.0.1",0),Handler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(gate.set)
        url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        profiles = {"api:A":Profile(url,"one","test-key-a"),"api:B":Profile(url,"two","test-key-b")}
        with tempfile.TemporaryDirectory() as tmp:
            app = App(seed=41,replay_folder=Path(tmp))
            app.command("api")
            for v in (url,"one","test-key-a",url,"two","test-key-b"):
                with patch("game.api_settings.clipboard",return_value=v):
                    app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_v,mod=pg.KMOD_CTRL))
                app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_TAB,mod=0))
            app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_RETURN))
            self.assertEqual(app.profiles,profiles)
            app.full_view = False
            app.start()
            self.assertEqual(app.players,["api:A","api:B"])
            self.assertFalse(seen)
            for _ in range(24):
                app.advance([],False)
            self.assertEqual(app.g.frame,0)
            self.assertEqual(app.scores, {})
            self.assertTrue(all(b.pending for b in app.bots))
            gate.set()
            end = time.monotonic()+4
            while not all(not b.queue.empty() for b in app.bots) and time.monotonic()<end:
                time.sleep(.01)
            app.advance([],False)
            self.assertCountEqual(seen,[("one","Bearer test-key-a",None),("two","Bearer test-key-b",None)])
            self.assertEqual([b.policy.plan["tactic"] for b in app.bots],["push","orbit"])
            self.assertTrue(app.bots[1].goal)
            while app.mode=="play":
                app.advance([],False)
            self.assertNotIn("test-key",app.latest.read_text(encoding="utf8"))
            self.assertEqual(replay(app.latest).snapshot(),app.g.snapshot())
            self.assertEqual(app.g.tanks[1].shots,0)
            self.assertEqual(len(seen),2)

    def test_error(self):
        g = Arena()
        profile = Profile("https://example.invalid/chat/completions","test")
        bot = Commander(profile,g.walls,41)
        with patch("agents.commander.request_plan",side_effect=ValueError("HTTP 401")):
            bot.act(g.observe(0))
            end = time.monotonic()+2
            while bot.queue.empty() and time.monotonic()<end:
                time.sleep(.01)
            cmd = bot.act(g.observe(0))
            self.assertIn("401",bot.reason)
            self.assertEqual(cmd[3],0)
            self.assertIsNone(bot.policy.plan)
            self.assertEqual(bot.calls,1)
            self.assertEqual(bot.failed_requests,1)

    def test_timeout_after_valid_plan(self):
        g = Arena()
        profile = Profile("https://example.invalid/chat/completions","test")
        bot = Commander(profile,g.walls,41)
        bot.policy.plan = {"tactic":"push", "fire":True, "flank":"left"}
        bot.expiry = time.monotonic()+5
        bot.pending = True
        bot.sent = time.monotonic()-17
        for _ in range(5):
            bot.act(g.observe(0))
        self.assertEqual((bot.failed_requests,bot.fallbacks), (1,1))
        with self.assertRaises(ValueError):
            Profile("http://example.invalid","test")

    def test_no_silent_fallback_at_start(self):
        app = App(seed=81)
        app.profiles = {"api:A":Profile("https://example.invalid/chat/completions","test")}
        app.choices[2] = app.names.index("api:A")
        app.start()
        with patch("agents.commander.request_plan",side_effect=ValueError("HTTP 401")):
            for _ in range(100):
                app.advance([],False)
                if app.mode=="menu":
                    break
                time.sleep(.005)
        self.assertEqual(app.mode,"menu")
        self.assertIn("401",app.message)
        self.assertEqual(app.g.frame,0)
        self.assertEqual(app.scores, {})
