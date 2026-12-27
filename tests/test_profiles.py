import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pygame as pg

from game.view import App
from game.profile_store import load_profiles


@unittest.skipUnless(os.name=="nt","Windows DPAPI")
class Persistence(unittest.TestCase):
    def test_relaunch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"models.json"
            app = App(profile_path=path)
            app.command("api")
            for v in ("https://example.invalid/chat/completions","alpha","fake-secret-a",
                      "https://example.org/chat/completions","beta","fake-secret-b"):
                with patch("game.api_settings.clipboard",return_value=v):
                    app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_v,mod=pg.KMOD_CTRL))
                app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_TAB,mod=0))
            app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_RETURN))
            saved = path.read_text(encoding="utf8")
            self.assertNotIn("fake-secret",saved)
            subprocess.run([sys.executable,"-c", """
from pathlib import Path
from game.view import App
import sys
a = App(profile_path=Path(sys.argv[1]))
assert a.profiles['api:A'].key=='fake-secret-a'
assert a.profiles['api:B'].key=='fake-secret-b'
assert a.choices[0]==0 and a.names[a.choices[2]]=='orbit'
assert all(slot in a.names for slot in a.profiles)
""",str(path)],check=True)
            app.command("api")
            app.settings.values[0]="https://other.invalid/chat/completions"
            app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_RETURN))
            self.assertEqual(app.mode,"settings")
            app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_ESCAPE))
            self.assertEqual(saved,path.read_text(encoding="utf8"))
            doc=json.loads(saved)
            doc["profiles"]["api:A"]["endpoint"]="https://other.invalid/chat/completions"
            path.write_text(json.dumps(doc))
            profiles,warning = load_profiles(path)
            self.assertEqual(list(profiles),["api:B"])
            self.assertTrue(warning)
            app.command("api")
            app.settings.values=[""]*6
            app.handle(pg.event.Event(pg.KEYDOWN,key=pg.K_RETURN))
            self.assertEqual(load_profiles(path),({},""))
            path.write_text("{")
            self.assertTrue(App(profile_path=path).message)
