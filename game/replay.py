"""Decision log with substep event timestamps and deterministic playback checks."""

import json
from datetime import datetime
from pathlib import Path

from .config import FPS, ROOT, VERSION
from .core import Arena


class Recording:
    def __init__(self, game, names):
        self.game = game
        self.data = dict(
            version=VERSION,
            ricochet=game.ricochet,
            speed=game.speed,
            fire_interval=game.fire_interval,
            bullet_life=game.bullet_life,
            bullet_radius=game.bullet_radius,
            self_damage=game.self_damage,
            generator="mirror" if game.legacy else "irregular",
            spawn_seed=game.spawn_seed,
            map=game.layout,
            team=game.team,
            walls=game.walls,
            seed=game.seed,
            initial=game.snapshot(),
            players=list(map(str, names)),
            steps=[],
        )

    def append(self, actions, reasons):
        self.data["steps"].append(
            dict(
                actions=actions,
                reasons=reasons,
                events=self.game.events,
                hp=[t.hp for t in self.game.tanks],
                frame=self.game.frame,
            )
        )

        if self.game.move_changes:
            self.data["steps"][-1]["moves"] = self.game.move_changes

    def save(self, folder=ROOT / "results" / "replays"):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
        self.data.update(
            final=self.game.snapshot(),
            aborted=not self.game.done,
            seconds=self.game.frame / FPS,
        )
        with path.open("x", encoding="utf8") as f:
            f.write(json.dumps(self.data, ensure_ascii=False, separators=(",", ":")))
        return path


def latest_maze():
    for path in sorted((ROOT / "results" / "replays").glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            if (
                data.get("map") == "M"
                and data.get("version") == VERSION
                and not data.get("team")
                and not data.get("aborted")
            ):
                return path
        except (OSError, ValueError):
            continue
    return None


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    if data["version"] != VERSION:
        raise ValueError("回放版本不一致")
    return initial_arena(data), data


def initial_arena(data):
    game = Arena(seed=data["seed"], team=data.get("team", False),
                 legacy=data.get("generator","mirror")=="mirror",
                 spawn_seed=data.get("spawn_seed"))
    game.speed = data.get("speed", 120)
    game.fire_interval = data.get("fire_interval", FPS // 10)
    game.bullet_life = data.get("bullet_life", 7 * FPS)
    game.bullet_radius = data.get("bullet_radius", 0)
    game.ricochet = data.get("ricochet",False)
    game.self_damage = data.get("self_damage",False)
    saved = tuple(map(tuple, data["walls"]))
    if data["map"] == "M":
        if saved != game.walls:
            raise ValueError("回放迷宫不一致")
    else:
        # Archived recordings are self-contained. No fixed layouts are selectable.
        game.layout = "archive"
        game.walls = saved
    if game.snapshot() != data["initial"]:
        raise ValueError("初始状态不匹配")
    return game


def verify(game, step):
    if (
        step["frame"] != game.frame
        or step["events"] != game.events
        or step["hp"] != [t.hp for t in game.tanks]
    ):
        raise ValueError(f"回放在第 {game.frame} 帧不一致")


def playback_tick(game, step):
    for frame, side, x, y in step.get("moves", ()):
        if game.frame == frame:
            game.change_move(side, x, y)
    game.tick()


def replay(path, draw=None):
    game, data = load(path)
    for step in data["steps"]:
        game.begin({i: a for i, a in enumerate(step["actions"]) if a is not None})
        while game.frame < step["frame"]:
            playback_tick(game, step)
            if draw:
                draw(game)
        verify(game, step)
    if data["final"] != game.snapshot():
        raise ValueError("回放结局不一致")
    return game
