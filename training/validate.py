"""Repeatable smoke checks. Uses reproducible maze seeds."""

import json
import platform
import time
from datetime import datetime
from importlib.metadata import version

import numpy as np
from pettingzoo.test import parallel_api_test

from agents.controllers import RuleAgent
from envs.duel import DuelEnv
from envs.team import TeamEnv
from game.config import ROOT, VERSION
from game.core import Arena
from game.replay import replay
from training.train import check_saved


def random_games():
    env = DuelEnv("random")
    env.action_space.seed(41)
    counts = [0, 0, 0]
    steps = 0
    for seed in range(100):
        obs, _ = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        while True:
            obs, r, done, tr, info = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs) and np.isfinite(r) and not tr
            steps += 1
            if done:
                counts[info["winner"]] += 1
                break
    return dict(
        seeds=[0, 99],
        action_seed=41,
        steps=steps,
        blue=counts[0],
        orange=counts[1],
        draw=counts[-1],
    )


def latency(models=None):
    g = Arena("M", 41)
    bots = ([check_saved(path) for path in models] if models else
            [RuleAgent(i, walls=g.walls) for i in (41, 42)])
    times = []
    for _ in range(1050):
        start = time.perf_counter()
        actions = {i: b.act(g.observe(i)) for i, b in enumerate(bots)}
        times.append((time.perf_counter() - start) * 1000)
        g.step(actions)
        if g.done:
            g.reset("M", 41)
    return dict(
        players=[str(p.relative_to(ROOT)) for p in models] if models else ["rule", "rule"],
        map="M",
        seed=41,
        samples=1000,
        p50_ms=float(np.percentile(times[50:], 50)),
        p95_ms=float(np.percentile(times[50:], 95)),
        p99_ms=float(np.percentile(times[50:], 99)),
    )


def interface(folder):
    import pygame as pg

    from game.view import SIZE, App, FrameClock

    pg.display.init()
    pg.font.init()
    try:
        screen = pg.display.set_mode(SIZE, pg.HIDDEN)
        app = App(seed=41, replay_folder=folder / "ui_replays")
        app.latest = None
        pg.image.save(app.draw(), folder / "menu.png")
        keys = [0] * 512
        keys[pg.K_d] = 1
        app.mouse = (801, 389)
        app.start()
        for _ in range(45):
            app.advance(keys, True)
        assert app.g.tanks[0].shots == 2 and app.g.tanks[0].x > app.preview.tanks[0].x
        pg.image.save(app.draw(), folder / "play.png")
        app.handle(pg.event.Event(pg.KEYDOWN, key=pg.K_ESCAPE))
        before = app.g.snapshot()
        for _ in range(12):
            app.advance(keys, True)
        assert app.g.snapshot() == before
        app.command("pause")
        keys[pg.K_d] = 0
        while app.mode == "play":
            app.advance(keys, False)
        assert app.mode == "end"
        saved = app.latest
        expected = app.g.snapshot()
        assert replay(saved).snapshot() == expected
        app.command("start")
        assert app.g.frame == 0 and app.g.seed == 41
        app.command("replay")
        clock = FrameClock()
        start = time.perf_counter()
        while app.mode == "play":
            pg.event.pump()
            app.advance(keys, False)
            screen.blit(app.draw(), (0, 0))
            pg.display.flip()
            clock.tick()
        elapsed = time.perf_counter() - start
        assert app.mode == "end" and app.g.snapshot() == expected
        pg.image.save(app.draw(), folder / "end.png")
        return dict(
            map="M",
            seed=41,
            mode="simulated keyboard vs rule, hidden playback",
            frames=app.g.frame,
            wall_seconds=elapsed,
            fps=app.g.frame / elapsed,
            replay=str(saved.relative_to(ROOT)),
            pause=True,
            restart=True,
        )
    finally:
        pg.quit()


def main():
    folder = ROOT / "results" / datetime.now().strftime("checks_%Y%m%d_%H%M%S")
    folder.mkdir()
    parallel_api_test(TeamEnv(), num_cycles=1000)
    report = dict(
        version=VERSION,
        python=platform.python_version(),
        device="cpu",
        packages={
            p: version(p)
            for p in ("pygame", "gymnasium", "torch", "stable-baselines3", "pettingzoo")
        },
        team="parallel_api_test passed",
        latency=latency(),
        ui=interface(folder),
        models=[],
    )
    for path in sorted((ROOT / "models").glob("*/step_*.zip")):
        check_saved(path)
        report["models"].append(str(path.relative_to(ROOT)))
    report["random"] = random_games()
    report["validated_replays"] = 0
    for path in (ROOT / "results").glob("*/*/replays/*.json"):
        assert replay(path).done
        report["validated_replays"] += 1
    print(folder, report)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
