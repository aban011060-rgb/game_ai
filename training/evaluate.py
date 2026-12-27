import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter

from agents.controllers import controller
from game.config import FPS, ROOT, TEST_GROUPS, VALIDATION, walls_for
from game.core import Arena, decode
from game.replay import Recording


def match(layout, seed, names, folder, agents=None):
    g = Arena(layout, seed)
    tape = Recording(g, names)
    tape.data["view"] = "local"
    bots = agents or [
        controller(name, seed + i, layout, walls=g.walls)
        for i, name in enumerate(names)
    ]
    idle, turns = [0, 0], [0, 0]
    times = []
    first = None
    while not g.done:
        start = perf_counter()
        actions = [bot.act(g.observe(i)) for i, bot in enumerate(bots)]
        times.append((perf_counter() - start) * 1000)
        for i, act in enumerate(actions):
            x, y, r, _ = decode(act)
            idle[i] += int(abs(x) + abs(y) < 0.01)
            turns[i] += int(abs(r) > 0.01)
        positions = [(round(t.x), round(t.y)) for t in g.tanks]
        g.step(dict(enumerate(actions)))
        if not first and any(e["kind"] == "fire" for e in g.events):
            first = positions
        tape.append(actions, [bot.reason for bot in bots])
    replay = tape.save(folder)
    a, b = g.tanks
    return dict(
        map=layout,
        seed=seed,
        blue=names[0],
        orange=names[1],
        blue_hits=a.hits,
        orange_hits=b.hits,
        blue_shots=a.shots,
        orange_shots=b.shots,
        blue_idle=idle[0] / len(times),
        orange_idle=idle[1] / len(times),
        blue_turn=turns[0] / len(times),
        orange_turn=turns[1] / len(times),
        first_fire=first,
        decision_p95_ms=sorted(times)[int(0.95 * len(times))],
        seconds=g.frame / FPS,
        winner=g.winner,
        replay=str(replay.relative_to(ROOT)),
    )


def evaluate(
    candidate="rule",
    maps=("M",),
    opponents=("rule", "chase", "kite"),
    scenes=2,
    seed=VALIDATION,
    final=False,
):
    if tuple(maps) != ("M",):
        raise ValueError("只支持随机迷宫，请通过 seed 和 scenes 指定评测场景")
    if scenes < 1 or (not final and seed + scenes > TEST_GROUPS[0]):
        raise ValueError("场景数必须为正，保留场景只允许正式评测使用")
    if final and (seed not in TEST_GROUPS or scenes != 25):
        raise ValueError("正式评测每个保留种子区间使用前 25 个场景")
    run = Path(candidate).parent.name or str(candidate)
    folder = ROOT / "results" / run / f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    path = folder / "matches.csv"
    frozen = controller(candidate, seed) if str(candidate).endswith((".zip", ".npz")) else None
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = None
        for layout in maps:
            for opponent in opponents:
                for scene in range(seed, seed + scenes):
                    for side in (0, 1):
                        names = [candidate, opponent]
                        bots = [
                            frozen or controller(candidate, scene, layout),
                            controller(
                                opponent,
                                scene + 1,
                                layout,
                                walls=walls_for(layout, scene),
                            ),
                        ]
                        row = match(
                            layout,
                            scene,
                            names[::-1] if side else names,
                            folder / "replays",
                            bots[::-1] if side else bots,
                        )
                        row.update(
                            side=side,
                            opponent=opponent,
                            outcome="draw"
                            if row["winner"] == -1
                            else "win"
                            if row["winner"] == side
                            else "loss",
                        )
                        if not writer:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
    return path


def summarize(path):
    import pandas as pd

    df = pd.read_csv(path)
    for k in ("shots", "hits"):
        df[k] = df["blue_" + k].where(df.side == 0, df["orange_" + k])
    for name in ("win", "loss", "draw"):
        df[name] = (df.outcome == name).astype(int)
    out = df.groupby(["map", "opponent"])[
        ["win", "draw", "loss", "hits", "shots"]
    ].sum()
    out["win_rate"] = out.win / out[["win", "draw", "loss"]].sum(axis=1)
    out["accuracy"] = out.hits / out.shots.replace(0, float("nan"))
    return out
