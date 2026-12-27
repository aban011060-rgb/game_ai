"""Verify a finished study without changing any of its source files."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pygame as pg
import torch

from game.compare import DEFAULT, SIZE, draw, highlights, seek
from game.config import ROOT, FPS, VERSION
from game.replay import replay
from training.study import models
from training.team import load_policy
from training.train import check_saved, write_json
from training.validate import interface, latency


def duel_tables(study, out):
    plan = json.loads((study / "plan.json").read_text())
    rows = pd.read_csv(study / "matches.csv")
    audit = pd.read_csv(study / "audit.csv")
    df = rows.merge(audit, on=["replay", "group", "hits", "shots"], validate="1:1")
    if len(df) != len(rows) or len(df) != len(audit) or not rows.replay.is_unique:
        raise ValueError("逐局记录与射击审计未一一对应")
    expected = {(g, s) for g in plan["groups"] for s in plan["seeds"]}
    expected.update({("rule", 0), ("random", 0)})
    if set(zip(df.group, df.training_seed)) != expected:
        raise ValueError("参赛组或训练种子不完整")
    protocol = json.loads((study / "test/protocol.json").read_text())
    scenarios = {(n, seed+i, o, k) for n, seed in enumerate(protocol["sets"], 1)
                 for i in range(protocol["scenes"]) for o in protocol["opponents"]
                 for k in protocol["sides"]}
    for _, part in df.groupby(["group", "training_seed"]):
        if (len(part) != len(scenarios) or
                set(zip(part.test_set, part.seed, part.opponent, part.side)) != scenarios):
            raise ValueError("场景或阵营不匹配")
    if not (df.visible_shots + df.obscured_shots == df.shots).all():
        raise ValueError("发射数不一致")
    df["won"] = df.winner == df.side
    df["tied"] = df.winner == -1
    if not ((df.won == (df.outcome == "win")) & (df.tied == (df.outcome == "draw"))
            & df.outcome.isin(["win", "draw", "loss"])).all():
        raise ValueError("胜负标签不一致")
    cross = df.pivot_table(index="group", columns="opponent", values="won", aggfunc="mean")
    cross.to_csv(out / "cross_win_rate.csv")
    groups = df.groupby("group")
    stats = groups.agg(games=("won", "size"), win=("won", "sum"), draw=("tied", "sum"),
                       hits=("hits", "sum"), shots=("shots", "sum"),
                       obscured=("obscured_shots", "sum"))
    stats["loss"] = stats.games - stats.win - stats.draw
    stats["obscured_rate"] = stats.obscured / stats.shots.where(stats.shots > 0)
    original = pd.read_csv(study / "summary.csv", index_col="group").sort_index()
    pd.testing.assert_frame_equal(stats[["games", "win", "draw", "loss", "hits", "shots"]],
                                  original[["games", "win", "draw", "loss", "hits", "shots"]])
    stats.to_csv(out / "shooting.csv")
    return len(df)


def teams(files, out):
    groups, scenes = [], None
    for file in files:
        rows = pd.read_csv(file)
        keys = set(zip(rows.seed, rows.side, rows.opponent))
        if len(keys) != len(rows) or (scenes is not None and keys != scenes):
            raise ValueError("双队场景未配对")
        scenes = keys
        model = ROOT / "models" / file.parent.parent.name
        cfg = json.loads((model / "config.json").read_text())
        load_policy(model / f"team_{cfg['steps']:06d}.pt")
        for row in rows.itertuples():
            g = replay(ROOT / row.replay)
            team = g.tanks[row.side::2]
            outcome = "draw" if g.winner == -1 else "win" if g.winner == row.side else "loss"
            if (not g.done or not g.team or g.seed != row.seed or g.winner != row.winner
                    or outcome != row.outcome or abs(g.frame / FPS - row.seconds) > 1e-6
                    or g.blocks[row.side] != row.blocks or sum(t.hits for t in team) != row.hits
                    or sum(t.shots for t in team) != row.shots):
                raise ValueError(row.replay)
        groups.append(rows.assign(shared=cfg["shared"]))
    both = pd.concat(groups)
    both.to_csv(out / "team_matches.csv", index=False)
    return len(both)


def review(study, team_files=()):
    torch.set_num_threads(1)
    out = ROOT / "results" / datetime.now().strftime("review_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out, flush=True)
    report = dict(version=VERSION, study=study.name, device="cpu",
                  matches=duel_tables(study, out))
    paths = {(g, s): path for g, s, path in models(study)}
    for path in paths.values():
        check_saved(path)
    report["models"] = [str(p.relative_to(ROOT)) for p in paths.values()]
    if team_files:
        report["team_matches"] = teams(team_files, out)
    report["latency"] = latency([paths["ppo", 11], paths["pool", 11]])
    report["ui"] = interface(out)
    pg.font.init()
    screen = pg.Surface(SIZE)
    index = []
    playlist = highlights(study)
    for i, case in enumerate(playlist, 1):
        panels = case.open()
        seek(panels, pg.K_h)
        draw(screen, panels, True, i, len(playlist))
        pg.image.save(screen, out / f"case_{i}.png")
        seek(panels, pg.K_END)
        for p in panels:
            index.append(dict(case=i, **p.row))
    pd.DataFrame(index).to_csv(out / "cases.csv", index=False)
    write_json(out / "report.json", report)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--teams", type=Path, nargs=2, default=[])
    args = parser.parse_args()
    review(args.study, args.teams)
