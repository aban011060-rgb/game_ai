"""Reconstruct line of sight and turret alignment from action tapes, offline only."""
import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.config import ROOT
from game.replay import load, verify


def inspect(row):
    g, tape = load(ROOT / row["replay"])
    i = int(row["side"])
    me, other = g.tanks[i], g.tanks[1-i]
    seen = ready = aligned = blocked = fired = aimed = moving = 0
    first = None
    errors = 0.
    for s in tape["steps"]:
        fire = any(e["actor"] == i and e["kind"] == "fire" for e in s["events"])
        if g.visible(i, other):
            seen += 1
            if first is None:
                first = g.frame / 60
            angle = math.atan2(other.y-me.y, other.x-me.x)
            err = abs(math.degrees(math.remainder(angle-me.angle, math.tau)))
            errors += err
            ready += int(me.cd == 0)
            aligned += int(err < 8)
            fired += int(fire)
            aimed += int(fire and err < 8)
        else:
            blocked += int(fire)
        x,y = me.x,me.y
        g.step(dict(enumerate(s["actions"])))
        moving += int(math.hypot(me.x-x,me.y-y) >= 1)
        verify(g, s)
    if (g.snapshot() != tape["final"] or me.shots != blocked+fired or
            me.shots != int(row["shots"]) or me.hits != int(row["hits"])
            or g.winner != int(row["winner"]) or not g.done):
        raise ValueError(row["replay"])
    return dict(group=row["group"], train=row["training_seed"], replay=row["replay"],
                steps=len(tape["steps"]), seen=seen, first=first, moving=moving,
                angle_sum=errors, ready=ready, aligned=aligned, blocked=blocked,
                visible_fire=fired, aimed=aimed, hits=me.hits, shots=me.shots)


def analyze(file, out, workers=5):
    import pandas as pd
    with file.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    with ProcessPoolExecutor(max_workers=workers) as jobs:
        df = pd.DataFrame(jobs.map(inspect, rows, chunksize=12))
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out/"decisions.csv", index=False, mode="x")
    grouped = df.groupby("group")
    total = grouped.sum(numeric_only=True)
    metrics = pd.DataFrame(dict(games=grouped.size(), never_seen=grouped["first"].apply(lambda x:x.isna().sum()),
        median_first_s=grouped["first"].median(), visible_frac=total.seen/total.steps,
        immobile_frac=1-total.moving/total.steps, visible_error_deg=total.angle_sum/total.seen,
        aligned_frac=total.aligned/total.seen, blocked_frac=total.blocked/total.shots,
        visible_fire=total.visible_fire, aimed_shots=total.aimed, aimed_frac=total.aimed/total.visible_fire,
        hits=total.hits, shots=total.shots))
    metrics.to_csv(out/"diagnosis.csv",mode="x")
    print(metrics.round(4).to_string())
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    parser.add_argument("out",type=Path)
    analyze(**vars(parser.parse_args()))
