"""Repeatable paired duel runs, usable from Jupyter or python -m training.study."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

from game.config import ROOT
from training.train import check_saved, train, write_json

GROUPS = {
    "dqn": dict(algo="dqn"),
    "ppo": dict(algo="ppo"),
    "pool": dict(algo="ppo", pool=True),
    "continuous": dict(algo="ppo", continuous=True),
}
SEEDS = (11, 23, 41)
BUDGET = 98 * 2048


def one(group, seed, steps, study):
    run = f"{group}_s{seed}_{study}"
    path = train(**GROUPS[group], steps=steps, seed=seed, run=run)
    check_saved(path)
    return str(path.relative_to(ROOT))


def launch(steps=BUDGET, seeds=SEEDS, workers=4, groups=tuple(GROUPS)):
    study = datetime.now().strftime("maze_%Y%m%d_%H%M%S")
    out = ROOT / "results" / study
    out.mkdir()
    plan = dict(steps=steps, seeds=list(seeds), groups=list(groups), workers=workers)
    write_json(out / "plan.json", plan)
    print(out, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as jobs:
        tasks = {
            jobs.submit(one, g, s, steps, study): (g, s) for s in seeds for g in groups
        }
        for job in as_completed(tasks):
            g, s = tasks[job]
            path = job.result()
            write_json(out / f"model_{g}_{s}.json", dict(group=g, seed=s, path=path))
            print(path, flush=True)
    return out


def models(folder):
    for file in sorted(folder.glob("model_*.json")):
        data = json.loads(file.read_text(encoding="utf8"))
        yield data["group"], data["seed"], ROOT / data["path"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=BUDGET)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=4)
    launch(**vars(parser.parse_args()))
