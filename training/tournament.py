"""Evaluate frozen final checkpoints in identical scenarios. Independent of training."""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from game.config import ROOT, TEST_GROUPS, VERSION
from training.evaluate import evaluate
from training.train import check_saved, write_json

STYLES = ("rule", "chase", "kite")


def series(folder, group, seed):
    import torch

    torch.set_num_threads(1)
    group_path = folder / f"{group}_{seed}.csv"
    if group_path.exists():
        return group_path.name
    if group in ("random", "rule"):
        candidate = group
    else:
        data = json.loads((folder.parent / f"model_{group}_{seed}.json").read_text())
        candidate = ROOT / data["path"]
        check_saved(candidate)
    rows = []
    for label, base in enumerate(TEST_GROUPS, 1):
        file = evaluate(candidate, opponents=STYLES, scenes=25, seed=base, final=True)
        with file.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rows.append(
                    dict(group=group, training_seed=seed, test_set=label, **row)
                )
    assert len(rows) == 300
    with group_path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return group_path.name


def tournament(study, workers=2, wait=False):
    study = Path(study)
    plan = json.loads((study / "plan.json").read_text())
    folder = study / "test"
    folder.mkdir(exist_ok=True)
    if not (folder / "protocol.json").exists():
        write_json(
            folder / "protocol.json",
            dict(
                version=VERSION,
                selection="last",
                steps=plan["steps"],
                sets=TEST_GROUPS,
                scenes=25,
                sides=[0, 1],
                opponents=STYLES,
                view="local",
                updates=False,
            ),
        )
    pending = [(g, s) for s in plan["seeds"] for g in plan["groups"]]
    deadline = time.monotonic() + 1800
    with ProcessPoolExecutor(max_workers=workers) as jobs:
        tasks = [jobs.submit(series, folder, g, 0) for g in ("random", "rule")]
        while pending:
            for group, seed in pending.copy():
                if not (study / f"model_{group}_{seed}.json").exists():
                    continue
                tasks.append(jobs.submit(series, folder, group, seed))
                pending.remove((group, seed))
            if pending:
                if not wait or time.monotonic() > deadline:
                    raise RuntimeError(f"尚未完成的模型 {pending}")
                for job in tasks:
                    if job.done():
                        job.result()
                time.sleep(5)
        for task in as_completed(tasks):
            print(task.result(), flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--wait", action="store_true")
    tournament(**vars(parser.parse_args()))
