"""Paired validation only. Mask the fire bit of frozen discrete PPO when hidden."""
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from agents.controllers import RuleAgent
from game.config import ROOT, TEST_GROUPS, VALIDATION, walls_for
from game.replay import replay
from training.evaluate import match
from training.study import models
from training.train import check_saved, write_json


class VisibleFire:
    def __init__(self, agent):
        self.agent = agent

    def act(self, obs):
        action = self.agent.act(obs)
        self.reason = self.agent.reason
        if not obs[14] and action % 2:
            self.reason = "遮挡停火"
            return action - 1
        return action


def paired(model, training_seed, scenes, out):
    torch.set_num_threads(1)
    raw = check_saved(model)
    rows = []
    for scene in scenes:
        for style in ("rule", "chase", "kite"):
            for side in (0, 1):
                for treatment, agent in [("original", raw), ("visible", VisibleFire(raw))]:
                    enemy = RuleAgent(scene + 1, style, walls=walls_for("M", scene))
                    folder = out / str(training_seed) / treatment / "replays"
                    row = match("M", scene, [model, style][::1-2*side], folder,
                                [agent, enemy][::1-2*side])
                    game = replay(ROOT / row["replay"])
                    t = game.tanks[side]
                    if game.winner != row["winner"] or not game.done:
                        raise ValueError(row["replay"])
                    rows.append(dict(training_seed=training_seed, side=side, opponent=style,
                                     treatment=treatment, hits=t.hits, shots=t.shots,
                                     win=int(game.winner == side), draw=int(game.winner == -1),
                                     loss=int(game.winner == 1-side), **row))
    return rows


def run(study, count=5, first=VALIDATION + 1000):
    if first < VALIDATION or count < 1 or first + count > TEST_GROUPS[0]:
        raise ValueError("只允许在验证区间进行对照实验")
    out = ROOT / "results" / datetime.now().strftime("visible_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out, flush=True)
    paths = {s: p for group, s, p in models(study) if group == "ppo"}
    scenes = range(first, first+count)
    write_json(out / "plan.json", dict(study=study.name, group="ppo", training_seeds=list(paths),
               scenes=list(scenes), view="local", updates=False, change="clear fire bit if obs[14]==0"))
    with ProcessPoolExecutor(max_workers=3) as jobs:
        tasks = [jobs.submit(paired, path, s, scenes, out) for s, path in paths.items()]
        rows = pd.DataFrame([r for job in tasks for r in job.result()])
    rows.to_csv(out / "matches.csv", index=False, encoding="utf-8-sig")
    stats = rows.groupby("treatment")[["win", "draw", "loss", "hits", "shots"]].sum()
    stats["win_rate"] = stats.win / (stats.win + stats.draw + stats.loss)
    stats["accuracy"] = stats.hits / stats.shots.where(stats.shots > 0)
    stats.to_csv(out / "summary.csv")
    print(stats)
    return out


if __name__ == "__main__":
    from game.compare import DEFAULT
    run(DEFAULT)
