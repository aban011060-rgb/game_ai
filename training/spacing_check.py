"""Measure exchanges from first shot and spacing during direct line of sight."""
import csv
import math
from datetime import datetime
from itertools import permutations

import torch
from game.config import ROOT, FPS, COOLDOWN
from game.core import Arena
from game.geometry import wall_time
from agents.controllers import controller
from agents.assist import AssistedAgent


def sample(seed, pair):
    g = Arena(seed=seed)
    bots = []
    for i, name in enumerate(pair):
        if name == "dqn":
            path = ROOT / "models/dqn_s23_maze_20261222_145825/step_200704.zip"
            bot = AssistedAgent(controller(str(path), seed+i), g.walls, seed+i)
        else:
            bot = controller(name, seed+i, walls=g.walls)
        bots.append(bot)
    distances, hits = [], [[], []]
    first = None
    while not g.done:
        a,b = g.tanks
        if wall_time(a.x,a.y,b.x-a.x,b.y-a.y,g.walls)>1:
            distances.append(math.hypot(b.x-a.x,b.y-a.y))
        for e in g.step({i: bot.act(g.observe(i,full_view=True)) for i,bot in enumerate(bots)}):
            if e["kind"]=="fire" and first is None:
                first = e["frame"]
            if e["kind"]=="hit":
                hits[e["target"]].append(e["frame"])
    burst = any(len(h)==3 and h[-1]-h[0] <= FPS for h in hits)
    return [seed,*pair,g.winner,g.frame/FPS,(g.frame-first)/FPS if first else "",
            int(burst),len(distances),sum(d<100 for d in distances)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    path = ROOT/"results"/datetime.now().strftime(f"spacing_{COOLDOWN}_%Y%m%d_%H%M%S_%f.csv")
    print(path,flush=True)
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("seed blue orange winner seconds after_first_fire burst visible close".split())
        for seed in range(961,973):
            for pair in permutations(("orbit","rush","dqn"),2):
                writer.writerow(sample(seed,pair))
                f.flush()
