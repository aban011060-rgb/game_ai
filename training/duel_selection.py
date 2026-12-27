"""Round robin under live duel rules, using the default full view."""
import csv
from itertools import permutations
from datetime import datetime

import torch
from game.config import ROOT
from game.core import Arena
from agents.controllers import controller
from agents.assist import AssistedAgent


def duel(seed, pair):
    game = Arena(seed=seed)
    bots = []
    for i, name in enumerate(pair):
        if name.startswith(("ppo_", "dqn_")):
            path = ROOT / "models" / f"{name}_maze_20261222_145825" / "step_200704.zip"
            bot = AssistedAgent(controller(str(path), seed+i), game.walls, seed+i)
        else:
            bot = controller(name, seed+i, walls=game.walls)
        bots.append(bot)
    while not game.done:
        game.step({i: bot.act(game.observe(i, full_view=True)) for i, bot in enumerate(bots)})
    return pair[game.winner] if game.winner >= 0 else "draw"


if __name__ == "__main__":
    torch.set_num_threads(1)
    path = ROOT / "results" / datetime.now().strftime("duel5_%Y%m%d_%H%M%S_%f.csv")
    print(path, flush=True)
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "blue", "orange", "winner"])
        for seed in range(921, 933):
            for pair in permutations(("press", "orbit", "rush", "sniper", "ppo_s11", "ppo_s23", "ppo_s41", "dqn_s11", "dqn_s23", "dqn_s41"), 2):
                writer.writerow([seed, *pair, duel(seed, pair)])
                f.flush()

