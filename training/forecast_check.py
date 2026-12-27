"""Matched upgrade test on irregular maps. Exchange sides for each checkpoint."""
import csv
from datetime import datetime
import torch
from game.core import Arena
from game.config import ROOT
from agents.controllers import controller


def duel(seed,style,side,full):
    game = Arena(seed=seed)
    bots = [controller(style,seed+i,walls=game.walls) for i in (0,1)]
    bots[1-side].predictive = False
    evasions = 0
    while not game.done:
        moves = {i:b.act(game.observe(i,full_view=full)) for i,b in enumerate(bots)}
        evasions += bots[side].reason=="预判躲弹"
        game.step(moves)
    return [seed,style,side,full,game.winner,game.frame/60,evasions,game.tanks[side].hits,game.tanks[1-side].hits]


if __name__=="__main__":
    torch.set_num_threads(1)
    out = ROOT/"results"/datetime.now().strftime("forecast_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out,flush=True)
    with (out/"matches.csv").open("x",newline="") as f:
        w = csv.writer(f)
        w.writerow("seed style upgraded full winner seconds evasions new_hits old_hits".split())
        for s in range(811,823):
            for style in ("press","orbit"):
                for full in (True,False):
                    for side in (0,1):
                        w.writerow(duel(s,style,side,full))
            f.flush()
