"""Compare raw checkpoints with live game assistance on identical scenes."""
import csv
import sys
from datetime import datetime
from math import hypot
from functools import lru_cache

from agents.controllers import controller
from game.config import ROOT
from game.core import Arena, decode
from game.replay import Recording, replay


@lru_cache(None)
def raw(group):
    path = ROOT/f"models/{group}_s11_maze_20261222_145825/step_200704.zip"
    return controller(path,41),str(path)


def play(out, groups, seed, full, assist):
    game = Arena(seed=seed)
    bots,names = zip(*(raw(g) for g in groups))
    if assist:
        from agents.assist import AssistedAgent
        bots = [AssistedAgent(b,game.walls,seed+i) for i,b in enumerate(bots)]
    tape = Recording(game,names)
    tape.data.update(view="full" if full else "local", assisted=assist)
    still = [0,0]
    longest = [0,0]
    blocked = 0
    while not game.done:
        actions = [b.act(game.observe(i,full_view=full)) for i,b in enumerate(bots)]
        for i,t in enumerate(game.tanks):
            if decode(actions[i])[3] and not t.cd and not game.visible(i,game.tanks[1-i]):
                blocked += 1
        game.step(dict(enumerate(actions)))
        tape.append(actions,[b.reason for b in bots])
        for i,t in enumerate(game.tanks):
            still[i] = still[i]+1 if hypot(t.vx,t.vy)<1 else 0
            longest[i] = max(longest[i],still[i])
    path = tape.save(out/"replays")
    replay(path)
    return [*groups,seed,full,assist,game.frame/60,max(longest)/10,blocked,
            sum(t.shots for t in game.tanks),sum(t.hits for t in game.tanks),game.winner,str(path.relative_to(ROOT))]


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    out = ROOT/"results"/datetime.now().strftime("stuck_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out,flush=True)
    with (out/"matches.csv").open("x",newline="") as f:
        w = csv.writer(f)
        w.writerow("blue orange seed full assisted seconds longest_idle_s blocked shots hits winner replay".split())
        for seed in (41,42,43):
            for full in (True,False):
                for groups in (("ppo","dqn"),("dqn","dqn"),("ppo","ppo"),("continuous","pool")):
                    row = play(out,groups,seed,full,"--assist" in sys.argv)
                    w.writerow(row)
                    f.flush()
                    print(row[:-1],flush=True)
