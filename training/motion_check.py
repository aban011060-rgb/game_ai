"""Re-evaluate saved starts and measure physical motion, not just commands."""
import csv
import math
from datetime import datetime
from pathlib import Path
from agents.controllers import controller
from agents.assist import AssistedAgent
from game.config import ROOT
from game.core import Arena
from game.replay import Recording,load,replay
from training.stuck_check import raw


def metrics(path):
    g,data = load(path)
    old = [(0,0,0)]*2
    rev = flips = jitter = longest = 0
    still = [0,0]
    for step in data["steps"]:
        before = [(t.x,t.y,t.angle) for t in g.tanks]
        g.step(dict(enumerate(step["actions"])))
        for i,t in enumerate(g.tanks):
            x,y,a = before[i]
            dx,dy,da = t.x-x,t.y-y,math.remainder(t.angle-a,math.tau)
            u,v,w = old[i]
            rev += dx*u+dy*v < -.4*144
            flips += da*w < -.1*(math.pi/10)**2
            jitter += math.hypot(dx-u,dy-v)
            still[i] = still[i]+1 if math.hypot(dx,dy)<1 else 0
            longest = max(longest,still[i])
            old[i] = dx,dy,da
    assert g.snapshot()==data["final"]
    return [g.frame/60,len(data["steps"])*2,rev,flips,jitter/(2*len(data["steps"])),longest/10,sum(t.hits for t in g.tanks),g.winner,str(path.relative_to(ROOT))]


def run(out,g,names,full):
    bots = []
    for i,name in enumerate(names):
        if name in ("ppo","dqn"):
            b = AssistedAgent(raw(name)[0],g.walls,g.seed+i)
        else:
            b = controller(name,g.seed+i,walls=g.walls)
        bots.append(b)
    tape = Recording(g,names)
    tape.data.update(view="full" if full else "local",assisted=True)
    while not g.done:
        acts = [bot.act(g.observe(i,full_view=full)) for i,bot in enumerate(bots)]
        g.step(dict(enumerate(acts)))
        tape.append(acts,[b.reason for b in bots])
    return metrics(tape.save(out/"replays"))


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    out = ROOT/"results"/datetime.now().strftime("motion_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out,flush=True)
    with (out/"matches.csv").open("x",newline="") as f:
        w = csv.writer(f)
        w.writerow("group seed full seconds decisions reversals flips acceleration idle hits winner replay".split())
        for p in sorted((ROOT/"results/replays").glob("20261223_1537*.json")):
            g,d = load(p)
            if not d.get("assisted"):
                continue
            w.writerow(["before",g.seed,True,*metrics(p)])
            w.writerow(["after",g.seed,True,*run(out,g,["dqn","ppo"],True)])
        for names in (["press","orbit"],["rush","sniper"]):
            for seed in range(141,151):
                for full in (True,False):
                    for order in (names,names[::-1]):
                        w.writerow([names[0],seed,full,*run(out,Arena(seed=seed),order,full)])
                        f.flush()
