"""Smoke test for irregular arenas and the two spectator styles."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import csv
import math
from agents.controllers import controller
from game.config import ROOT
from game.core import Arena, decode
from game.replay import Recording,replay


def play(job):
    out,seed,side,full = job
    g = Arena(seed=seed)
    names = ["rush","sniper"][::1-2*side]
    bots = [controller(name,seed+i,walls=g.walls) for i,name in enumerate(names)]
    tape = Recording(g,names)
    tape.data["view"] = "full" if full else "local"
    distance = [[],[]]
    while not g.done:
        actions = [b.act(g.observe(i,full_view=full)) for i,b in enumerate(bots)]
        for i,t in enumerate(g.tanks):
            e = g.tanks[1-i]
            dx,dy = e.x-t.x,e.y-t.y
            if g.visible(i,e) and math.hypot(dx,dy)>85 and not g.observe(i)[27]:
                vx,vy = decode(actions[i])[:2]
                distance[i^side].append((vx*dx+vy*dy)/math.hypot(dx,dy))
        g.step(dict(enumerate(actions)))
        tape.append(actions,[b.reason for b in bots])
    path = tape.save(out/'replays'/f"{seed}_{side}_{int(full)}")
    replay(path)
    return [seed,side,full,g.winner,g.frame/60,g.tanks[side].shots,g.tanks[1-side].shots,
            *[sum(v)/len(v) if v else None for v in distance],str(path.relative_to(ROOT))]


if __name__ == "__main__":
    out = ROOT/'results'/datetime.now().strftime('irregular_%Y%m%d_%H%M%S_%f')
    out.mkdir()
    print(out,flush=True)
    with ProcessPoolExecutor(6) as pool, (out/'matches.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed','rush_side','full','winner','seconds','rush_shots','sniper_shots','rush_approach','sniper_approach','replay'])
        w.writerows(pool.map(play,[(out,s,i,v) for s in range(41,66) for i in (0,1) for v in (True,False)]))
