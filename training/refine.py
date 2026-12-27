"""Fit shared action corrections by cross entropy search on paired local duels."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache

import numpy as np

from agents.controllers import RuleAgent
from agents.refined import RefinedAgent
from agents.patrol import PatrolAgent
from game.config import ROOT
from game.core import Arena

BASE = "v2_20261222_181226_969912"
SEEDS = (11,23,41)
STYLES = ("rule","chase","kite")
START = [0,2,3,0,1,.45,.9,.93,.85]
STD = [4,4,4,2,3,.3,.3,.23,.2]


def parent(seed):
    return ROOT/"models"/f"tactical_s{seed}_{BASE}"/"step_200704.npz"


@lru_cache(None)
def policy(seed, key):
    return (PatrolAgent if key == 'patrol' else RefinedAgent)(parent(seed))


def duel(job):
    seed, scene, style, side, params = job
    key = "patrol" if len(params)==5 else "residual"
    bot = policy(seed,key)
    bot.weights[key] = params
    arena = Arena(seed=scene)
    enemy = RuleAgent(scene+1,style,walls=arena.walls)
    while not arena.done:
        arena.step({side:bot.act(arena.observe(side)),1-side:enemy.act(arena.observe(1-side))})
    margin = arena.tanks[side].hp-arena.tanks[1-side].hp
    return int(arena.winner==side), int(arena.winner==-1), margin, arena.frame


def score(pool, candidates, scenes):
    jobs = [(s, scene, style, side, p) for p in candidates for s,scene in scenes
            for style in STYLES for side in (0,1)]
    data = np.array(list(pool.map(duel,jobs,chunksize=2))).reshape(len(candidates),-1,4)
    return data.sum(axis=1)


def train(patrol=False):
    key = "patrol" if patrol else "residual"
    revision = "v4" if patrol else "v3"
    name = datetime.now().strftime(revision+"_%Y%m%d_%H%M%S_%f")
    out = ROOT/"results"/name
    out.mkdir()
    print(out,flush=True)
    rng = np.random.default_rng(712)
    mean, std = np.array(START), np.array(STD)
    if patrol:
        mean, std = np.array([70,320,95,7,0]), np.array([36,70,80,3,.45])
    finalists = [mean]
    with ProcessPoolExecutor(10) as pool, (out/"search.csv").open("x",newline="") as f:
        w = csv.writer(f)
        w.writerow(["round","wins","draws","margin","frames","params","scenes"])
        for i in range(4 if patrol else 6):
            scenes = [(s,int(rng.integers(100000000))) for s in SEEDS for _ in range(2)]
            pop = rng.normal(mean,std,(12,len(mean)))
            pop[0] = mean
            if patrol:
                pop = np.clip(pop,[25,120,0,2,-1],[130,520,180,15,1])
            else:
                pop[:,5:] = np.clip(pop[:,5:], [0,0,.45,0],[1.3,1.5,1.6,1])
            stats = score(pool,pop,scenes)
            rank = stats @ [1,.45,.12,-.00001]
            elite = pop[rank.argsort()[-4:]]
            mean = elite.mean(0)
            std = .55*std+.45*elite.std(0)
            finalists.append(mean)
            for p,row in zip(pop,stats):
                w.writerow([i,*row,p.tolist(),scenes])
            f.flush()
            print(i,stats[:,0],flush=True)
        scenes = [(s,100008000+j) for s in SEEDS for j in range(8)]
        stats = score(pool,finalists,scenes)
        best = max(range(len(stats)),key=lambda k:tuple(stats[k,:3]))
        for p,row in zip(finalists,stats):
            w.writerow(["validation",*row,p.tolist(),scenes])
        print(stats,best,flush=True)
    def save(path,data):
        with path.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)
    save(out/"selection.json",dict(index=best,params=finalists[best].tolist(),validation=stats.tolist()))
    for s in SEEDS:
        path = parent(s)
        folder = ROOT/"models"/f"tactical_s{s}_{name}"
        folder.mkdir()
        dest = folder/path.name
        bot = policy(s,key)
        bot.weights[key] = finalists[best]
        np.savez(dest,**bot.weights)
        meta = json.loads(path.with_suffix(".json").read_text())
        meta.update(stage=key,revision=revision,parent=path.relative_to(ROOT).as_posix(),
                    selection="validation wins, draws, HP margin",search_games=1728 if patrol else 2592,
                    probe=bot.act(Arena(seed=41).observe(0)))
        save(dest.with_suffix(".json"),meta)
        save(folder/"config.json",meta)
        save(folder/"complete.json",dict(path=dest.relative_to(ROOT).as_posix(),steps=meta["steps"]))
    return out


if __name__ == "__main__":
    import sys
    train("--patrol" in sys.argv)
