"""Continue PPO from a patrol checkpoint. Only combat decisions update the actor."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from agents.controllers import RuleAgent
from agents.patrol import PatrolAgent
from agents.tactical import features, forward, command
from game.config import ROOT, TRAIN_LIMIT
from game.core import Arena
from training.refine import SEEDS, STYLES


def fit(source, name, seed):
    import torch
    from training.tactical import Policy, TEMP, ROLLOUT, update
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    path = ROOT/"models"/f"tactical_s{seed}_{source}"/"step_200704.npz"
    bot = PatrolAgent(path)
    model = Policy()
    for k, v in model.named_parameters():
        if k in bot.weights:
            v.data.copy_(torch.from_numpy(bot.weights[k]))
    opt = torch.optim.Adam([dict(params=model.move.parameters(),lr=.00018),
                            dict(params=model.critic.parameters(),lr=.001)])
    run = f"tactical_s{seed}_{name}"
    dest = ROOT/"models"/run
    dest.mkdir()
    game = None
    count = 0
    with (ROOT/"results"/name/f"updates_{seed}.csv").open("x",newline="") as f:
        w = csv.writer(f)
        w.writerow(["combat_steps","total_steps","loss","reward","weight_change"])
        for i in range(16):
            weights = model.export()
            bot.weights.update(weights)
            trace = []
            while len(trace)<ROLLOUT:
                if game is None or game.done:
                    scene = int(rng.integers(TRAIN_LIMIT))
                    game = Arena(seed=scene)
                    side = int(rng.integers(2))
                    other = RuleAgent(scene+1,rng.choice(STYLES),walls=game.walls)
                obs = game.observe(side)
                active = bool(obs[14] or obs[27])
                if active:
                    m,g = features(obs)
                    logits = forward(weights,"move",m).ravel()/TEMP
                    probs = np.exp(logits-logits.max())
                    probs /= probs.sum()
                    a = int(rng.choice(8,p=probs))
                    turn,fire = forward(weights,"gun",g)
                    action = command(a,turn,fire>0)
                else:
                    action = bot.act(obs)
                game.step({side:action,1-side:other.act(game.observe(1-side))})
                count += 1
                if active:
                    nxt = game.observe(side)
                    end = game.done or not (nxt[14] or nxt[27])
                    trace.append((m,obs,a,np.log(probs[a]),game.reward(side),end))
            before = model.move[0].weight.detach().clone()
            loss = update(model,opt,trace,game.observe(side))
            w.writerow([(i+1)*ROLLOUT,count,loss,sum(r[4] for r in trace),
                        float((model.move[0].weight.detach()-before).norm())])
            f.flush()
    bot.weights.update(model.export())
    steps = 200704+16*ROLLOUT
    new = dest/f"step_{steps:06d}.npz"
    np.savez(new,**bot.weights)
    meta = json.loads(path.with_suffix(".json").read_text())
    meta.update(revision="v5",stage="combat_ppo",steps=steps,total_new_decisions=count,
                parent=path.relative_to(ROOT).as_posix(),selection="last",combat_steps=16*ROLLOUT)
    meta["ppo"]["movement_lr"] = .00018
    for p in [new.with_suffix(".json"),dest/"config.json"]:
        p.write_text(json.dumps(meta,indent=2))
    (dest/"complete.json").write_text(json.dumps(dict(path=new.relative_to(ROOT).as_posix(),steps=steps)))
    print(seed,count,flush=True)


if __name__ == "__main__":
    name = datetime.now().strftime("v5_%Y%m%d_%H%M%S_%f")
    out = ROOT/"results"/name
    out.mkdir()
    print(out,flush=True)
    with ProcessPoolExecutor(3) as pool:
        tasks = [pool.submit(fit,Path(sys.argv[1]).name,name,s) for s in SEEDS]
        for task in tasks:
            task.result()
