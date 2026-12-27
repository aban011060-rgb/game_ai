"""Local 1v1. Warm-start three action components, then optimize movement with PPO."""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.controllers import RuleAgent
from agents.tactical import FORMAT, GUN_DIM, MOVE_DIM, TacticalAgent, command, features, forward
from game.config import ROOT, VERSION, TRAIN_LIMIT, VALIDATION, REWARDS
from game.core import Arena
from training.expert import label
from training.train import write_json

STYLES = ("rule", "chase", "kite")
SEEDS = (11, 23, 41)
ROLLOUT = 2048
WARMUP = 32768
BUDGET = 200704
TEMP = 2.5
CHECK = (WARMUP, 90112, 147456, BUDGET)
VAL_START = VALIDATION + 3000
VAL_COUNT = 10


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                         nn.Tanh(), nn.Linear(hidden, outputs))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.move = mlp(MOVE_DIM, 32, 1)
        self.gun = mlp(GUN_DIM, 48, 2)
        self.critic = mlp(38, 64, 1)

    def export(self):
        return {k: v.detach().numpy() for k, v in self.state_dict().items()
                if not k.startswith("critic.")}


def imitate(policy, examples, epochs, stage, log):
    m, g, a, turn, fire = [torch.from_numpy(np.asarray(col)) for col in zip(*examples)]
    turn, fire = turn.float(), fire.float()
    opt = torch.optim.Adam(policy.parameters(), lr=.003 if stage==1 else .001)
    for epoch in range(epochs):
        for idx in torch.randperm(len(m)).split(256):
            logits = policy.move(m[idx]).squeeze(-1)
            aim, trigger = policy.gun(g[idx]).unbind(-1)
            loss = (F.cross_entropy(logits, a[idx]) + 10*F.mse_loss(aim, turn[idx])
                    + F.binary_cross_entropy_with_logits(trigger, fire[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            idx = slice(-4096, None)
            aim, trigger = policy.gun(g[idx]).unbind(-1)
            acc = (policy.move(m[idx]).squeeze(-1).argmax(-1) == a[idx]).float().mean()
            log.writerow([stage, epoch+1, len(m), float(acc), float((aim-turn[idx]).abs().mean()),
                          float(((trigger>0)==fire[idx].bool()).float().mean())])


def advantages(reward, done, values, gamma=.99, lam=.95):
    adv = np.zeros(len(reward), dtype=np.float32)
    carry = 0.
    for i in reversed(range(len(adv))):
        discount = 0. if done[i] else gamma
        carry = reward[i] - values[i] + discount*(values[i+1]+lam*carry)
        adv[i] = carry
    return torch.from_numpy(adv)


def update(policy, opt, trace, last):
    move, obs, action, old, rewards, terminal = [np.asarray(col) for col in zip(*trace)]
    m = torch.from_numpy(move)
    x = torch.from_numpy(obs)
    a = torch.from_numpy(action)
    logp = torch.tensor(old,dtype=torch.float32)
    with torch.no_grad():
        values = policy.critic(torch.cat([x,torch.from_numpy(last)[None]])).flatten()
        adv = advantages(rewards, terminal, values.numpy())
        target = adv + values[:-1]
        adv = (adv-adv.mean())/(adv.std()+1e-8)
    losses = []
    for _ in range(4):
        for j in torch.randperm(len(trace)).split(128):
            dist = torch.distributions.Categorical(logits=policy.move(m[j]).squeeze(-1)/TEMP)
            ratio = (dist.log_prob(a[j])-logp[j]).exp()
            actor = -torch.minimum(ratio*adv[j], ratio.clamp(.8,1.2)*adv[j]).mean()
            critic = F.mse_loss(policy.critic(x[j]).flatten(),target[j])
            loss = actor+.5*critic-.004*dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
    return np.mean(losses)


def save(policy, cfg, folder, step):
    path = folder/f"step_{step:06d}.npz"
    with path.open("xb") as f:
        np.savez(f, **policy.export())
    probe = Arena(seed=41).observe(0)
    m, g = features(probe)
    with torch.no_grad():
        turn, fire = policy.gun(torch.from_numpy(g))
        action = command(policy.move(torch.from_numpy(m)).argmax(),turn,fire>0)
    meta = dict(cfg, stage="imitation" if step == WARMUP else "ppo", steps=step, probe=action)
    write_json(path.with_suffix(".json"),meta)
    agent = TacticalAgent(path)
    np.testing.assert_allclose(agent.act(probe),action,atol=1e-5)
    return path


def validate(path, step, writer):
    agent = TacticalAgent(path)
    scores = []
    for scene in range(VAL_START, VAL_START+VAL_COUNT):
        for style in STYLES:
            for side in (0,1):
                game = Arena(seed=scene)
                other = RuleAgent(scene+1,style,walls=game.walls)
                while not game.done:
                    game.step({side:agent.act(game.observe(side)),1-side:other.act(game.observe(1-side))})
                t = game.tanks[side]
                writer.writerow([step,scene,style,side,game.winner,t.hits,t.shots,game.frame])
                scores.append(int(game.winner==side))
    return sum(scores)


def train(seed, study, budget=BUDGET):
    if budget < WARMUP or budget%ROLLOUT:
        raise ValueError("预算须不小于 32768 且为 2048 的倍数")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = Policy()
    run = f"tactical_s{seed}_{study}"
    dest, logs = ROOT/"models"/run, ROOT/"logs"/run
    dest.mkdir(exist_ok=False)
    logs.mkdir(exist_ok=False)
    cfg = dict(algo="tactical", policy=FORMAT, version=VERSION, maps=["M"], seed=seed, steps=budget,
               obs=38, continuous=True, view="local", device="cpu", train_limit=TRAIN_LIMIT,
               actions="eight headings, regressed turret speed, binary trigger", reward=REWARDS,
               imitation=[24576,8192], epochs=[18,12], styles=STYLES, selection="last",
               ppo=dict(gamma=.99, gae_lambda=.95, clip=.2, epochs=4, batch=128,
                        temperature=TEMP, rollout=ROLLOUT, movement_lr=.00025, critic_lr=.001,
                        entropy=.004, freeze="gun"), torch=torch.__version__, numpy=np.__version__)
    write_json(dest/"config.json",cfg)
    start = time.perf_counter()
    game = None
    examples = []
    opt = torch.optim.Adam([dict(params=policy.move.parameters(),lr=.00025),
                            dict(params=policy.critic.parameters(),lr=.001)])
    with (logs/"steps.csv").open("x",newline="") as fs, (logs/"validation.csv").open("x",newline="") as fv, \
         (logs/"imitation.csv").open("x",newline="") as fi, (logs/"updates.csv").open("x",newline="") as fu:
        steps,valid,bc,updates = map(csv.writer,(fs,fv,fi,fu))
        steps.writerow(["step","scene","side","opponent","win","hit","contact","winner","visible","shot"])
        valid.writerow(["step","scene","opponent","side","winner","hits","shots","frames"])
        bc.writerow(["stage","epoch","examples","move_acc","turn_mae","fire_acc"])
        updates.writerow(["step","loss","reward","move_change","val_wins","elapsed"])
        for base in range(0,budget,ROLLOUT):
            trace = []
            weights = policy.export()
            for n in range(base+1,base+ROLLOUT+1):
                if game is None or game.done:
                    scene = int(rng.integers(TRAIN_LIMIT))
                    game = Arena(seed=scene)
                    side = int(rng.integers(2))
                    style = STYLES[rng.integers(3)]
                    other = RuleAgent(scene+1,style,walls=game.walls)
                obs = game.observe(side)
                m,g = features(obs)
                if n<=WARMUP:
                    expert = label(m,g)
                    examples.append((m,g,*expert))
                if n<=24576:
                    move,turn,fire = expert
                    if rng.random()<.08:
                        move = int(rng.integers(8))
                        turn = rng.uniform(-1,1)
                else:
                    logits = forward(weights,"move",m).ravel()/TEMP
                    turn,trigger = forward(weights,"gun",g)
                    fire = trigger>0
                    if n<=WARMUP:
                        move = logits.argmax()
                    else:
                        probs = np.exp(logits-logits.max())
                        probs /= probs.sum()
                        move = int(rng.choice(8,p=probs))
                        logp = np.log(probs[move])
                game.step({side:command(move,turn,fire),1-side:other.act(game.observe(1-side))})
                parts = game.reward_parts(side)
                reward = sum(parts.values())
                if n>WARMUP:
                    trace.append((m,obs,move,logp,reward,game.done))
                shot = int(any(e["actor"]==side and e["kind"]=="fire" for e in game.events))
                steps.writerow([n,scene,side,style,*parts.values(),game.winner,int(obs[14]),shot])
            loss = change = wins = mean = None
            if n in (24576,WARMUP):
                stage = 1 if n==24576 else 2
                imitate(policy,examples,cfg["epochs"][stage-1],stage,bc)
                fi.flush()
                if stage==2:
                    examples.clear()
                    game = None
            elif trace:
                before = policy.move[0].weight.detach().clone()
                loss = update(policy,opt,trace,game.observe(side))
                change = float((policy.move[0].weight.detach()-before).norm())
                mean = np.mean([t[4] for t in trace])
            if n in CHECK or n==budget:
                path = save(policy,cfg,dest,n)
                wins = validate(path,n,valid)
                fv.flush()
            updates.writerow([n,loss,mean,change,wins,round(time.perf_counter()-start,2)])
            fs.flush()
            fu.flush()
            if wins is not None or n%32768==0:
                print(run,n,wins,round(time.perf_counter()-start,1),flush=True)
    write_json(dest/"complete.json",dict(path=path.relative_to(ROOT).as_posix(),steps=n))
    return str(path.relative_to(ROOT))


def launch():
    study = datetime.now().strftime("v2_%Y%m%d_%H%M%S_%f")
    folder = ROOT/"results"/study
    folder.mkdir()
    write_json(folder/"plan.json",dict(seeds=SEEDS,budget=BUDGET,warmup=WARMUP,selection="last",
        validation=[VAL_START,VAL_COUNT],checkpoints=CHECK,opponents=STYLES,
        original=[200000000,300000000],unseen=[400000000,500000000],scenes_per_set=25,sides=[0,1]))
    print(folder,flush=True)
    with ProcessPoolExecutor(max_workers=3) as jobs:
        tasks = {s:jobs.submit(train,s,study) for s in SEEDS}
        for seed, job in tasks.items():
            write_json(folder/f"model_tactical_{seed}.json",
                       dict(group="tactical",seed=seed,path=job.result()))
    return folder


if __name__ == "__main__":
    launch()
