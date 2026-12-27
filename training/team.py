"""Shared-parameter PPO on parallel 2v2 rollouts. Each living agent owns a GAE trace."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from agents.controllers import RuleAgent
from envs.team import TeamEnv
from game.config import FPS, ROOT, TRAIN_LIMIT, VALIDATION, VERSION
from game.replay import Recording
from training.train import write_json


class TeamPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(50, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh()
        )
        self.actor = nn.Linear(128, 30)
        self.critic = nn.Linear(128, 1)

    def forward(self, x):
        h = self.features(x)
        return Categorical(logits=self.actor(h)), self.critic(h).squeeze(-1)


def load_policy(path):
    path = Path(path)
    meta = json.loads((path.parent / "config.json").read_text(encoding="utf8"))
    if (meta["version"], meta["obs"], meta["actions"]) != (VERSION, 50, 30):
        raise ValueError("双队策略版本或空间不匹配")
    model = TeamPolicy()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def advantages(trace, bootstrap, gamma=0.99, lam=0.95):
    """One trajectory at a time. Death and match termination both stop returns."""
    result = []
    gae = 0.0
    for obs, action, logp, value, reward, done in reversed(trace):
        discount = 0.0 if done else gamma
        gae = reward + discount * bootstrap - value + discount * lam * gae
        result.append((obs, action, logp, gae, gae + value))
        bootstrap = value
    return result[::-1]


def update(net, opt, rows, epochs):
    obs, actions, logp, adv, returns = zip(*rows)
    obs = torch.from_numpy(np.stack(obs))
    actions = torch.tensor(actions, dtype=torch.long)
    old, adv, target = [
        torch.tensor(x, dtype=torch.float32) for x in (logp, adv, returns)
    ]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    losses = []
    for _ in range(epochs):
        for idx in torch.randperm(len(rows)).split(64):
            dist, values = net(obs[idx])
            ratio = (dist.log_prob(actions[idx]) - old[idx]).exp()
            policy = -torch.minimum(
                ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]
            ).mean()
            critic = (values - target[idx]).square().mean()
            loss = policy + 0.5 * critic - 0.01 * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
    return float(np.mean(losses)), len(losses)


def rules(env, side):
    g = env.game
    return {
        name: RuleAgent(g.seed + i // 2, layout="M", walls=g.walls)
        for i, name in enumerate(env.possible_agents)
        if i % 2 != side
    }


def train_team(shared=True, steps=8192, seed=11, rollout=2048, epochs=4):
    if min(steps, rollout, epochs) <= 0 or steps % rollout:
        raise ValueError("训练步数需要是正整数个采样批次")
    kind = "shared" if shared else "individual"
    run = f"team_{kind}_s{seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    dest, log = ROOT / "models" / run, ROOT / "logs" / run
    dest.mkdir()
    log.mkdir()
    cfg = dict(
        version=VERSION,
        seed=seed,
        shared=shared,
        obs=50,
        actions=30,
        net=[128, 128],
        steps=steps,
        rollout=rollout,
        epochs=epochs,
        opponent="rule",
        reward=dict(win=10, hit=2),
        gamma=0.99,
        gae_lambda=0.95,
        clip=0.2,
        entropy=0.01,
        lr=0.0003,
        view="local",
        unit="team_ticks",
    )
    write_json(dest / "config.json", cfg)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = TeamEnv(shared)
    net = TeamPolicy()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    env.agents = []
    with (
        (log / "updates.csv").open("x", newline="") as f,
        (log / "episodes.csv").open("x", newline="") as ep,
    ):
        curve, episodes = csv.writer(f), csv.writer(ep)
        curve.writerow(
            [
                "step",
                "samples",
                "mean_reward",
                "loss",
                "gradient_updates",
                "weight_change",
            ]
        )
        episodes.writerow(["step", "scene", "side", "winner", "blocks", "seconds"])
        for start in range(0, steps, rollout):
            # A role may appear in many episodes. Terminal flags split its trace.
            tracks = {name: [] for name in env.possible_agents}
            for tick in range(start + 1, start + rollout + 1):
                if not env.agents:
                    side = int(rng.integers(2))
                    obs, _ = env.reset(
                        options=dict(scene=int(rng.integers(TRAIN_LIMIT)))
                    )
                    opponents = rules(env, side)
                names = [k for k in env.agents if k not in opponents]
                with torch.no_grad():
                    dist, v = net(torch.from_numpy(np.stack([obs[k] for k in names])))
                    a = dist.sample()
                    lp = dist.log_prob(a)
                actions = dict(zip(names, a.tolist()))
                actions.update(
                    {k: opponents[k].act(obs[k]) for k in env.agents if k in opponents}
                )
                nxt, rewards, ends, _, _ = env.step(actions)
                for i, k in enumerate(names):
                    tracks[k].append(
                        (
                            obs[k],
                            actions[k],
                            lp[i].item(),
                            v[i].item(),
                            rewards[k],
                            ends[k],
                        )
                    )
                obs = nxt
                if not env.agents:
                    g = env.game
                    episodes.writerow(
                        [tick, g.seed, side, g.winner, g.blocks[side], g.frame / FPS]
                    )
            rows = []
            total = 0.0
            for k, trace in tracks.items():
                if not trace:
                    continue
                bootstrap = 0.0
                if not trace[-1][-1]:
                    with torch.no_grad():
                        bootstrap = net(torch.from_numpy(obs[k]))[1].item()
                rows.extend(advantages(trace, bootstrap))
                total += sum(t[4] for t in trace)
            before = net.actor.weight.detach().clone()
            loss, count = update(net, opt, rows, epochs)
            delta = (net.actor.weight.detach() - before).norm().item()
            curve.writerow([tick, len(rows), total / len(rows), loss, count, delta])
            f.flush()
            ep.flush()
            path = dest / f"team_{tick:06d}.pt"
            torch.save(net.state_dict(), path)
    return path


def evaluate_team(path, scenes=6, seed=VALIDATION + 100):
    torch.set_num_threads(1)
    net = load_policy(path)
    folder = (
        ROOT
        / "results"
        / path.parent.name
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    folder.mkdir(parents=True)
    env = TeamEnv()
    dest = folder / "matches.csv"
    with dest.open("x", newline="", encoding="utf-8-sig") as f:
        log = csv.writer(f)
        log.writerow(
            [
                "seed",
                "side",
                "model",
                "opponent",
                "winner",
                "outcome",
                "blocks",
                "hits",
                "shots",
                "seconds",
                "replay",
            ]
        )
        for scene in range(seed, seed + scenes):
            for side in (0, 1):
                obs, _ = env.reset(options=dict(scene=scene))
                g = env.game
                bots = rules(env, side)
                tape = Recording(
                    g, ["rule" if k in bots else path for k in env.possible_agents]
                )
                tape.data["view"] = "local"
                while env.agents:
                    names = [k for k in env.agents if k not in bots]
                    with torch.no_grad():
                        dist, _ = net(
                            torch.from_numpy(np.stack([obs[k] for k in names]))
                        )
                    act = dict(zip(names, dist.probs.argmax(dim=-1).tolist()))
                    act.update(
                        {k: bots[k].act(obs[k]) for k in env.agents if k in bots}
                    )
                    obs, _, _, _, _ = env.step(act)
                    tape.append(
                        [act.get(k) for k in env.possible_agents],
                        ["双队 PPO", "规则对手"][::1 - 2 * side],
                    )
                replay = tape.save(folder / "replays")
                outcome = (
                    "draw" if g.winner == -1 else "win" if g.winner == side else "loss"
                )
                team = g.tanks[side::2]
                log.writerow(
                    [
                        scene,
                        side,
                        path,
                        "rule",
                        g.winner,
                        outcome,
                        g.blocks[side],
                        sum(t.hits for t in team),
                        sum(t.shots for t in team),
                        g.frame / FPS,
                        replay.relative_to(ROOT),
                    ]
                )
    return dest
