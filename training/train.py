"""SB3 baselines. A run directory is write-once. Run IDs must be unique."""

import csv
import json
import random
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from envs.duel import DuelEnv
from game.config import REWARDS, ROOT, TRAIN_LIMIT, VALIDATION, VERSION
from game.core import Arena


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


class Pool:
    def __init__(self):
        self.steps = 0
        self.paths = []

    def __call__(self, rng):
        if self.steps < 50000 or not self.paths:
            return "rule"
        p = rng.random()
        if p < 0.3:
            return "rule"
        if p < 0.7:
            return self.paths[-1]
        return (
            self.paths[int(rng.integers(len(self.paths) - 1))]
            if len(self.paths) > 1
            else "rule"
        )


@contextmanager
def preserve_rng():
    """SB3.load can reseed all three global generators."""
    import torch

    py, npstate = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(npstate)


def validate_snapshot(path):
    from training.evaluate import evaluate

    with preserve_rng():
        check_saved(path)
        matches = evaluate(path, seed=VALIDATION, scenes=1, opponents=("rule",))
    with matches.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return dict(
        matches=str(matches.relative_to(ROOT)),
        **{
            name: sum(r["outcome"] == name for r in rows)
            for name in ("win", "loss", "draw")
        },
    )


def train(
    algo="ppo",
    steps=4096,
    seed=11,
    continuous=False,
    pool=False,
    device="cpu",
    run=None,
    resume=None,
    validate=True,
    checkpoint_interval=25000,
):
    import stable_baselines3 as sb3
    import torch
    from stable_baselines3.common.callbacks import BaseCallback

    start_at = 0
    if resume:
        resume = Path(resume)
        state = json.loads((resume / "state.json").read_text(encoding="utf8"))
        if state["version"] != VERSION or state["maps"] != ["M"]:
            raise ValueError("检查点版本不匹配")
        algo, seed, continuous, pool = (
            state[k] for k in ("algo", "seed", "continuous", "pool")
        )
        start_at = state["completed"]
        if steps <= start_at:
            raise ValueError("目标总步数必须大于检查点步数")
    algo = algo.lower()
    if algo not in ("ppo", "dqn") or (algo == "dqn" and continuous):
        raise ValueError("请选择离散 DQN 或离散 / 连续 PPO")
    if steps <= 0 or checkpoint_interval <= 0 or steps % (2048 if algo == "ppo" else 4):
        raise ValueError("PPO 步数须为 2048 的倍数，DQN 步数须为 4 的倍数")
    mode = "pool" if pool else "fixed"
    kind = "cont" if continuous else "disc"
    run = run or f"{algo}_{kind}_{mode}_s{seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if Path(run).name != run or run in (".", ".."):
        raise ValueError("实验名只能是一个目录名")
    dest, logs = ROOT / "models" / run, ROOT / "logs" / run
    dest.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=False)
    cfg = dict(
        version=VERSION,
        algo=algo,
        continuous=continuous,
        pool=pool,
        seed=seed,
        device=device,
        steps=steps,
        obs=38,
        maps=["M"],
        train_seeds=[0, TRAIN_LIMIT - 1],
        view="local",
        batch_size=64,
        resume=str(resume) if resume else None,
        start_at=start_at,
        checkpoint_interval=checkpoint_interval,
        validation=validate,
        warmup=50000,
        snapshot_interval=25000,
        algorithm_settings={"n_steps": 2048}
        if algo == "ppo"
        else {"buffer_size": 100000, "learning_starts": 512},
        reward=REWARDS,
        actions="xy,omega,trigger" if continuous else "(move*3+turn)*2+fire",
        sb3=sb3.__version__,
        torch=torch.__version__,
        net=[128, 128],
        gamma=0.99,
        lr=0.0001 if algo == "dqn" else 0.0003,
        weights=[0.3, 0.4, 0.3] if pool else [1, 0, 0],
    )
    write_json(dest / "config.json", cfg)
    opponents = Pool()
    if resume:
        opponents.steps = start_at
        opponents.paths = [ROOT / p for p in state["snapshots"]]
    env = DuelEnv(continuous=continuous, sampler=opponents if pool else None)
    torch.set_num_threads(1)
    common = dict(
        policy="MlpPolicy",
        env=env,
        learning_rate=cfg["lr"],
        seed=seed,
        device=device,
        gamma=0.99,
        batch_size=64,
        policy_kwargs=dict(net_arch=cfg["net"]),
    )
    if resume:
        cls = sb3.PPO if algo == "ppo" else sb3.DQN
        model = cls.load(resume / "model.zip", env=env, device=device, force_reset=True)
        if algo == "dqn":
            model.load_replay_buffer(resume / "buffer.pkl")
        model.set_random_seed(seed + start_at)
    elif algo == "ppo":
        model = sb3.PPO(**common, n_steps=2048)
    else:
        model = sb3.DQN(**common, buffer_size=100000, learning_starts=512)

    def save(n):
        path = dest / f"step_{n:06d}.zip"
        model.save(path)
        probe = Arena("M", 41).observe(0)
        action = model.predict(probe, deterministic=True)[0].tolist()
        write_json(path.with_suffix(".json"), dict(cfg, steps=n, probe=action))
        opponents.paths.append(path)
        if validate:
            stats = validate_snapshot(path)
            write_json(logs / f"validation_{n:06d}.json", dict(step=n, **stats))
        return path

    def checkpoint(n):
        folder = dest / "checkpoints" / f"{n:06d}"
        folder.mkdir(parents=True)
        model.save(folder / "model.zip")
        if algo == "dqn":
            model.save_replay_buffer(folder / "buffer.pkl")
        write_json(
            folder / "state.json",
            dict(
                cfg,
                completed=n,
                snapshots=[str(p.relative_to(ROOT)) for p in opponents.paths],
            ),
        )

    class Logger(BaseCallback):
        # Save after the optimizer update, never in the middle of a PPO rollout.
        previous = start_at

        def _on_rollout_start(self):
            n = self.model.num_timesteps
            if n // checkpoint_interval > self.previous // checkpoint_interval:
                checkpoint(n)
            self.previous = n

        def _on_step(self):
            n = self.num_timesteps
            opponents.steps = n
            info = self.locals["infos"][0]
            writer.writerow(
                [
                    n,
                    info["map"],
                    info["scene"],
                    info["side"],
                    info["opponent"],
                    *info["parts"].values(),
                    info["winner"],
                ]
            )
            if n % 25000 == 0 and n < steps:
                save(n)
                stream.flush()
            return True

    with (logs / "steps.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "step",
                "map",
                "scene",
                "side",
                "opponent",
                "win",
                "hit",
                "contact",
                "winner",
            ]
        )
        start = time.perf_counter()
        model.learn(
            total_timesteps=steps - start_at,
            callback=Logger(),
            reset_num_timesteps=not resume,
        )
        elapsed = time.perf_counter() - start
    path = save(model.num_timesteps)
    write_json(
        logs / "speed.json",
        dict(
            seconds=elapsed,
            steps_per_second=(steps - start_at) / elapsed,
            updates=model._n_updates,
            device=str(model.device),
        ),
    )
    env.close()
    return path


def check_saved(path):
    from agents.controllers import controller

    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    agent = controller(path, 41)
    probe = Arena("M", 41).observe(0)
    if meta.get("maps") != ["M"]:
        # Input recorded for the original 4096-step checkpoints. No old arena needed.
        probe[:] = [
            0.08958333,
            0.4453125,
            0,
            0,
            0,
            1,
            1,
            0,
            1,
            0.82083333,
            0,
            0,
            0,
            1,
            1,
            0.75751245,
            0.16179581,
            0.30768526,
            0.10541242,
            0.074537836,
            0.10541242,
            0.24701492,
            0.16179581,
        ] + [0] * 15
    if not np.allclose(agent.act(probe), meta["probe"], atol=1e-6, rtol=0):
        old = Arena(seed=41, legacy=True).observe(0)
        if meta.get("maps") != ["M"] or not np.allclose(agent.act(old), meta["probe"], atol=1e-6, rtol=0):
            raise ValueError("重新加载后动作与保存前不一致")
    return agent
