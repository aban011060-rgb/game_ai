import math
from collections import deque
from functools import lru_cache
from random import Random

from game.config import SHOT_SPEED, SPEED, H, W, walls_for
from game.core import DIAG, MOVES, encode
from game.geometry import wall_time


class RandomAgent:
    reason = "随机采样"

    def __init__(self, seed):
        self.rng = Random(seed)

    def act(self, obs):
        return self.rng.randrange(30)


@lru_cache(maxsize=8)
def maze_graph(walls):
    # Grid links cross the midpoint of a doorway. Build once per maze.
    graph = {}
    for x in range(40, W, 80):
        for y in range(40, H, 80):
            graph[x, y] = [
                (x + u * 80, y + v * 80)
                for u, v in MOVES[1:]
                if wall_time(x, y, u * 80, v * 80, walls) > 1
            ]
    return graph


def maze_direction(walls, x, y, goal):
    def center(a, b):
        return (int(a // 80) * 80 + 40, int(b // 80) * 80 + 40)

    start = center(x, y)
    target = center(*goal)
    if start == target:
        return goal[0] - x, goal[1] - y
    graph = maze_graph(walls)
    queue = deque([target])
    seen = {target}
    while queue:
        p = queue.popleft()
        for neighbor in graph[p]:
            if neighbor == start:
                # Align the hull before entering a narrow doorway.
                if p[0] == start[0] and abs(x - p[0]) > 14:
                    return p[0] - x, 0
                if p[1] == start[1] and abs(y - p[1]) > 14:
                    return 0, p[1] - y
                return p[0] - x, p[1] - y
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    raise ValueError("迷宫路径不连通")


class RuleAgent:
    """Cardinal movement, local obstacle sensors, no privileged world access."""

    def __init__(self, seed, style="rule", layout="M", *, walls=None):
        self.style = style
        self.rng = Random(seed)
        self.walls = walls_for(layout, seed) if walls is None else walls
        self.goal = None
        self.dodge_range = self.rng.uniform(0.29, 0.55)
        self.aim = None
        self.age = 0
        self.history = deque(maxlen=12)
        self.escape_until = 0

    def act(self, obs):
        self.age += 1
        o = obs.tolist()
        x, y = o[0] * W, o[1] * H
        clear = [0] + [o[i] * DIAG for i in (21, 17, 19, 15)]
        visible = [j for j in ([9, 44] if len(o) == 50 else [9]) if o[j + 5]]
        target = None
        if visible:
            j = min(visible, key=lambda j: math.hypot(o[j] * W, o[j + 1] * H))
            dx, dy = o[j] * W, o[j + 1] * H
            target = (x + dx, y + dy)
            if wall_time(x, y, dx, dy, self.walls) <= 1:
                visible = []
        if visible:
            dist = math.hypot(dx, dy)
            self.aim = math.atan2(dy, dx)
            low, high = {"rule": (55, 115), "chase": (32, 48), "kite": (270, 400)}[
                self.style
            ]
            if dist > high:
                mx, my = dx, dy
                self.reason = "追击"
            elif dist < low:
                mx, my = -dx, -dy
                self.reason = "拉开距离"
            else:
                mx, my = 0, 0
                self.reason = "瞄准"
        else:
            self.reason = "绕墙包抄" if target else "绕障搜索"
            if not self.goal or math.dist((x, y), self.goal) < 36:
                self.goal = (864 if x < W / 2 else 96, 312)
            mx, my = maze_direction(self.walls, x, y, target or self.goal)
            self.aim = math.atan2(dy, dx) if target else math.atan2(my, mx)
        move = 0
        if mx or my:
            options = [i for i in range(1, 5) if clear[i] >= 30]

            def score(i):
                u, v = MOVES[i]
                return mx * u + my * v + 0.04 * min(clear[i], 250)

            if options:
                move = max(options, key=score)
        for j in range(23, 38, 5):
            if not o[j + 4]:
                break
            bx, by = o[j] * W, o[j + 1] * H
            vx, vy = (o[j + 2] * (SHOT_SPEED + SPEED) + o[2] * SPEED, o[j + 3] * (SHOT_SPEED + SPEED) + o[3] * SPEED)
            eta = -(bx * vx + by * vy) / SHOT_SPEED**2
            miss = (bx * vy - by * vx) / SHOT_SPEED
            if 0 < eta < self.dodge_range and abs(miss) < 26:
                sign = 1 if miss >= 0 else -1
                choices = [i for i in range(1, 5) if clear[i] > 32]
                if choices:
                    move = max(
                        choices,
                        key=lambda i: sign * (vx * MOVES[i][1] - vy * MOVES[i][0]),
                    )
                    self.reason = "躲避来弹"
                break
        error = math.remainder(self.aim - math.atan2(o[4], o[5]), 2 * math.pi)
        self.history.append((x, y))
        if len(self.history) == 12 and all(
            math.dist(p, (x, y)) < 30 for p in self.history
        ):
            self.escape_until = self.age + 5
            self.escape = max(
                range(1, 5), key=lambda i: min(clear[i], 120) * self.rng.uniform(0.5, 1)
            )
            self.history.clear()
        if self.age < self.escape_until:
            move = self.escape
            self.reason = "调整阵位"
        turn = 2 if error > math.pi / 20 else 0 if error < -math.pi / 20 else 1
        fire = bool(visible) and abs(error) < math.radians(8) and not o[7]
        if fire:
            self.reason += " · 开火"
        return encode(move, turn, fire)


class ModelAgent:
    def __init__(self, path):
        import json
        from pathlib import Path

        import gymnasium as gym
        from stable_baselines3 import DQN, PPO

        from game.config import VERSION

        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if meta["version"] != VERSION or meta["obs"] != 38:
            raise ValueError("模型观测版本不匹配")
        self.model = {"dqn": DQN, "ppo": PPO}[meta["algo"]].load(path, device="cpu")
        action = self.model.action_space
        expected = (
            gym.spaces.Box(-1, 1, (4,))
            if meta["continuous"]
            else gym.spaces.Discrete(30)
        )
        if self.model.observation_space.shape != (38,) or action != expected:
            raise ValueError("模型空间不匹配")
        self.reason = meta["algo"].upper() + " · " + str(meta["steps"])

    def act(self, obs):
        a, _ = self.model.predict(obs, deterministic=True)
        return a.tolist()


class TeamAgent:
    reason = "双队 PPO"

    def __init__(self, path):
        from training.team import load_policy

        self.net = load_policy(path)

    def act(self, obs):
        import torch

        with torch.no_grad():
            dist, _ = self.net(torch.from_numpy(obs))
            return dist.probs.argmax().item()


def controller(name, seed, layout="M", *, walls=None):
    if name in ("press","orbit"):
        from .motion import Movement
        from .assist import AssistedAgent
        return AssistedAgent(Movement(name,seed),walls if walls is not None else walls_for(layout,seed),seed)
    if name in ("rush", "sniper"):
        from .styles import DuelStyle
        return DuelStyle(seed, name, walls if walls is not None else walls_for(layout,seed))
    if name == "random":
        return RandomAgent(seed)
    if name in ("rule", "chase", "kite"):
        return RuleAgent(seed, name, layout, walls=walls)
    if str(name).endswith(".pt"):
        return TeamAgent(name)
    if str(name).endswith(".npz"):
        import json
        from pathlib import Path
        meta = json.loads(Path(name).with_suffix(".json").read_text(encoding="utf8"))
        if meta.get("revision") == "v6":
            from .patrol import SearchAgent
            return SearchAgent(name)
        if meta.get("revision") in ("v4", "v5"):
            from .patrol import PatrolAgent
            agent = PatrolAgent(name)
            if meta["revision"] == "v5":
                agent.reason = "巡逻 PPO V5"
            return agent
        if meta.get("revision") == "v3":
            from .refined import RefinedAgent
            return RefinedAgent(name)
        from .tactical import TacticalAgent
        return TacticalAgent(name)
    return ModelAgent(name)
