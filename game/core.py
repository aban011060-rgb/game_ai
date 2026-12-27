"""No rendering or controller state. One decision lasts up to six ticks."""

from dataclasses import asdict, dataclass
from itertools import combinations
from math import cos, hypot, isfinite, pi, radians, sin
from numbers import Integral
from random import Random

import numpy as np

from .config import (
    COOLDOWN,
    MAX_BULLETS,
    BULLET_LIFE, BULLET_RADIUS,
    OLD_COOLDOWN,
    FPS,
    HP,
    LIMIT,
    REWARDS,
    SHOT_SPEED,
    SPEED,
    SUBSTEPS,
    TURN,
    H,
    R,
    W,
    walls_for,
)
from .geometry import blocked, hit_time, wall_time, wall_impact

MOVES = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))
RAYS = tuple((cos(i * pi / 4), sin(i * pi / 4)) for i in range(8))
DIAG = hypot(W, H)


def encode(move, turn, fire):
    return (move * 3 + turn) * 2 + int(fire)


def decode(action):
    if isinstance(action, Integral):
        if not 0 <= action < 30:
            raise ValueError("离散动作编号必须为 0 到 29")
        move, k = divmod(int(action), 6)
        return (*MOVES[move], k // 2 - 1, k % 2)
    x, y, omega, fire = map(float, action)
    if not all(isfinite(v) and abs(v) <= 1 for v in (x, y, omega, fire)):
        raise ValueError("连续动作必须在 [-1,1] 内")
    norm = max(1.0, hypot(x, y))
    return x / norm, y / norm, omega, int(fire > 0)


@dataclass
class Tank:
    x: float
    y: float
    angle: float
    hp: int = HP
    cd: int = 0
    vx: float = 0.0
    vy: float = 0.0
    contact: bool = False
    shots: int = 0
    hits: int = 0


@dataclass
class Bullet:
    owner: int
    x: float
    y: float
    vx: float
    vy: float
    age: int = 0
    reflected: bool = False


class Arena:
    def __init__(self, layout="M", seed=41, team=False, *, legacy=False, spawn_seed=None):
        self.reset(layout, seed, team, legacy=legacy, spawn_seed=spawn_seed)

    def _legacy_spawn(self):
        rng = Random(self.seed)
        x = rng.randint(62, 120)
        lanes = (
            [rng.randint(108, 218), rng.randint(422, 532)]
            if self.team
            else [rng.randint(200, 440)]
        )
        self.tanks = [
            Tank(W - x if side else x, y, pi * side) for y in lanes for side in range(2)
        ]

    def _random_spawn(self):
        rng = Random(f"spawn:{self.seed}:{self.spawn_seed}")
        count = 4 if self.team else 2
        for _ in range(64):
            tanks = []
            cells = [(x,y) for x in range(40,W,80) for y in range(40,H,80)]
            rng.shuffle(cells)
            for x,y in cells:
                x += rng.randint(-10,10)
                y += rng.randint(-10,10)
                def conflicts(j, t):
                    enemy = j % 2 != len(tanks) % 2
                    dx,dy = t.x-x,t.y-y
                    return (hypot(dx,dy) < (340 if enemy else 100)
                            or (enemy and wall_time(x,y,dx,dy,self.walls)>1))
                if any(conflicts(j,t) for j,t in enumerate(tanks)):
                    continue
                tanks.append(Tank(x,y,rng.random()*2*pi))
                if len(tanks)==count:
                    self.tanks = tanks
                    return
        raise RuntimeError("无法找到安全出生点")

    def reset(self, layout="M", seed=41, team=False, *, legacy=False, spawn_seed=None):
        self.layout, self.seed, self.team = layout, int(seed), team
        self.legacy = legacy
        self.speed = SPEED
        self.fire_interval = COOLDOWN
        self.bullet_life = BULLET_LIFE
        self.bullet_radius = BULLET_RADIUS
        self.ricochet = True
        self.self_damage = True
        self.spawn_seed = self.seed if spawn_seed is None else int(spawn_seed)
        if legacy:
            from .maze import legacy_maze
            self.walls = legacy_maze(self.seed)
            self._legacy_spawn()
        else:
            self.walls = walls_for(layout, self.seed)
            self._random_spawn()
        self.bullets = []
        self.frame = 0
        self.done, self.winner = False, None
        self.events, self.controls = [], {}
        self.blocks = [0, 0]
        self.blocking = set()
        return self

    @property
    def alive(self):
        return [i for i, t in enumerate(self.tanks) if t.hp]

    @property
    def cooldown(self):
        return self.fire_interval if self.ricochet else OLD_COOLDOWN

    def ammo(self, i):
        return MAX_BULLETS - sum(b.owner == i for b in self.bullets)

    def snapshot(self):
        return dict(
            frame=self.frame,
            tanks=[asdict(t) for t in self.tanks],
            bullets=[{k:v for k,v in asdict(b).items()
                      if (self.ricochet or k!="age") and (self.self_damage or k!="reflected")}
                     for b in self.bullets],
            blocks=self.blocks.copy(),
            winner=self.winner,
            done=self.done,
        )

    def event(self, kind, actor, target=None):
        self.events.append(
            dict(frame=self.frame, kind=kind, actor=actor, target=target)
        )

    def begin(self, actions):
        if self.done or self.frame % SUBSTEPS:
            raise RuntimeError("当前不能开始新决策")
        if set(actions) != set(self.alive):
            raise ValueError("每辆存活坦克都需要一个动作")
        self.controls = {i: decode(actions[i]) for i in self.alive}
        self.events = []
        self.move_changes = []

    def change_move(self, side, x, y):
        # Steering may change between AI decisions. Keep aim and fire intact.
        current = self.controls[side]
        updated = decode((x, y, *current[2:]))
        if updated != current:
            self.controls[side] = updated
            self.move_changes.append((self.frame, side, x, y))

    def step(self, actions):
        self.begin(actions)
        for _ in range(SUBSTEPS):
            self.tick()
            if self.done:
                break
        return self.events

    def _motion(self):
        # Resolve terrain independently, then reject both conflicting moves.
        proposed = {}
        for i, (dx, dy, omega, fire) in self.controls.items():
            t = self.tanks[i]
            if not t.hp:
                continue
            x, y = t.x + dx * self.speed / FPS, t.y + dy * self.speed / FPS
            cx = blocked(x, t.y, self.walls)
            if cx:
                x = t.x
            cy = blocked(x, y, self.walls)
            if cy:
                y = t.y
            if (cx or cy) and not t.contact:
                self.event("wall", i)
            t.contact = cx or cy
            proposed[i] = (x, y)
            if (fire and not t.cd and self.frame % SUBSTEPS == 1
                    and (not self.ricochet or self.ammo(i)>0)):
                self.bullets.append(
                    Bullet(
                        i,
                        t.x,
                        t.y,
                        SHOT_SPEED * cos(t.angle),
                        SHOT_SPEED * sin(t.angle),
                    )
                )
                t.shots += 1
                t.cd = self.cooldown
                self.event("fire", i)
            t.cd = max(0, t.cd - 1)
            t.angle = (t.angle + omega * radians(TURN) / FPS) % (2 * pi)

        contacts = set()
        while True:
            reject = set()
            for i, j in combinations(proposed, 2):
                x, y = proposed[i]
                a, b = proposed[j]
                if (x - a) ** 2 + (y - b) ** 2 < 4 * R * R:
                    reject.update((i, j))
                    if i % 2 == j % 2:
                        contacts.add((i, j))
            if not reject:
                break
            for i in reject:
                t = self.tanks[i]
                proposed[i] = (t.x, t.y)
        for i, j in contacts - self.blocking:
            self.blocks[i % 2] += 1
            self.event("block", i, j)
        self.blocking = contacts
        for i, (x, y) in proposed.items():
            t = self.tanks[i]
            t.vx, t.vy = (x - t.x) * FPS, (y - t.y) * FPS
            t.x, t.y = x, y

    def dangerous(self, b, i):
        # A projectile starts at the tank center. Its first bounce arms it
        # against the shooter, never against a different teammate.
        return b.owner % 2 != i % 2 or (
            self.self_damage and b.reflected and b.owner == i)

    def _advance_bullet(self, b):
        remaining = 1.
        # Sweep each reflected segment separately. The guard only matters for
        # degenerate geometry where several walls meet at zero distance.
        for _ in range(12):
            dx, dy = b.vx / FPS * remaining, b.vy / FPS * remaining
            if self.ricochet:
                first, axes = wall_impact(b.x,b.y,dx,dy,self.walls)
            else:
                first = wall_time(b.x, b.y, dx, dy, self.walls)
            victim = None
            for i, t in enumerate(self.tanks):
                if t.hp and self.dangerous(b,i):
                    when = hit_time(b.x, b.y, dx, dy, t, R + self.bullet_radius)
                    if when < first:
                        first, victim = when, i
            if victim is not None:
                if victim == b.owner:
                    self.event("self_hit", b.owner, victim)
                else:
                    self.tanks[b.owner].hits += 1
                    self.event("hit", b.owner, victim)
                return victim
            if first > 1:
                b.x += dx
                b.y += dy
                return None
            if not self.ricochet:
                return -1
            b.x += dx * first
            b.y += dy * first
            b.reflected = True
            if axes & 1:
                b.vx = -b.vx
            if axes & 2:
                b.vy = -b.vy
            remaining *= 1-first
            if remaining < 1e-10:
                return None
        return -1

    def _shots(self):
        keep, damage = [], []
        for b in self.bullets:
            victim = self._advance_bullet(b)
            b.age += 1
            if victim is not None:
                if victim >= 0:
                    damage.append(victim)
            elif not self.ricochet or b.age < self.bullet_life:
                keep.append(b)
        self.bullets = keep
        for i in damage:
            self.tanks[i].hp = max(0, self.tanks[i].hp - 1)

    def tick(self):
        if self.done:
            raise RuntimeError("对局已经结束")
        self.frame += 1
        self._motion()
        if self.bullets:
            self._shots()
        a = sum(t.hp for t in self.tanks[::2])
        b = sum(t.hp for t in self.tanks[1::2])
        if not a or not b or self.frame >= LIMIT:
            self.done = True
            self.winner = 0 if a > b else 1 if b > a else -1
            self.event("end", self.winner)

    def reward_parts(self, i, shared=True):
        result = 0 if self.winner in (None, -1) else (1 if self.winner == i % 2 else -1)
        net, wall = 0, False
        for e in self.events:
            if e["kind"] == "self_hit":
                if shared:
                    net += -1 if e["target"] % 2 == i % 2 else 1
                elif e["target"] == i:
                    net -= 1
            elif e["kind"] == "hit":
                if shared:
                    net += 1 if e["actor"] % 2 == i % 2 else -1
                else:
                    net += int(e["actor"] == i) - int(e["target"] == i)
            if e["kind"] == "wall" and e["actor"] == i:
                wall = True
        return dict(
            win=REWARDS["win"] * result,
            hit=REWARDS["hit"] * net,
            contact=REWARDS["contact"] * wall if not self.team else 0.0,
        )

    def reward(self, i, shared=True):
        return sum(self.reward_parts(i, shared).values())

    def visible(self, i, obj):
        t = self.tanks[i]
        return wall_time(t.x, t.y, obj.x - t.x, obj.y - t.y, self.walls) > 1

    def observe(self, i, *, full_view=False):
        t = self.tanks[i]

        def relative(o, s):
            return [
                (o.x - t.x) / W,
                (o.y - t.y) / H,
                (o.vx - t.vx) / s,
                (o.vy - t.vy) / s,
            ]

        def other(j):
            o = self.tanks[j]
            if o.hp and (full_view or self.visible(i, o)):
                return relative(o, 2 * self.speed) + [o.hp / HP, 1]
            return [0.0] * 6

        data = [
            t.x / W,
            t.y / H,
            t.vx / self.speed,
            t.vy / self.speed,
            sin(t.angle),
            cos(t.angle),
            t.hp / HP,
            1. if self.ricochet and self.ammo(i)<=0 else t.cd / self.cooldown,
            1 - self.frame / LIMIT,
        ]
        data += other(i ^ 1)
        data.extend(wall_time(t.x, t.y, x, y, self.walls, DIAG) / DIAG for x, y in RAYS)
        enemy = [
            b
            for b in self.bullets
            if self.dangerous(b,i) and (full_view or self.visible(i, b))
        ]
        enemy.sort(key=lambda b: (b.x - t.x) ** 2 + (b.y - t.y) ** 2)
        for b in enemy[:3]:
            data += relative(b, SHOT_SPEED + self.speed) + [1]
        data += [0.0] * (38 - len(data))
        if self.team:
            data += other(i ^ 2) + other(i ^ 3)
        return np.asarray(data, dtype=np.float32)
