"""Compare paired, frozen tournament recordings without loading the models."""
import csv
from dataclasses import dataclass
from pathlib import Path

import pygame as pg

from .art import ACCENT, BG, EDGE, MUTED, TEAMS, TEXT, arena, font, label
from .config import FPS, ROOT, SUBSTEPS, W, H
from .core import decode
from .replay import initial_arena
from .replay import load, playback_tick, verify
from .view import SIDES, TITLES

SIZE = (1232, 656)
DEFAULT = ROOT / "results" / "maze_20261222_145825"
NAMES = {"ppo": "固定 PPO", "pool": "历史池 PPO", "continuous": "连续 PPO",
         "tactical": "战术 PPO", "imitation": "示范预训",
         "dqn": "DQN", "rule": "规则", "random": "随机"}


@dataclass(frozen=True)
class Case:
    left: dict
    right: dict

    def open(self):
        a, b = [Panel(row) for row in (self.left, self.right)]
        if (a.g.snapshot() != b.g.snapshot() or a.g.walls != b.g.walls
                or a.side != b.side or a.g.seed != b.g.seed
                or a.opponent != b.opponent):
            raise ValueError("两场比赛的初始条件不同")
        return a, b


def cases(folder, left="ppo", right="pool", *, seed=None, training_seed=None,
          opponent=None, side=None):
    """Pair by scenario, style and side. A non-learning baseline has seed 0."""
    if left == right:
        raise ValueError("请选择两种不同的策略")
    groups = {left: {}, right: {}}
    baseline = {"rule", "random"}
    with (Path(folder) / "matches.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            group = row["group"]
            if group not in groups:
                continue
            key = (int(row["seed"]), row["opponent"], int(row["side"]))
            if any(want is not None and want != value
                   for want, value in zip((seed, opponent, side), key)):
                continue
            train = int(row["training_seed"])
            if group not in baseline and training_seed not in (None, train):
                continue
            if (key, train) in groups[group]:
                raise ValueError("重复的场景记录")
            groups[group][key, train] = row
    first, second = (right, left) if left in baseline else (left, right)
    pairs = []
    for (key, train), row in groups[first].items():
        other = groups[second].get((key, 0 if second in baseline else train))
        if other is not None:
            pairs.append(Case(row, other) if first == left else Case(other, row))
    if not pairs:
        raise ValueError("找不到符合条件的同场对局")
    return pairs


def highlights(folder):
    result = []
    for left, right, outcome in (
        ("ppo", "pool", None), ("ppo", "pool", "win"),
        ("continuous", "ppo", "win"), ("dqn", "ppo", "win"),
        ("rule", "random", "win"), ("pool", "ppo", "loss"),
    ):
        choices = cases(folder, left, right)
        if outcome is None:
            result.append(choices[0])
        else:
            found = [c for c in choices if c.left["outcome"] == outcome]
            if found:
                result.append(min(found, key=lambda c: float(c.left["seconds"])))
    return result


class Panel:
    def __init__(self, row):
        self.row = row
        self.g, self.data = load(ROOT / row["replay"])
        self.side = int(row["side"])
        self.opponent = row["opponent"]
        self.name = NAMES[row["group"]]
        self.world = pg.Surface((W, H))
        self.index = 0
        self.action = None
        self.end = self.data["final"]["frame"]
        self.hits = [(e["frame"], e["actor"]) for s in self.data["steps"]
                     for e in s["events"] if e["kind"] == "hit"]
        if (self.g.team or self.g.layout != "M" or self.g.seed != int(row["seed"])
                or self.data["aborted"] or self.data["players"] != [row["blue"], row["orange"]]
                or self.data["players"][1 - self.side] != self.opponent
                or self.data["final"]["winner"] != int(row["winner"])):
            raise ValueError("对局清单与回放不匹配")

    def tick(self):
        if self.g.done:
            return
        step = self.data["steps"][self.index]
        if self.g.frame % SUBSTEPS == 0:
            self.g.begin(dict(enumerate(step["actions"])))
            self.action = step["actions"][self.side]
        playback_tick(self.g, step)
        if self.g.done or self.g.frame % SUBSTEPS == 0:
            verify(self.g, step)
            self.index += 1
            if self.g.done and (self.g.snapshot() != self.data["final"]
                                or self.index != len(self.data["steps"])):
                raise ValueError("结局与回放不一致")

    def seek(self, frame):
        target = max(0, min(frame, self.end))
        if target < self.g.frame:
            self.g = initial_arena(self.data)
            self.index = 0
            self.action = None
        for _ in range(target - self.g.frame):
            self.tick()

    def description(self):
        if self.g.done:
            return "平局" if self.g.winner == -1 else SIDES[self.g.winner] + "获胜"
        if self.action is None:
            return "开局"
        x, y, r, fire = decode(self.action)
        if isinstance(self.action, int):
            move = ["静止", "向上", "向下", "向左", "向右"][self.action // 6]
            motion = move + " · " + ["左转", "保持", "右转"][r + 1]
        else:
            motion = f"移动 ({x:+.2f}, {y:+.2f}) · 转向 {r:+.2f}"
        fired = any(e["kind"] == "fire" and e["actor"] == self.side for e in self.g.events)
        return motion + (" · 已发射" if fired else " · 冷却中" if fire else " · 未开火")

    def draw(self, s, x):
        g, side = self.g, self.side
        arena(self.world, g)
        label(s, SIDES[side] + "  /  " + self.name, (x, 19), 20, TEAMS[side], bold=True)
        label(s, TITLES[self.opponent], (x+576, 19), 18, TEAMS[1-side], "topright", True)
        label(s, f"{g.frame/FPS:.2f} s", (x+288, 33), 19, TEXT, "center", True, True)
        s.blit(pg.transform.smoothscale(self.world, (576, 384)), (x, 60))
        label(s, self.description(), (x, 461), 16, ACCENT, bold=True)
        t = g.tanks[side]
        label(s, f"命中 {t.hits} / {t.shots}", (x+576, 461), 16, TEXT, "topright")
        label(s, f"剩余生命    {t.hp}  比  {g.tanks[1-side].hp}", (x, 496), 16, MUTED)
        label(s, f"第 {self.index + int(bool(g.frame % SUBSTEPS) and not g.done)} 次决策",
              (x+576, 496), 16, MUTED, "topright")


def pair(folder):
    return cases(folder)[0].open()


def seek(panels, key):
    now = max(p.g.frame for p in panels)
    end = max(p.end for p in panels)
    if key == pg.K_RIGHT:
        frame = (now // SUBSTEPS + 1) * SUBSTEPS
    elif key == pg.K_LEFT:
        frame = (now - 1) // SUBSTEPS * SUBSTEPS
    elif key == pg.K_h:
        frame = min((f for p in panels for f, _ in p.hits if f > now), default=end)
    else:
        frame = end if key == pg.K_END else 0
    for p in panels:
        p.seek(frame)


def draw(s, panels, paused, number=1, total=1):
    s.fill(BG)
    end = max(p.end for p in panels)
    for p, x in zip(panels, (26, 630)):
        p.draw(s, x)
        pg.draw.line(s, EDGE, (x, 537), (x+576*p.end/end, 537), 4)
        pg.draw.line(s, ACCENT, (x, 537), (x+576*p.g.frame/end, 537), 3)
        for frame, actor in p.hits:
            pos = x + round(576 * frame / end)
            pg.draw.line(s, TEAMS[actor], (pos, 530), (pos, 544), 3)
    train = max(int(p.row["training_seed"]) for p in panels)
    desc = f"同场复盘   {number} / {total}      迷宫 #{panels[0].g.seed}"
    if train:
        desc += f"      训练种子 {train}"
    label(s, desc, (26, 562), 17, TEXT, bold=True)
    label(s, "局部观测    /    时间轴色标表示命中方", (1206, 562), 16, MUTED, "topright")
    label(s, "↑ ↓  换场      ← →  逐次决策      H  下次命中      End  结局      R  重播      Esc  退出",
          (26, 608), 16, MUTED)
    label(s, "空格  " + ("继续" if paused else "暂停"), (1206, 608), 16, ACCENT, "topright", True)
