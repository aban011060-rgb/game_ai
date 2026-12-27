from dataclasses import dataclass
import json
import math
import time
from pathlib import Path
from random import SystemRandom

import pygame as pg

from agents.controllers import controller
from agents.commander import Commander,SLOTS

from . import replay
from .profile_store import PROFILE_PATH, load_profiles, save_profiles
from .art import (
    ACCENT,
    BG,
    BLUE,
    EDGE,
    INK,
    MUTED,
    ORANGE,
    PANEL,
    TEAMS,
    TEXT,
    arena,
    box,
    font,
    label,
    rendered_label,
    reticle,
    tank,
)
from .config import MAX_BULLETS, FPS, LIMIT, ROOT, SUBSTEPS, H, W
from .core import Arena

SIZE = (1040, 816)
FIELD = pg.Rect(40, 100, W, H)
TITLES = {
    "api:A": "大模型 A",
    "api:B": "大模型 B",
    "press": "MLP · 近身突击",
    "orbit": "环绕游击",
    "rush": "近战突击",
    "sniper": "游击 · 远距狙击",
    "rule": "常规型",
    "chase": "追击型",
    "kite": "游击型",
    "random": "随机型",
    "human": "玩家",
}
SIDES = ("蓝方", "橙方")
RANDOM = SystemRandom()
# Full-view round robin in training.duel_selection, 216 games per entry.
LOCAL_MODELS = (
    "orbit",
    "rush",
    str(ROOT / "models/dqn_s23_maze_20261222_145825/step_200704.zip"),
)


def candidates(team):
    """One completed model per method and training seed. Hide partial checkpoints."""
    selected = {}
    for config in (ROOT / "models").glob("*/config.json"):
        try:
            meta = json.loads(config.read_text(encoding="utf8"))
            if meta["obs"] != (50 if team else 38) or (
                not team and meta.get("maps") != ["M"]
            ):
                continue
            n = meta["steps"]
            if meta.get("algo") == "tactical":
                if team or not (config.parent / "complete.json").is_file():
                    continue
                path = config.parent / f"step_{n:06d}.npz"
            else:
                path = config.parent / (f"team_{n:06d}.pt" if team else f"step_{n:06d}.zip")
            if not path.exists() or (
                not team and not path.with_suffix(".json").exists()
            ):
                continue
            key = (
                meta.get("algo"),
                meta.get("revision"),
                meta.get("pool"),
                meta.get("continuous"),
                meta.get("shared"),
                meta["seed"],
            )
            rank = (n, path.stat().st_mtime_ns, path)
            if key not in selected or rank > selected[key]:
                selected[key] = rank
        except (OSError, ValueError, KeyError):
            continue
    return sorted([str(v[2]) for v in selected.values()], key=title)


def title(name):
    if name in TITLES:
        return TITLES[name]
    path = Path(name)
    parts = path.parent.name.split("_")
    if parts[0] == "team":
        return "团队奖励" if parts[1] == "shared" else "个人奖励"
    if parts[0] == "tactical" and len(parts) >= 2:
        if parts[2:3] == ["v6"]:
            return f"巡搜 V6 · {parts[1]}"
        if parts[2:3] == ["v5"]:
            return f"巡逻 PPO V5 · {parts[1]}"
        if parts[2:3] == ["v4"]:
            return f"巡逻 V4 · {parts[1]}"
        if parts[2:3] == ["v3"]:
            return f"战术 V3 · {parts[1]}"
        method = "示范预训" if path.stem == "step_032768" else "战术 PPO"
        return f"{method} · {parts[1]}"
    if len(parts) > 2 and parts[1].startswith("s") and parts[2] == "maze":
        method = {"pool": "历史池", "continuous": "连续 PPO"}.get(
            parts[0], parts[0].upper()
        )
        return f"{method} · {parts[1]}"
    return f"{path.parent.name.split('_')[0].upper()} · {path.stem.split('_')[-1].lstrip('0')}"


def movement(keys):
    return (int(keys[pg.K_d]) - int(keys[pg.K_a]),
            int(keys[pg.K_s]) - int(keys[pg.K_w]))


def manual(obs, keys, mouse, pressed):
    x, y = mouse[0] - FIELD.x - obs[0] * W, mouse[1] - FIELD.y - obs[1] * H
    offset = math.remainder(math.atan2(y, x) - math.atan2(obs[4], obs[5]), math.tau)
    return [
        *movement(keys),
        min(1.0, max(-1.0, offset / (math.pi / 10))),
        int(pressed),
    ]


@dataclass
class Score:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    failures: int = 0
    fallbacks: int = 0

    @property
    def games(self):
        return self.wins + self.losses + self.draws

    @property
    def rate(self):
        return f"{self.wins/self.games:.1%}" if self.games else "—"

    def record(self, side, winner, bot):
        if winner == -1:
            self.draws += 1
        elif winner == side:
            self.wins += 1
        else:
            self.losses += 1
        if isinstance(bot, Commander):
            self.failures += bot.failed_requests
            self.fallbacks += bot.fallbacks


class App:
    def __init__(self, seed=None, replay_folder=None, *, profile_path=None):
        # SDL_ttf handles become invalid on pg.quit(), including cached fonts.
        pg.register_quit(font.cache_clear)
        pg.register_quit(rendered_label.cache_clear)
        self.s = pg.Surface(SIZE)
        self.field = self.s.subsurface(FIELD)
        self.shade = pg.Surface(SIZE)
        self.shade.fill((3, 10, 19))
        self.shade.set_alpha(165)
        self.mode = "menu"
        self.focus = 0
        self.buttons = []
        self.mouse = (-1, -1)
        self.message = ""
        self.choices = [0, 0, 0, 1]
        self.full_view = True
        self.assist = True
        self.profiles = {}
        self.data = None
        self.replay_folder = replay_folder
        self.seed = RANDOM.randrange(100000, 1000000) if seed is None else seed
        self.spawn_seed = self.seed
        self.scores = {}
        self.score_page = 0
        self.latest = replay.latest_maze()
        self.queued = False
        self.profile_path = profile_path
        if profile_path is not None:
            self.profiles, self.message = load_profiles(profile_path)
        self.names = list(LOCAL_MODELS) + sorted(SLOTS, key=lambda n: n not in self.profiles)
        self.refresh()

    def select_profiles(self):
        self.names = list(LOCAL_MODELS) + sorted(SLOTS, key=lambda n: n not in self.profiles)
        pair = [name for name in SLOTS if name in self.profiles] + list(LOCAL_MODELS)
        self.choices = [1, self.names.index(pair[0]), 0, self.names.index(pair[1])]

    def display_name(self,name):
        if name == LOCAL_MODELS[2]:
            return "机动射手"
        if name not in SLOTS:
            return title(name)
        if self.data and self.mode != "menu":
            model = self.data.get("models",{}).get(name,"")
        else:
            model = self.profiles[name].model if name in self.profiles else "按 L 设置"
        if len(model) > 11:
            model = model[:6] + "…" + model[-4:]
        return name[-1] + " · " + model

    def refresh(self):
        watch, side, a, b = self.choices
        count = len(LOCAL_MODELS) + len(self.profiles)
        self.preview = Arena(seed=self.seed, spawn_seed=self.spawn_seed)
        self.rows = [
            ("模式", ["人机对战", "AI 对战"][watch], 2),
            (
                "蓝方" if watch else "阵营",
                self.display_name(self.names[side]) if watch else SIDES[side],
                count if watch else 2,
            ),
            (
                "橙方" if watch else "对手",
                self.display_name(self.names[b if watch else a]),
                count,
            ),
        ]

    def change(self, row, d):
        i = 3 if row == 2 and self.choices[0] else row
        self.choices[i] = (self.choices[i] + d) % self.rows[row][2]
        if row == 0:
            self.choices[1], self.choices[3] = 0, 1
        self.focus = row
        self.message = ""
        self.refresh()

    def start(self, path=None):
        self.message = ""
        self.queued = self.slow = False
        self.hit = None
        self.reasons = ["", ""]
        self.player = None
        self.recording = self.data = None
        self.index = 0
        try:
            if path:
                self.g, self.data = replay.load(path)
                self.players = self.data["players"]
                self.replay_marks = [
                    (40 + round(W * e["frame"] / self.data["final"]["frame"]), e["actor"] % 2)
                    for step in self.data["steps"] for e in step["events"]
                    if e["kind"] in ("hit", "self_hit")
                ]
                self.latest = Path(path)
                if not self.data["steps"]:
                    raise ValueError("空回放")
            else:
                watch, side, a, b = self.choices
                if watch:
                    self.players = [self.names[side], self.names[b]]
                else:
                    self.player = side
                    self.players = ["human", self.names[a]][:: 1 - 2 * side]
                self.g = Arena(seed=self.seed, spawn_seed=self.spawn_seed)
                self.bots = []
                for i, name in enumerate(self.players):
                    if name == "human":
                        bot = None
                    elif name in SLOTS:
                        if name not in self.profiles:
                            self.message = "请按 L 配置大模型 "+name[-1]+" 的接口与模型 ID"
                            self.mode = "menu"
                            return
                        bot = Commander(self.profiles[name],self.g.walls,self.seed+i)
                    else:
                        bot = controller(name, self.seed + i, walls=self.g.walls)
                        if self.assist and name.endswith(".zip"):
                            from agents.assist import AssistedAgent
                            bot = AssistedAgent(bot,self.g.walls,self.seed+i)
                    self.bots.append(bot)
                self.recording = replay.Recording(self.g, self.players)
                self.recording.data["models"] = {
                    n:self.profiles[n].model for n in self.players if n in SLOTS}
                self.recording.data["view"] = "full" if self.full_view else "local"
                self.recording.data["assisted"] = any(
                    name in ("press","orbit") or (self.assist and name.endswith(".zip"))
                    for name in self.players)
        except Exception as exc:
            self.message = (
                "载入失败，请检查回放或改选其他对手  ·  " + type(exc).__name__
            )
            print(exc)
            self.mode = "menu"
            return
        if not self.data:
            # Capture actual model IDs before a later change of slot or side.
            self.score_keys = []
            for name in self.players:
                if name in SLOTS:
                    self.score_keys.append(("API", self.profiles[name].model))
                elif name == "human":
                    self.score_keys.append(("player", "human"))
                else:
                    self.score_keys.append(("local", name))
        self.mode = "play"

    def leave(self):
        if self.mode in ("play", "paused") and self.recording and self.g.frame:
            if self.g.frame % SUBSTEPS and not self.g.done:
                self.recording.append(self.actions, self.reasons)
            self.recording.save(ROOT / "results" / "aborted")
        self.mode = "menu"
        self.spawn_seed = RANDOM.getrandbits(48)
        self.refresh()

    def advance(self, keys, pressed):
        if self.mode != "play":
            return
        g = self.g
        if g.frame == 0 and not self.data:
            waiting = False
            for i,bot in enumerate(self.bots):
                if isinstance(bot,Commander):
                    bot.poll(g.observe(i,full_view=self.full_view))
                    if bot.failures:
                        self.mode = "menu"
                        self.message = SIDES[i]+" API "+bot.status+"，未开战。按 L 检查接口、密钥、模型权限或余额。"
                        return
                    waiting |= bot.policy.plan is None
                    self.reasons[i] = "等待首条指令" if bot.pending else "已连接"
            if waiting:
                return
            for key in self.score_keys:
                self.scores.setdefault(key, Score())
        if g.frame % SUBSTEPS == 0:
            if self.data:
                self.entry = self.data["steps"][self.index]
                self.actions = self.entry["actions"]
                self.reasons = self.entry["reasons"]
            else:
                self.actions = []
                self.reasons = ["", ""]
                for i, bot in enumerate(self.bots):
                    if not g.tanks[i].hp:
                        self.actions.append(None)
                        continue
                    obs = g.observe(i, full_view=self.full_view)
                    self.actions.append(
                        bot.act(obs)
                        if bot
                        else manual(obs, keys, self.mouse, pressed or self.queued)
                    )
                    self.reasons[i % 2] = bot.reason if bot else "手动"
                self.queued = False
            g.begin({i: a for i, a in enumerate(self.actions) if a is not None})
        elif self.player is not None:
            g.change_move(self.player, *movement(keys))
        if self.data:
            replay.playback_tick(g, self.entry)
        else:
            g.tick()
        for e in g.events:
            if e["kind"] in ("hit","self_hit") and e["frame"] == g.frame:
                self.hit = (g.frame, e["actor"] % 2, e["kind"]=="self_hit")
        if (
            g.frame % SUBSTEPS == 0
            or g.done
            or (self.data and self.entry["frame"] == g.frame)
        ):
            if self.data:
                replay.verify(g, self.entry)
                self.index += 1
                if self.index == len(self.data["steps"]):
                    if self.data["final"] != g.snapshot():
                        raise ValueError("回放状态异常")
                    self.mode = "end"
            else:
                self.recording.append(self.actions, self.reasons)
                if g.done:
                    for side, key in enumerate(self.score_keys):
                        self.scores[key].record(side, g.winner, self.bots[side])
                    self.latest = (self.recording.save(self.replay_folder)
                                   if self.replay_folder else self.recording.save())
                    self.mode = "end"

    def command(self, cmd):
        if cmd == "rules" and self.mode == "menu":
            self.mode = "rules"
        elif cmd == "scores":
            self.score_page = 0
            self.mode = "scores"
        elif cmd == "start":
            if self.mode == "end":
                self.spawn_seed = RANDOM.getrandbits(48)
                self.refresh()
            self.start()
        elif cmd == "replay" and self.latest:
            self.start(self.latest)
        elif cmd == "api" and self.mode == "menu":
            from .api_settings import Settings
            self.settings = Settings(self.profiles)
            self.mode = "settings"
        elif cmd == "view" and self.mode == "menu":
            self.full_view = not self.full_view
        elif cmd == "assist" and self.mode == "menu":
            self.assist = not self.assist
        elif cmd == "next":
            in_game = self.mode != "menu"
            previous = self.g if in_game else self.preview
            if in_game:
                self.leave()
            self.message = ""
            while True:
                self.seed = RANDOM.randrange(100000, 1000000)
                self.spawn_seed = self.seed
                self.refresh()
                if self.preview.walls != previous.walls:
                    break
            if in_game:
                self.start()
        elif cmd == "menu":
            self.leave()
        elif cmd == "pause":
            self.mode = "paused" if self.mode == "play" else "play"
            self.queued = False
        elif isinstance(cmd, tuple):
            self.change(*cmd)

    def handle(self, e):
        if e.type == pg.QUIT:
            self.leave()
            return False
        if self.mode == "rules":
            if e.type == pg.KEYDOWN or (e.type == pg.MOUSEBUTTONDOWN and e.button == 1):
                self.mode = "menu"
                self.buttons.clear()
            return True
        if self.mode == "scores":
            if e.type == pg.KEYDOWN and e.key in (pg.K_LEFT, pg.K_RIGHT):
                self.score_page = (self.score_page + (1 if e.key == pg.K_RIGHT else -1)) % max(1, (len(self.scores)+7)//8)
            elif e.type in (pg.KEYDOWN, pg.MOUSEBUTTONDOWN):
                self.mode = "menu"
                self.buttons.clear()
            return True
        if self.mode=="settings":
            result = self.settings.handle(e,self.mouse)
            if result is not None:
                if result is not False and self.profile_path is not None:
                    try:
                        save_profiles(self.profile_path,result)
                    except (OSError,ValueError):
                        self.settings.error = "保存失败，请检查密钥和本地目录权限。原配置未修改。"
                        return True
                self.settings = None
                self.mode = "menu"
                if result is not False:
                    self.profiles = result
                    self.select_profiles()
                    self.refresh()
                    self.message = "配置已保存。确认双方后按 Enter 开始，API 调用可能产生费用。" if result else "已清空接口配置"
            return True
        if (
            e.type == pg.WINDOWFOCUSLOST
            and self.mode == "play"
            and self.player is not None
        ):
            self.command("pause")
        if e.type == pg.MOUSEBUTTONDOWN and e.button == 1:
            if self.mode == "play":
                self.queued = True
            else:
                for rect, cmd in self.buttons:
                    if rect.collidepoint(self.mouse):
                        self.command(cmd)
                        break
        if e.type == pg.KEYDOWN:
            k = e.key
            if (
                k == pg.K_n
                or getattr(e, "scancode", None) == pg.KSCAN_N
                or getattr(e, "unicode", "").lower() == "n"
            ):
                if not getattr(e, "repeat", False):
                    self.command("next")
                return True
            if self.mode == "menu":
                if k == pg.K_ESCAPE:
                    return False
                if k in (pg.K_UP, pg.K_DOWN):
                    self.focus = (self.focus + (1 if k == pg.K_DOWN else -1)) % len(
                        self.rows
                    )
                if k in (pg.K_LEFT, pg.K_RIGHT):
                    self.change(self.focus, 1 if k == pg.K_RIGHT else -1)
                if k == pg.K_RETURN:
                    self.command("start")
                if k == pg.K_r:
                    self.command("replay")
                if k == pg.K_h:
                    self.command("rules")
                if k == pg.K_TAB:
                    self.command("scores")
                if k == pg.K_l:
                    self.command("api")
            elif self.mode == "end":
                if k in (pg.K_ESCAPE, pg.K_m):
                    self.command("menu")
                elif k == pg.K_r:
                    self.command("replay")
                elif k == pg.K_RETURN:
                    self.command("start")
            elif k == pg.K_ESCAPE:
                self.command("pause")
            elif k == pg.K_m and self.mode == "paused":
                self.command("menu")
            elif k == pg.K_SPACE and self.player is None:
                self.slow = not self.slow
        return True

    def button(self, rect, txt, cmd, primary=False):
        r = pg.Rect(rect)
        hover = r.collidepoint(self.mouse)
        fill = (
            ("#dcffa5" if hover else ACCENT)
            if primary
            else ("#2a4859" if hover else "#192e40")
        )
        box(self.s, r, fill, None if primary else EDGE, 7)
        label(
            self.s,
            txt,
            r.center,
            18 if primary else 16,
            INK if primary else TEXT,
            "center",
            True,
        )
        self.buttons.append((r, cmd))

    def menu(self):
        s = self.s
        for x in range(0, 1040, 40):
            pg.draw.line(s, "#0d1926", (x, 0), (x, 816))
        for y in range(0, 816, 40):
            pg.draw.line(s, "#0d1926", (0, y), (1040, y))
        # Custom turret insignia
        box(s, (40, 39, 62, 62), ACCENT, r=13)
        reticle(s, 71, 70, INK, 19)
        pg.draw.line(s, INK, (71, 70), (88, 53), 5)
        label(s, "装甲交锋", (120, 24), 40, TEXT, bold=True)
        label(s, "A R M O R   /   D U E L", (123, 83), 15, ACCENT, bold=True, mono=True)
        self.button((357,40,176,46),"对战记录    Tab","scores")
        self.button((551,40,202,46),"大模型设置    L","api")
        label(s, "坦克竞技场", (1000, 45), 19, TEXT, "topright", True)
        label(
            s,
            "1 vs 1   /   90 SEC",
            (1000, 78),
            15,
            MUTED,
            "topright",
            mono=True,
        )
        pg.draw.line(s, EDGE, (40, 126), (1000, 126))
        label(s, "战场预览", (40, 153), 21, TEXT, bold=True)
        label(
            s,
            f"随机迷宫   /   #{self.seed}",
            (628, 156),
            17,
            MUTED,
            "topright",
        )
        world = pg.Surface((W, H))
        arena(world, self.preview)
        for i, t in enumerate(self.preview.tanks):
            pg.draw.circle(world, TEAMS[i % 2], (t.x, t.y), 41, 2)
            tank(world, t.x, t.y, t.angle, i % 2, 2)
        s.blit(pg.transform.smoothscale(world, (588, 392)), (40, 201))
        for x, txt, c in [(40, "蓝方出生点", BLUE), (184, "橙方出生点", ORANGE)]:
            pg.draw.circle(s, c, (x + 6, 621), 5)
            label(s, txt, (x + 21, 621), 15, MUTED, "midleft")
        self.button((295, 604, 177, 36), "玩法与规则    H", "rules")
        self.button((482, 604, 146, 36), "随机换图    N", "next")
        box(s, (660, 154, 340, 486), PANEL, EDGE, 14)
        label(s, "对局设置", (684, 178), 21, TEXT, bold=True)
        label(s, "AI 全局视野", (973, 185), 15, MUTED, "topright")
        for i, (key, value, _) in enumerate(self.rows):
            y = 242 + i * 82
            active = self.focus == i
            box(
                s,
                (680, y, 300, 52),
                "#1b3140" if active else BG,
                ACCENT if active else EDGE,
                7,
            )
            label(s, key, (696, y + 26), 15, MUTED, "midleft")
            label(s, value, (860, y + 26), 17, TEXT, "center", True)
            for d, x in [(-1, 770), (1, 956)]:
                rect = pg.Rect(x - 20, y, 40, 52)
                pg.draw.lines(
                    s,
                    ACCENT if rect.collidepoint(self.mouse) or active else MUTED,
                    False,
                    [(x - d * 3, y + 20), (x + d * 3, y + 26), (x - d * 3, y + 32)],
                    2,
                )
                self.buttons.append((rect, (i, d)))
            self.buttons.append((pg.Rect(680, y, 300, 52), (i, 1)))
        self.button(
            (680, 506, 300, 56),
            "开始对战    Enter" if not self.choices[0] else "开始观战    Enter",
            "start",
            True,
        )
        if self.latest:
            self.button((680, 575, 300, 45), "回放上一局    R", "replay")
        else:
            label(s, "对局结束后可在此回放", (830, 598), 15, MUTED, "center")
        pg.draw.line(s, EDGE, (40, 675), (1000, 675))
        for x, k, t in [
            (40, "WASD", "移动"),
            (206, "鼠标", "瞄准"),
            (364, "左键", "射击"),
            (522, "ESC", "暂停"),
            (674, "空格", "观战慢放"),
            (866, "N", "随机换图"),
        ]:
            rect = pg.Rect(x, 700, 64 if k == "WASD" else 50, 33)
            box(s, rect, PANEL, EDGE, 5)
            label(s, k, rect.center, 15, TEXT, "center", True)
            label(s, t, (rect.right + 10, 717), 15, MUTED, "midleft")
        label(
            s,
            self.message
            or "每车 3 点生命。击毁对方，或在 90 秒结束时保有更多生命即可获胜。小心自己的反弹炮弹！",
            (40, 759),
            15,
            ORANGE if self.message else MUTED,
        )

    def battle(self):
        s, g = self.s, self.g
        arena(self.field, g, self.player)
        for i, t in enumerate(g.tanks[:2]):
            x = 40 if i == 0 else 720
            c = TEAMS[i]
            label(
                s,
                SIDES[i] + "   /   " + self.display_name(self.players[i]),
                (x, 18),
                19,
                c,
                bold=True,
            )
            for j, member in enumerate(g.tanks[i::2]):
                y = 57 + j * 17
                for n in range(3):
                    box(s, (x + n * 55, y, 49, 12), c if n < member.hp else EDGE, r=3)
                box(s, (x + 180, y, 100, 12), EDGE, r=3)
                if member.hp and g.ricochet:
                    available = g.ammo(i+2*j)
                    for k in range(MAX_BULLETS):
                        box(s,(x+180+20*k,y,17,12),ACCENT if k<available else EDGE,r=3)
                elif member.hp:
                    box(
                        s,
                        (x + 180, y, round(100 * (1 - member.cd / g.cooldown)), 12),
                        ACCENT,
                        r=3,
                    )
            label(
                s,
                f"装填 {math.ceil(t.cd*10/FPS)/10:.1f}s" if t.cd and not g.team
                else "可用弹药" if g.ricochet else "双队对战" if g.team else "就绪",
                (x + 280, 24 if g.team else 73),
                14,
                MUTED,
                "topright",
            )
            if not self.data:
                score = self.scores.get(self.score_keys[i], Score())
                label(s, f"{score.games} 场  {score.wins} 胜   {score.rate}", (x, 82), 15, c, "midleft", True)
        seconds = math.ceil((LIMIT - g.frame) / FPS)
        label(
            s,
            f"{seconds // 60:02}:{seconds % 60:02}",
            (520, 37),
            38,
            TEXT,
            "center",
            True,
            True,
        )
        mode = "回放" if self.data else "观战" if self.player is None else "实战"
        label(
            s,
            f"{mode}   /   迷宫 #{g.seed}"
            if g.layout == "M"
            else f"历史回放   /   #{g.seed}",
            (520, 74),
            15,
            MUTED,
            "center",
        )
        if self.player is not None:
            if self.players[1-self.player] in SLOTS:
                label(s,self.reasons[1-self.player],(995,791),15,TEAMS[1-self.player],"topright")
            label(
                s,
                "WASD  移动     鼠标  瞄准     左键  射击     ESC  暂停     N  换图重开",
                (40, 763),
                16,
                MUTED,
            )
            if FIELD.collidepoint(self.mouse) and self.mode == "play":
                reticle(s, *self.mouse, TEXT)
        else:
            label(
                s,
                "空格  "
                + ("0.25×" if self.slow else "1.0×")
                + "    ESC  暂停    N  换图重开",
                (40, 763),
                16,
                MUTED,
            )
            for i, reason in enumerate(self.reasons):
                label(s, SIDES[i]+"  "+reason, (445+205*i, 763), 16, TEAMS[i])
        if self.hit:
            frame, i, own = self.hit
            if g.frame - frame < 42:
                pg.draw.rect(s, TEAMS[i], FIELD, 3)
            label(
                s,
                f"{frame / FPS:.2f} s    {SIDES[i]}{'自伤' if own else '命中'}",
                (1000, 763),
                16,
                TEAMS[i],
                "topright",
                True,
            )
        if self.data:
            for x, side in self.replay_marks:
                pg.draw.line(s, TEAMS[side], (x, 742), (x, 751), 3)
            pg.draw.line(
                s,
                ACCENT,
                (40, 743),
                (40 + W * g.frame / self.data["final"]["frame"], 743),
                2,
            )
        if self.mode=="play" and not self.data and not g.frame and any(n in SLOTS for n in self.players):
            box(s,(240,355,560,92),PANEL,EDGE,14)
            label(s,"正在等待大模型的首条战术指令",(520,384),21,TEXT,"center",True)
            label(s,"计时尚未开始   /   Esc 暂停后按 M 返回",(520,418),16,MUTED,"center")
        if self.mode not in ("end", "paused"):
            return
        s.blit(self.shade, (0, 0))
        box(s, (276, 260, 488, 282), PANEL, EDGE, 16)
        paused = self.mode == "paused"
        result = (
            "已暂停"
            if paused
            else "对局中止"
            if not g.done
            else "平局"
            if g.winner == -1
            else SIDES[g.winner] + "获胜"
        )
        label(s, result, (520, 321), 32, TEXT, "center", True)
        label(
            s,
            f"用时  {g.frame / FPS:.2f} s    /    #{g.seed}    /    N  换图重开",
            (520, 370),
            16,
            MUTED,
            "center",
        )
        for i in (0, 1):
            members = g.tanks[i::2]
            if not self.data:
                score = self.scores.get(self.score_keys[i], Score())
                label(s, f"{self.display_name(self.players[i])}   {score.rate}",
                      (417 + 206 * i, 440), 15, TEAMS[i], "center", True)
            label(
                s,
                f"{SIDES[i]}命中  {sum(t.hits for t in members)} / {sum(t.shots for t in members)}",
                (417 + 206 * i, 412),
                17,
                TEAMS[i],
                "center",
                True,
            )
        self.button(
            (300, 461, 134, 52),
            "继续" if paused else "新对局" if self.data else "随机换位重赛",
            "pause" if paused else "start",
            True,
        )
        if not paused:
            self.button((453, 461, 134, 52), "回放   R", "replay")
        self.button((606, 461, 134, 52), "菜单   M", "menu")

    def scoreboard(self):
        rows = sorted(self.scores.items(), key=lambda item: -item[1].wins)
        box(self.s, (40, 66, 960, 684), PANEL, EDGE, 16)
        label(self.s, "对战记录", (80, 103), 30, TEXT, bold=True)
        label(self.s, "本次游戏   /   按胜场排序", (956, 124), 16, MUTED, "midright")
        label(self.s, "参战方", (80, 188), 17, MUTED, "midleft")
        columns = (426, 492, 554, 616, 702, 814, 920)
        has_api = any(k[0]=="API" for k in self.scores)
        if not has_api:
            columns = (445,565,685,805,912)
        for x, heading in zip(columns, ("总场次", "胜", "负", "平", "胜率", "API 失败", "本地接管")):
            label(self.s, heading, (x, 188), 16, MUTED, "center")
        if not rows:
            label(self.s, "开战后，这里会显示玩家和模型的战绩。", (520, 410), 19, MUTED, "center")
        start = self.score_page * 8
        for i, ((source, model), score) in enumerate(rows[start:start+8]):
            y = 240 + i * 51
            pg.draw.line(self.s, EDGE, (80, y-25), (956, y-25))
            name = "API · " + model if source == "API" else self.display_name(model)
            if font(18).size(name)[0] > 300:
                name = name[:9] + "…" + name[-6:]
            label(self.s, name, (80, y), 18, TEXT, "midleft")
            api = (score.failures, score.fallbacks) if source == "API" else ("—", "—")
            values = (score.games, score.wins, score.losses, score.draws, score.rate, *api)
            for x, value in zip(columns, values):
                label(self.s, value, (x, y), 18, ACCENT if x == columns[4] else TEXT, "center")
        label(self.s, "胜率 = 胜场 ÷ 完整参战场次，含平局。" + ("  API 失败按请求计，本地接管按切换次数计。" if has_api else ""),
              (520, 648), 16, MUTED, "center")
        hint = "左右翻页    " if len(rows)>8 else ""
        label(self.s, hint + "Tab 或点击返回菜单    /    退出游戏后清零", (520, 699), 16, MUTED, "center")

    def draw(self):
        self.buttons.clear()
        self.s.fill(BG)
        if self.mode=="settings":
            self.settings.draw(self.s)
        elif self.mode == "rules":
            box(self.s, (74, 54, 892, 708), PANEL, EDGE, 16)
            label(self.s, "玩法与规则", (120, 92), 32, TEXT, bold=True)
            rules = [
                ("如何获胜", "每车 3 点生命，命中一次扣 1 点。先击毁对方获胜。", "90 秒后生命更多的一方获胜，生命相同则平局。"),
                ("驾驶坦克", "WASD 移动，鼠标瞄准，左键开火。移动时也能瞄准。", "每炮装填 0.8 秒。用这段时间侧移躲弹，或退到墙后。"),
                ("反弹炮弹", "炮弹撞墙会反弹。带黄色外圈的炮弹也能击中发射者。", "每车最多有 5 发炮弹在场。命中或飞满 5 秒后归还弹药。"),
                ("对战与回放", "AI 能看到全场，但炮弹不能穿墙。观战时按空格慢放。", "Esc 暂停，N 换图重开。结算后按 R 回放，按 M 返回菜单。")]
            for i,(heading,first,second) in enumerate(rules):
                y=180+i*118
                label(self.s,heading,(120,y),21,ACCENT,bold=True)
                label(self.s,first,(293,y),19,TEXT)
                label(self.s,second,(293,y+39),18,MUTED)
                pg.draw.line(self.s,EDGE,(120,y+90),(915,y+90))
            label(self.s,"按任意键或点击返回菜单",(520,701),18,TEXT,"center")
        elif self.mode == "scores":
            self.scoreboard()
        elif self.mode == "menu":
            self.menu()
        else:
            self.battle()
        return self.s


class FrameClock:
    """Use absolute deadlines so Windows timer overshoot doesn't accumulate."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = self.deadline = time.perf_counter()
        self.remainder = 0.

    def steps(self, elapsed, slow):
        # Round to the nearest tick. Small timing errors carry over, while
        # long stalls cannot force a whole run of updates before rendering.
        self.remainder += min(elapsed * FPS, 2.) * (.25 if slow else 1.)
        count = int(self.remainder + .5)
        self.remainder -= count
        return count

    def tick(self):
        self.deadline+=1/FPS
        now=time.perf_counter()
        if now<self.deadline:
            time.sleep(self.deadline-now)
            now=time.perf_counter()
        if now-self.deadline>1/FPS:
            self.deadline=now
        elapsed=now-self.last
        self.last=now
        return elapsed


def run(path=None):
    pg.display.init()
    pg.font.init()
    try:
        info = pg.display.Info()
        scale = min(1, (info.current_h - 90) / SIZE[1], (info.current_w - 40) / SIZE[0])
        size = tuple(round(v * scale) for v in SIZE)
        screen = pg.display.set_mode(size)
        pg.key.stop_text_input()
        pg.display.set_caption("装甲交锋   /   ARMOR DUEL")
        app = App(profile_path=PROFILE_PATH)
        # Load large HUD and result fonts before the first fight.
        font(38, True, True)
        font(32, True)
        font(17, True)
        if path:
            app.start(path)
        clock = FrameClock()
        while True:
            dt = clock.tick()
            previous = app.g if app.mode == "play" else None

            def mouse(p):
                return tuple(round(x / scale) for x in p)

            app.mouse = mouse(pg.mouse.get_pos())
            for e in pg.event.get():
                if hasattr(e, "pos"):
                    app.mouse = mouse(e.pos)
                if not app.handle(e):
                    return
            starting = app.mode == "play" and app.g is not previous
            if app.mode == "play" and not starting:
                for _ in range(clock.steps(dt, app.slow)):
                    app.advance(pg.key.get_pressed(), pg.mouse.get_pressed()[0])
            pg.mouse.set_visible(
                not (
                    app.mode == "play"
                    and app.player is not None
                    and FIELD.collidepoint(app.mouse)
                )
            )
            if size == SIZE:
                screen.blit(app.draw(),(0,0))
            else:
                pg.transform.smoothscale(app.draw(), size, screen)
            pg.display.flip()
            if starting:
                # Exclude menu time, model loading and cold first draw.
                clock.reset()
    finally:
        pg.quit()
