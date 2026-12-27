"""Pygame drawing primitives. All arena coordinates are logical pixels."""

import math
import os
from functools import lru_cache
from pathlib import Path

import pygame as pg

from .config import BULLET_RADIUS, H, W

BG = "#09131f"
PANEL = "#101f2f"
EDGE = "#284050"
TEXT = "#edf6fc"
MUTED = "#97afc2"
BLUE, ORANGE = "#55def2", "#ff9963"
TEAMS = (BLUE, ORANGE)
ACCENT = "#c5f575"
INK = "#10202a"


@lru_cache(maxsize=64)
def font(size, bold=False, mono=False):
    name = (
        ("consola" + ("b" if bold else "") + ".ttf")
        if mono
        else ("msyhbd.ttc" if bold else "msyh.ttc")
    )
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
    return pg.font.Font(
        str(path)
        if path.exists()
        else pg.font.match_font("microsoftyahei,notosanscjk,simhei,arial", bold=bold),
        size,
    )


@lru_cache(maxsize=256)
def rendered_label(text, size, col, bold, mono):
    return font(size, bold, mono).render(text, True, col)


def label(s, txt, pos, size=16, col=TEXT, anchor="topleft", bold=False, mono=False):
    img = rendered_label(str(txt), size, col, bold, mono)
    s.blit(img, img.get_rect(**{anchor: pos}))


def box(s, rect, fill, outline=None, r=8):
    pg.draw.rect(s, fill, rect, border_radius=r)
    if outline:
        pg.draw.rect(s, outline, rect, 1, border_radius=r)


def reticle(s, x, y, color, r=12):
    pg.draw.circle(s, color, (x, y), r, 1)
    for u, v in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        pg.draw.line(
            s,
            color,
            (x + u * (r - 4), y + v * (r - 4)),
            (x + u * (r + 4), y + v * (r + 4)),
            2,
        )
    pg.draw.circle(s, color, (x, y), 2)


def tank(s, x, y, angle, team, scale=1):
    c = TEAMS[team]
    dark = ("#1f718b", "#ae5234")[team]
    x, y = round(x), round(y)
    k = scale

    def plate(a, b, w, h, color, r=2):
        pg.draw.rect(
            s, color, (x + a * k, y + b * k, w * k, h * k), border_radius=r * k
        )

    pg.draw.circle(s, "#07131d", (x + 2 * k, y + 4 * k), 17 * k)
    plate(-12, -12, 24, 24, dark)
    for y0 in (-14, 8):
        plate(-14, y0, 28, 7, "#081720")
        plate(-13, y0 + 1, 26, 5, c)
        for dx in range(-10, 12, 5):
            plate(dx, y0 + 1, 2, 5, dark, 0)
    plate(-13, -8, 26, 16, c)
    plate(-11, -6, 22, 12, dark)
    for dx in (-10, 8):
        plate(dx, -4, 2, 8, INK, 0)

    def at(d):
        return x + round(math.cos(angle) * d * k), y + round(math.sin(angle) * d * k)

    for col, width in [(INK, 8), (c, 5)]:
        pg.draw.line(s, col, (x, y), at(23), k * width)
    pg.draw.line(s, TEXT, at(19), at(22), 6 * k)
    for col, radius in [(INK, 10), (dark, 8), (c, 6)]:
        pg.draw.circle(s, col, (x, y), radius * k)
    pg.draw.circle(s, TEXT, (x - k, y - k), 2 * k)


def maze_walls(s, walls):
    # Draw all rails in layers to keep T-junctions flush.
    for padding, drop, color in [
        (0, 4, "#091722"),
        (0, 0, "#7495ad"),
        (1, 1, "#314e63"),
        (3, 0, "#496a80"),
    ]:
        for l, t, r, b in walls:
            box(
                s,
                (
                    l + padding,
                    t + padding + drop,
                    r - l - 2 * padding,
                    b - t - 2 * padding,
                ),
                color,
                r=3,
            )
    for l, t, r, b in walls:
        if r - l > b - t:
            ends = [(l + 7, t + 7), (r - 7, t + 7)]
        else:
            ends = [(l + 7, t + 7), (l + 7, b - 7)]
        for p in ends:
            pg.draw.circle(s, "#1b384f", p, 4)
            pg.draw.circle(s, "#9fbdca", p, 2)


@lru_cache(maxsize=8)
def terrain(layout, walls):
    s = pg.Surface((W, H))
    s.fill("#122434")
    for x in range(0, W, 32):
        pg.draw.line(s, "#192e40", (x, 0), (x, H))
    for y in range(0, H, 32):
        pg.draw.line(s, "#192e40", (0, y), (W, y))
    for x in range(32, W, 64):
        for y in range(32, H, 64):
            pg.draw.circle(s, "#304455", (x, y), 1)
    if layout == "M":
        maze_walls(s, walls)
    for l, t, r, b in () if layout == "M" else walls:
        w, h = r - l, b - t
        box(s, (l + 3, t + 7, w, h), "#081622", r=5)
        box(s, (l, t, w, h), "#293f50", "#628197", 4)
        box(s, (l + 2, t + 2, w - 4, h - 9), "#3b5569", "#7992a3", 3)
        box(s, (l + 8, t + 8, w - 16, h - 21), "#334c60", "#263e51", 2)
        for k in range(0, w - 24, 12):
            pg.draw.line(s, "#758e9e", (l + 10 + k, t + 16), (l + 16 + k, t + 10), 3)
        for x in (l + 7, r - 7):
            pg.draw.circle(s, "#94a8b3", (x, b - 12), 2)
    pg.draw.rect(s, "#446174", s.get_rect(), 2)
    for x in range(32, W, 32):
        for y in (0, H - 5):
            pg.draw.line(s, "#628095", (x, y), (x, y + 4))
    return s


def arena(s, g, player=None):
    s.blit(terrain(g.layout, g.walls), (0, 0))
    for b in g.bullets:
        p = (round(b.x), round(b.y))
        pg.draw.line(
            s, TEAMS[b.owner % 2], p, (b.x - b.vx * 0.045, b.y - b.vy * 0.045), 4
        )
        pg.draw.circle(s, "#fff4d6", p, BULLET_RADIUS)
        if g.self_damage and b.reflected:
            pg.draw.circle(s, "#ffcf62", p, 7, 1)
    for i, t in enumerate(g.tanks):
        if t.hp:
            tank(s, t.x, t.y, t.angle, i % 2)
            if i == player:
                pg.draw.circle(s, TEAMS[i], (round(t.x), round(t.y)), 23, 1)
            for j in range(t.hp):
                pg.draw.rect(s, TEAMS[i % 2], (t.x - 11 + j * 8, t.y - 26, 6, 3))
        else:
            reticle(s, round(t.x), round(t.y), ORANGE, 21)
