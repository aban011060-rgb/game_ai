from pathlib import Path

from .maze import maze

ROOT = Path(__file__).resolve().parents[1]
VERSION = "arena-v1"
W, H, R = 960, 640, 16
FPS, SUBSTEPS, LIMIT = 60, 6, 90 * 60
SPEED, TURN, SHOT_SPEED = 150, 180, 360
STEP_DISTANCE = SPEED * SUBSTEPS / FPS
COOLDOWN, MAX_BULLETS, BULLET_LIFE = 8 * SUBSTEPS, 5, 5 * FPS
BULLET_RADIUS = 4
OLD_COOLDOWN = 36
HP = 3
REWARDS = dict(win=10, hit=2, contact=-0.02)
TRAIN_LIMIT = 100_000_000
VALIDATION = 100_000_000
TEST_GROUPS = (200_000_000, 300_000_000)


def walls_for(layout, seed):
    if layout != "M":
        raise ValueError("仅支持随机迷宫，请使用 M 和场景种子")
    return maze(seed)
