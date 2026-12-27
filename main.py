import argparse
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
from game.view import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="装甲交锋 · 双人坦克对战")
    parser.add_argument("--replay", help="打开指定 JSON 回放")
    args = parser.parse_args()
    run(args.replay)
