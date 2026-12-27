"""Package frozen combat weights with the delayed local search controller."""
import sys
import json
from datetime import datetime
from pathlib import Path
from shutil import copyfile

from game.config import ROOT
from training.refine import SEEDS


def package(study):
    name = datetime.now().strftime("v6_%Y%m%d_%H%M%S_%f")
    out = ROOT/"results"/name
    out.mkdir()
    for s in SEEDS:
        src = ROOT/"models"/f"tactical_s{s}_{study.name}"/"step_233472.npz"
        dest = ROOT/"models"/f"tactical_s{s}_{name}"/src.name
        dest.parent.mkdir()
        copyfile(src,dest)
        meta = json.loads(src.with_suffix(".json").read_text())
        meta.update(revision="v6",stage="search",parent=src.relative_to(ROOT).as_posix(),search_after_seconds=18)
        for p in [dest.with_suffix(".json"),dest.parent/"config.json"]:
            p.write_text(json.dumps(meta,indent=2))
        (dest.parent/"complete.json").write_text(json.dumps(dict(path=dest.relative_to(ROOT).as_posix(),steps=meta["steps"])))
    return out


if __name__ == "__main__":
    print(package(Path(sys.argv[1])))
