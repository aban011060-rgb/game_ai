"""Re-simulate each held-out replay and count shots with a clear line of sight."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game.config import ROOT
from game.replay import load,verify


def audit(row):
    g,data=load(ROOT/row["replay"])
    side=int(row["side"])
    clear=0
    for step in data["steps"]:
        fire=any(e["kind"]=="fire" and e["actor"]==side for e in step["events"])
        if fire and g.visible(side,g.tanks[1-side]):
            clear+=1
        g.step(dict(enumerate(step["actions"])))
        verify(g,step)
    t=g.tanks[side]
    if (g.snapshot()!=data["final"] or not g.done or g.winner!=int(row["winner"])
        or t.hits!=int(row["hits"]) or t.shots!=int(row["shots"]) or g.seed!=int(row["seed"])):
        raise ValueError(row["replay"])
    return dict(group=row["group"],replay=row["replay"],shots=t.shots,hits=t.hits,
                visible_shots=clear,obscured_shots=t.shots-clear)


def verify_study(study):
    with (study/"matches.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=5) as jobs:
        verified=list(jobs.map(audit,rows,chunksize=10))
    with (study/"audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(verified[0]))
        writer.writeheader()
        writer.writerows(verified)
    print(len(verified),"verified")


if __name__=="__main__":
    verify_study(Path(sys.argv[1]))
