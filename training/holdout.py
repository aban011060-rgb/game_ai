"""Final holdout. Compare V6 and V2 on maps outside earlier evaluation blocks."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import sys

from training.refine import SEEDS, STYLES, parent
from training.refine_eval import summarize
from training.tactical_eval import series
from game.config import ROOT


def holdout(study):
    import pandas as pd
    out = study/datetime.now().strftime("holdout_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out,flush=True)
    plan = dict(holdout=[1000000000],opponents=STYLES,sides=[0,1],scenes_per_set=25)
    with ProcessPoolExecutor(6) as pool:
        jobs = []
        for s in SEEDS:
            new = ROOT/"models"/f"tactical_s{s}_{study.name}"/"step_233472.npz"
            for method,path in (("v2",parent(s)),("v6",new)):
                jobs.append(pool.submit(series,out,"holdout",method,s,path,plan))
        df = pd.concat([pd.read_csv(t.result()) for t in jobs],ignore_index=True)
    for k in ("win","draw","loss"):
        df[k] = (df.outcome==k).astype(int)
    pairs = df.pivot(index=["seed","opponent","side","training_seed"],columns="group",values="win")
    assert len(pairs)==450 and not pairs.isna().any().any() and df.replay.is_unique
    pairs.to_csv(out/"pairs.csv")
    df.to_csv(out/"matches.csv",index=False)
    summarize(out)


if __name__ == "__main__":
    holdout(Path(sys.argv[1]).resolve())
