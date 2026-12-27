"""Independent paired evaluation. Never append to a legacy evaluation."""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from training.refine import SEEDS, STYLES, parent
from training.tactical_eval import series
from game.config import ROOT, TEST_GROUPS


def evaluate(study, reference=None):
    import pandas as pd
    out = study / datetime.now().strftime("paired_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out,flush=True)
    plan = dict(original=TEST_GROUPS, fresh=[600000000,700000000],
                opponents=STYLES,sides=[0,1],scenes_per_set=25)
    jobs = []
    revision = study.name.split("_")[0]
    if revision in ("v4","v5","v6"):
        plan["fresh"] = [800000000,900000000]
    prior = "v5" if revision == "v6" else "v4"
    with ProcessPoolExecutor(10) as pool:
        for s in SEEDS:
            new = ROOT/"models"/f"tactical_s{s}_{study.name}"/parent(s).name
            if revision in ("v5","v6"):
                new = new.with_name("step_233472.npz")
            for cohort in ("original","fresh"):
                baseline = ("v2",parent(s))
                if revision in ("v5","v6"):
                    import json
                    baseline = (prior,ROOT/json.loads(new.with_suffix(".json").read_text())["parent"])
                for method,path in (baseline,(revision,new)):
                    if reference and method == prior:
                        continue
                    jobs.append(pool.submit(series,out,cohort,method,s,path,plan))
        df = pd.concat([pd.read_csv(j.result()) for j in jobs],ignore_index=True)
    if reference and revision in ("v5","v6"):
        old = pd.read_csv(reference)
        old = old[old.group==prior]
        for s in SEEDS:
            meta = ROOT/"models"/f"tactical_s{s}_{study.name}"/"config.json"
            expected = ROOT/json.loads(meta.read_text())["parent"]
            for r in old[old.training_seed==s].itertuples():
                assert Path(r.orange if r.side else r.blue)==expected
        df = pd.concat([df,old],ignore_index=True)
    for key in ("win","draw","loss"):
        df[key] = (df.outcome==key).astype(int)
    assert df.replay.is_unique and len(df)==3600
    pairs = df.pivot(index=["cohort","seed","opponent","side","training_seed"],columns="group",values="win")
    assert not pairs.isna().any().any()
    pairs.to_csv(out/"pairs.csv")
    df.to_csv(out/"matches.csv",index=False)
    summarize(out)


def summarize(out):
    import pandas as pd
    df = pd.read_csv(out/"matches.csv")
    df["silent"] = (df.shots==0).astype(int)
    df["timeout"] = (df.seconds>=90).astype(int)
    for key in ("","opponent","training_seed","side"):
        summary = df.groupby(["cohort","group"]+([key] if key else []))[["win","draw","loss","hits","shots"]].sum()
        summary["win_rate"] = summary.win/summary[["win","draw","loss"]].sum(axis=1)
        summary["accuracy"] = summary.hits/summary.shots
        summary[["silent","timeout"]] = df.groupby(["cohort","group"]+([key] if key else []))[["silent","timeout"]].sum()
        summary.to_csv(out/((key or "summary")+".csv"))
        print(summary)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv)>2 else None)
