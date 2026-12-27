"""Paired comparison of the previous continuous PPO and frozen local policies."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from agents.controllers import RuleAgent
from game.config import ROOT, TEST_GROUPS, VERSION, walls_for
from training.evaluate import match
from training.train import check_saved, write_json

OLD = ROOT / "results/maze_20261222_145825"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def series(out, cohort, method, seed, candidate, plan):
    tag = f"{cohort}_{method}_{seed}"
    if method == "continuous":
        import torch
        torch.set_num_threads(1)
    agent = None if method == "rule" else check_saved(candidate)
    dest = out / tag
    dest.mkdir()
    rows = []
    for test_set, base in enumerate(plan[cohort], 1):
        for scene in range(base, base+plan["scenes_per_set"]):
            walls = walls_for("M",scene)
            for style in plan["opponents"]:
                for side in plan["sides"]:
                    policy = agent or RuleAgent(scene, walls=walls)
                    enemy = RuleAgent(scene+1, style, walls=walls)
                    row = match("M", scene, [str(candidate), style][::1-2*side],
                                dest/"replays", [policy,enemy][::1-2*side])
                    name = ("blue", "orange")[side]
                    outcome = "draw" if row["winner"]==-1 else "win" if row["winner"]==side else "loss"
                    row.update(group=method,training_seed=seed,side=side,opponent=style,outcome=outcome,
                               cohort=cohort,test_set=test_set)
                    for k in ("hits","shots","idle","turn"):
                        row[k] = row[f"{name}_{k}"]
                    rows.append(row)
    with (dest/"matches.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(tag, sum(r["outcome"]=="win" for r in rows),len(rows),flush=True)
    return dest/"matches.csv"


def summarize(out, plan, files):
    import pandas as pd
    from training.analysis import aggregate
    new = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    # Preserve the old tournament. Only reference its original tapes in this new index.
    old = pd.read_csv(OLD/"matches.csv")
    old = old[old.group.isin(["continuous","ppo","rule"])].copy()
    old["cohort"] = "original"
    df = pd.concat([new,old[new.columns]],ignore_index=True)
    if not df.replay.is_unique:
        raise ValueError("回放路径重复")
    for k in ("win","draw","loss"):
        df[k] = (df.outcome==k).astype(int)
    if not ((df.win==(df.side==df.winner)) & (df.draw==(df.winner==-1))).all():
        raise ValueError("胜负归属有误")
    df["timeout"] = (df.seconds>=90).astype(int)
    df["silent"] = (df.shots==0).astype(int)
    for cohort, groups in [("original",("tactical","continuous","ppo")),("unseen",("tactical","imitation","continuous"))]:
        part = df[df.cohort==cohort]
        expected = {(s+i,o,k) for s in plan[cohort] for i in range(plan["scenes_per_set"])
                    for o in plan["opponents"] for k in plan["sides"]}
        for method,seed in [(g,s) for g in groups for s in plan["seeds"]]+[("rule",0)]:
            r = part[(part.group==method)&(part.training_seed==seed)]
            if len(r)!=len(expected) or set(zip(r.seed,r.opponent,r.side))!=expected:
                raise ValueError(f"配对不完整 {cohort} {method} {seed}")
        paired = part[part.group!="rule"].pivot(index=["training_seed","seed","opponent","side"],
                                               columns="group",values="win")
        paired["gain_pp"] = 100*(paired.tactical-paired.continuous)
        paired.to_csv(out/f"pairs_{cohort}.csv")
    new.to_csv(out/"new_matches.csv",index=False,encoding="utf-8-sig")
    df.to_csv(out/"matches.csv",index=False,encoding="utf-8-sig")
    for suffix, keys in [("summary",[]),("by_seed",["training_seed"]),("by_opponent",["opponent"]),
                         ("by_side",["side"]),("by_scene",["seed"])]:
        table = aggregate(df, ["cohort","group",*keys])
        table.to_csv(out/f"{suffix}.csv",index=False)
        if not keys:
            print(table[["cohort","group","win","draw","loss","hits","shots","win_rate","accuracy"]].to_string(index=False))


def evaluate(study):
    study = Path(study)
    plan = read(study/"plan.json")
    if tuple(plan["original"]) != TEST_GROUPS or set(plan["unseen"]) != {400000000,500000000}:
        raise ValueError("测试集与预先约定不一致")
    jobs = []
    for seed in plan["seeds"]:
        model = ROOT/read(study/f"model_tactical_{seed}.json")["path"]
        bc = model.with_name("step_%06d.npz"%plan["warmup"])
        prev = ROOT/read(OLD/f"model_continuous_{seed}.json")["path"]
        for method, path in [("tactical",model),("imitation",bc),("continuous",prev)]:
            meta = read(path.with_suffix(".json"))
            if meta["steps"] != (plan["warmup"] if method=="imitation" else plan["budget"]) or meta["seed"]!=seed:
                raise ValueError(path)
            jobs.append(("unseen", method, seed, path))
        jobs.append(("original", "tactical", seed, model))
    jobs.append(("unseen","rule",0,"rule"))
    out = study/datetime.now().strftime("evaluation_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out,flush=True)
    write_json(out/"protocol.json",dict(**plan,version=VERSION,view="local",updates=False,
               original_source=(OLD/"matches.csv").relative_to(ROOT).as_posix()))
    # Limit resident torch workers on Windows. NumPy inference needs no torch import.
    with ProcessPoolExecutor(max_workers=3) as sb3, ProcessPoolExecutor(max_workers=3) as local:
        tasks = [(sb3 if job[1]=="continuous" else local).submit(series,out,*job,plan) for job in jobs]
        for task in as_completed(tasks):
            task.result()
        files = [job.result() for job in tasks]
    summarize(out,plan,files)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study",type=Path)
    evaluate(parser.parse_args().study)
