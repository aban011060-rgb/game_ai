"""Rebuild tables, curves and replay examples from a completed maze study."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from game.config import ROOT, TEST_GROUPS, TRAIN_LIMIT
from game.replay import replay
from training.study import models

LABELS = {
    "random": "随机",
    "rule": "规则",
    "dqn": "DQN",
    "ppo": "固定 PPO",
    "pool": "历史池 PPO",
    "continuous": "连续 PPO",
}
COLORS = ["#8e9baa", "#21445a", "#4a6fc5", "#159891", "#ed8054", "#9460b0"]


def aggregate(df, keys):
    out = df.groupby(keys).agg(
        games=("outcome", "size"),
        win=("win", "sum"),
        draw=("draw", "sum"),
        loss=("loss", "sum"),
        hits=("hits", "sum"),
        shots=("shots", "sum"),
        seconds=("seconds", "mean"),
        idle=("idle", "mean"),
        turn=("turn", "mean"),
        no_shots=("silent", "sum"),
        timeout=("timeout", "sum"),
        mean_match_p95_ms=("decision_p95_ms", "mean"),
    )
    out["win_rate"] = out.win / out.games
    out["accuracy"] = out.hits / out.shots.replace(0, np.nan)
    return out.reset_index()


def combine(study):
    plan = json.loads((study / "plan.json").read_text())
    files = list((study / "test").glob("*.csv"))
    if len(files) != len(plan["groups"]) * len(plan["seeds"]) + 2:
        raise ValueError("对战清单尚未完整")
    df = pd.concat([pd.read_csv(f) for f in sorted(files)], ignore_index=True)
    scenarios = {
        (s + i, o, k)
        for s in TEST_GROUPS
        for i in range(25)
        for o in ("rule", "chase", "kite")
        for k in range(2)
    }
    for _, rows in df.groupby(["group", "training_seed"]):
        if (
            len(rows) != 300
            or set(zip(rows.seed, rows.opponent, rows.side)) != scenarios
        ):
            raise ValueError("场景配对不完整")
    assert df.replay.is_unique and all((ROOT / p).is_file() for p in df.replay)
    for key in ("idle", "turn", "hits", "shots"):
        df[key] = np.where(df.side == 0, df["blue_" + key], df["orange_" + key])
    for name in ("win", "draw", "loss"):
        df[name] = (df.outcome == name).astype(int)
    assert (df.win == (df.winner == df.side)).all() and (
        df.draw == (df.winner == -1)
    ).all()
    df["silent"] = (df.shots == 0).astype(int)
    df["timeout"] = (df.seconds >= 90).astype(int)
    xy = [
        ast.literal_eval(p)[side] if isinstance(p, str) else (np.nan, np.nan)
        for p, side in zip(df.first_fire, df.side)
    ]
    df["first_x"], df["first_y"] = zip(*xy)
    df.to_csv(study / "matches.csv", index=False, encoding="utf-8-sig")
    per_seed = aggregate(df, ["group", "training_seed"])
    paired = per_seed.pivot(
        index="training_seed", columns="group", values="win_rate"
    ).dropna(subset=["ppo", "pool"])
    paired["gain_pp"] = 100 * (paired.pool - paired.ppo)
    paired.to_csv(study / "paired.csv")
    table = aggregate(df, ["group"]).set_index("group")
    table["seed_mean"] = per_seed.groupby("group").win_rate.mean()
    table["seed_sd"] = per_seed.groupby("group").win_rate.std()
    table = table.reindex([g for g in LABELS if g in table.index])
    table.to_csv(study / "summary.csv")
    per_seed.to_csv(study / "per_seed.csv", index=False)
    for key in ("seed", "test_set", "opponent"):
        aggregate(df, ["group", key]).to_csv(study / f"by_{key}.csv", index=False)
    return df, table, paired


def training_logs(study):
    validation, curves, counts = [], [], []
    for group, seed, path in models(study):
        log = ROOT / "logs" / path.parent.name
        data = pd.read_csv(log / "steps.csv")
        assert data.scene.max() < TRAIN_LIMIT and data.step.is_monotonic_increasing
        assert len(data) == int(path.stem.split("_")[1]) == data.step.iloc[-1]
        for f in sorted(log.glob("validation_*.json")):
            item = json.loads(f.read_text())
            assert (ROOT / item["matches"]).exists()
            validation.append(dict(group=group, training_seed=seed, **item))
        reward = data.win + data.hit + data.contact
        for i in range(0, len(data), 2048):
            part = data.iloc[i : i + 2048]
            curves.append(
                dict(
                    group=group,
                    training_seed=seed,
                    step=part.step.iloc[-1],
                    reward=reward.iloc[i : i + 2048].mean(),
                    net_hits=part.hit.sum() / 2,
                    wall_rate=(part.contact < 0).mean(),
                    games=part.winner.count(),
                )
            )
        if group == "pool":
            assert (data.loc[data.step <= 50000, "opponent"] == "rule").all()
            starts = data.loc[data.winner.shift().notna() & (data.step > 50000)]
            types = []
            for r in starts.itertuples():
                if r.opponent == "rule":
                    types.append("rule")
                else:
                    step = int(Path(r.opponent).stem.split("_")[1])
                    assert step < r.step
                    types.append(
                        "latest" if step == (r.step - 2) // 25000 * 25000 else "earlier"
                    )
            counts.append(
                dict(
                    seed=seed,
                    episodes=len(types),
                    **{k: types.count(k) for k in ("rule", "latest", "earlier")},
                )
            )
    df = pd.DataFrame(curves)
    df.to_csv(study / "curves.csv", index=False)
    pd.DataFrame(validation).to_csv(study / "validation.csv", index=False)
    pd.DataFrame(counts).to_csv(study / "sampling.csv", index=False)
    return df


def examples(df, study):
    # Cover each observed outcome, plus identical starts for fixed vs pool.
    picked = df.sort_values(["seconds", "seed"]).groupby(["group", "outcome"]).head(1)
    first = df[
        (df.seed == TEST_GROUPS[0])
        & (df.training_seed == 11)
        & (df.opponent == "rule")
        & (df.side == 0)
    ]
    samples = pd.concat([picked, first]).drop_duplicates("replay")
    for row in samples.itertuples():
        game = replay(ROOT / row.replay)
        t = game.tanks[row.side]
        assert game.winner == row.winner and t.hits == row.hits and t.shots == row.shots
    samples.to_csv(study / "examples.csv", encoding="utf-8-sig", index=False)
    return samples


def chart(study, df, table, curves):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    if "Microsoft YaHei" in {i.name for i in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for ax in axs.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
    labels = [LABELS[g] for g in table.index]
    ax = axs[0, 0]
    for g, c in zip(LABELS, COLORS):
        d = curves[curves.group == g]
        if d.empty:
            continue
        values = d.groupby("step").reward.mean().rolling(5, min_periods=1).mean()
        ax.plot(values.index / 1000, values, label=LABELS[g], color=c, lw=2)
    ax.set(title="每步奖励 · 跨种子均值，5 批滑动平均", xlabel="决策步数（千）")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax = axs[0, 1]
    bottom = np.zeros(len(table))
    for col, name, c in [
        ("win", "胜", "#158884"),
        ("draw", "平", "#d2dce2"),
        ("loss", "负", "#df825b"),
    ]:
        rate = table[col] / table.games * 100
        ax.bar(labels, rate, bottom=bottom, color=c, label=name, width=0.67)
        bottom += rate.to_numpy()
    ax.set(title="对三种规则对手的胜平负占比（%）", ylim=(0, 116))
    ax.legend(ncol=3, frameon=False, loc="upper center")
    ax = axs[1, 0]
    rate = table.accuracy * 100
    bars = ax.bar(labels, rate, color=COLORS, width=0.65)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(title="实际命中率（%）", ylim=(0, max(0.1, rate.max() * 1.2)))
    ax = axs[1, 1]
    frac = table.timeout / table.games * 100
    bars = ax.bar(labels, frac, color=COLORS, width=0.65)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(title="打满 90 秒的对局占比（%）", ylim=(0, 110))
    fig.savefig(study / "overview.png", dpi=145)
    return fig


def build(folder):
    folder = Path(folder)
    df, table, paired = combine(folder)
    curves = training_logs(folder)
    samples = examples(df, folder)
    chart(folder, df, table, curves)
    return table, paired, samples
