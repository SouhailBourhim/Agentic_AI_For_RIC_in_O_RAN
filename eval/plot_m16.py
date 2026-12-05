"""The figure of M16: SAC and TQC try for champion, and the winner on the testbed.

  uv run python -m eval.plot_m16 --table    once, after the held-out test: copies what the figure needs from the
                                            git-ignored models/m16/*_validation.json and runs/m16/test_result.json
                                            into docs/learn/data/M16-validation.csv and M16-heldout.json (committed)
  uv run python -m eval.plot_m16            draws docs/learn/img/M16-champion.png from committed files only

Panels: (a) validation T1b at each checkpoint, per seed, with the checkpoint each run kept; (b) the held-out test
m16_test, T1a against T1b per seed, the region that passes shaded; (c) the dev benchmark per family, the promoted
v18 against v7 (M09c-selection.csv); (d) the testbed check, v18 - v7 per pair that counts, per scenario, with the
registered thresholds (M16-testbed.json, written by eval.m16_testbed --write). TQC (the promoted learner) in the
accent colour, SAC grey.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from eval.plot_control import ACCENT, IMG, NEUTRAL, titled
from rl.plot_m09h import picked
from sim.plot import GRID, LINE_WIDTH, SURFACE, TEXT, TEXT_MUTED

DATA = Path("docs/learn/data")
MODELS = Path("models/m16")
TEST = Path("runs/m16/test_result.json")
LEARNERS = {"sac": ("SAC", NEUTRAL), "tqc": ("TQC", ACCENT)}
FIELDS = ["learner", "seed", "step", "t1a", "t1b", "reward", "t2_pass", "t1a_pass", "kept"]
FAMILIES = {"f1": "F1 load", "f2": "F2 new goal", "f3": "F3 fast", "f4": "F4 verifier edge",
            "f5": "F5 easy"}
SCENARIOS = {"s1": "S1", "s2": "S2", "s3": "S3"}


def table(models: Path = MODELS, test: Path = TEST, out: Path = DATA) -> None:
    """Copy the checkpoint histories and the held-out scores into committed files (no number is computed here
    except which checkpoint each run kept, by rl.train's rule)."""
    rows = []
    for path in sorted(models.glob("*_seed*_validation.json")):
        learner, seed = path.name.split("_")[0], int(path.name.split("_seed")[1].split("_")[0])
        history = json.loads(path.read_text())
        kept = picked(history)
        rows += [{"learner": learner, "seed": seed, "step": m["step"], "t1a": round(m["t1a_share_positive"], 4),
                  "t1b": round(m["t1b_captured"], 4), "reward": round(m["reward"], 4), "t2_pass": m["t2_pass"],
                  "t1a_pass": m["t1a_pass"], "kept": m is kept} for m in history]
    with (out / "M16-validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = json.loads(test.read_text())
    keep = ("material_cases", "t1a_share_positive", "t1b_captured", "t1a_pass", "t1b_pass", "t2_pass", "pass",
            "reward", "equal_split_reward")
    heldout = {k: result[k] for k in ("split", "material_threshold", "t1a_min", "t1b_min", "min_share")}
    heldout["models"] = {name: {k: m[k] for k in keep} for name, m in result["models"].items()}
    (out / "M16-heldout.json").write_text(json.dumps(heldout, indent=1) + "\n")
    print(f"wrote {out / 'M16-validation.csv'} ({len(rows)} checkpoints) and {out / 'M16-heldout.json'}")


def plot_validation(ax, rows: list[dict]) -> None:
    for learner, (name, colour) in LEARNERS.items():
        for seed in sorted({r["seed"] for r in rows if r["learner"] == learner}):
            run = [r for r in rows if r["learner"] == learner and r["seed"] == seed]
            steps = [r["step"] / 1000 for r in run]
            ax.plot(steps, [r["t1b"] for r in run], color=colour, linewidth=1.0, alpha=0.75)
            kept = [r for r in run if r["kept"]]
            ax.scatter([r["step"] / 1000 for r in kept], [r["t1b"] for r in kept], s=40, color=colour,
                       edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.plot([], [], color=colour, linewidth=LINE_WIDTH, label=f"{name}, 5 seeds")
    ax.scatter([], [], s=40, color=TEXT_MUTED, label="checkpoint kept (T2, T1a ≥ 0.90, then best T1b)")
    ax.set_xlabel("training steps (thousands)", color=TEXT_MUTED, fontsize=8.5)
    ax.set_ylabel("T1b on m10_validation", color=TEXT_MUTED, fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    titled(ax, "(a) validation: T1b at each checkpoint")


def plot_heldout(ax, heldout: dict) -> None:
    t1a_min, t1b_min = heldout["t1a_min"], heldout["t1b_min"]
    ax.fill_between([t1a_min, 1.0], t1b_min, 1.0, color=GRID, alpha=0.5, linewidth=0)
    ax.axvline(t1a_min, color=TEXT_MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.axhline(t1b_min, color=TEXT_MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    for learner, (name, colour) in LEARNERS.items():
        models = {k: m for k, m in heldout["models"].items() if k.startswith(learner)}
        passed = sum(m["pass"] for m in models.values())
        xs = [m["t1a_share_positive"] for m in models.values()]
        ys = [m["t1b_captured"] for m in models.values()]
        ax.scatter(xs, ys, s=46, color=colour, edgecolors=SURFACE, linewidths=1.5, zorder=3,
                   label=f"{name}: {passed} of {len(models)} seeds pass")
        for key, x, y in zip(models, xs, ys, strict=True):
            ax.annotate(key.split("_seed")[1].split("_")[0], (x, y), xytext=(5, -3), textcoords="offset points",
                        fontsize=6.5, color=TEXT_MUTED)
    ax.text(t1a_min + 0.003, t1b_min + 0.01, "passes: T1a ≥ 0.90\nand T1b ≥ 0.50", fontsize=7, color=TEXT_MUTED)
    ax.set_xlim(0.74, 0.97)
    ax.set_ylim(0.40, 0.90)
    ax.set_xlabel("T1a: share of material cases moved the right way", color=TEXT_MUTED, fontsize=8.5)
    ax.set_ylabel("T1b: share of the possible gain captured", color=TEXT_MUTED, fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    material = next(iter(heldout["models"].values()))["material_cases"]
    titled(ax, f"(b) held-out {heldout['split']} ({material} material cases), played once")


def plot_benchmark(ax, row: dict) -> None:
    y = np.arange(len(FAMILIES))[::-1]
    ours = [float(row[f"{f}_met"]) for f in FAMILIES]
    v7 = [float(row[f"{f}_v7"]) for f in FAMILIES]
    ax.hlines(y, v7, ours, color=GRID, linewidth=1.4, zorder=1)
    ax.scatter(v7, y, s=46, color=NEUTRAL, edgecolors=SURFACE, linewidths=1.5, zorder=3, label="v7 (TD3)")
    ax.scatter(ours, y, s=46, color=ACCENT, edgecolors=SURFACE, linewidths=1.5, zorder=3, label="v18 (TQC)")
    for yy, a, b in zip(y, v7, ours, strict=True):
        ax.annotate(f"{b - a:+.3f}", (max(a, b), yy), xytext=(7, 0), textcoords="offset points", fontsize=7.5,
                    va="center", color=TEXT)
    ax.set_yticks(y, list(FAMILIES.values()), fontsize=8.5)
    ax.set_xlim(0.55, 1.08)
    ax.set_xlabel("mean intent met, LLM + RL on the dev instances", color=TEXT_MUTED, fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    titled(ax, f"(c) dev benchmark ({row['intents']} intents): {float(row['mean_met']):.3f} against "
               f"{float(row['v7_mean_met']):.3f}, {row['families_below_v7']} families below v7")


def plot_testbed(ax, score: dict) -> None:
    ax.axhspan(-0.05, 0.0, color=GRID, alpha=0.6, linewidth=0, label="−0.05 to 0: no measurable difference")
    ax.axhline(0, color=TEXT_MUTED, linewidth=0.8)
    for i, scenario in enumerate(SCENARIOS):
        verdict = score["verdict"][scenario]
        diffs = verdict["v18_minus_v7"]
        jitter = np.linspace(-0.12, 0.12, len(diffs)) if len(diffs) > 1 else [0.0]
        ax.scatter(i + np.asarray(jitter), diffs, s=46, color=ACCENT, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        if verdict["median"] is not None:
            ax.hlines(verdict["median"], i - 0.25, i + 0.25, color=TEXT, linewidth=LINE_WIDTH, zorder=4)
        ax.annotate(f"{len(diffs)} pairs, median {verdict['median']:+.3f}\n{verdict['reading']}",
                    (i, 0.06), ha="center", fontsize=7.5, color=TEXT)
    ax.scatter([], [], s=46, color=ACCENT, label="a pair that counts")
    ax.plot([], [], color=TEXT, linewidth=LINE_WIDTH, label="median: the registered reading")
    ax.set_xticks(range(len(SCENARIOS)), list(SCENARIOS.values()), fontsize=8.5)
    ax.set_xlim(-0.6, len(SCENARIOS) - 0.4)
    ax.set_ylim(-0.25, 0.12)
    ax.set_ylabel("v18 − v7, intent 1 met", color=TEXT_MUTED, fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    titled(ax, "(d) real testbed (OAI rfsim + FlexRIC), LLM + RL as served")


def plot(data: Path = DATA) -> Figure:
    with (data / "M16-validation.csv").open() as f:
        rows = [{**r, "seed": int(r["seed"]), "step": int(r["step"]), "t1b": float(r["t1b"]),
                 "kept": r["kept"] == "True"} for r in csv.DictReader(f)]
    with (data / "M09c-selection.csv").open() as f:
        benchmark = next(r for r in csv.DictReader(f) if r["study"] == "m16_tqc")
    fig = Figure(figsize=(13, 9), facecolor=SURFACE, layout="constrained")
    (a, b), (c, d) = fig.subplots(2, 2)
    plot_validation(a, rows)
    plot_heldout(b, json.loads((data / "M16-heldout.json").read_text()))
    plot_benchmark(c, benchmark)
    plot_testbed(d, json.loads((data / "M16-testbed.json").read_text()))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", action="store_true")
    if parser.parse_args().table:
        table()
        return
    IMG.mkdir(parents=True, exist_ok=True)
    plot().savefig(IMG / "M16-champion.png", dpi=150, facecolor=SURFACE)
    print(f"wrote {IMG / 'M16-champion.png'}")


if __name__ == "__main__":
    main()
