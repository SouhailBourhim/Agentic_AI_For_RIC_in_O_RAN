"""The figures of M14 (run `eval.m14 --choose` and `--dev` first).

  uv run python -m eval.plot_m14

Writes into docs/learn/img/:
- M14-dev.png: (a) R1, each learner minus TD3 on the 160 dev instances, pooled and per family, with 95 % intervals
  and the equivalence band of +-0.05; (b) mean intent met per executor, pooled (filled) and on F3 alone (hollow), the
  family where M10c' lost most. TD3 in dark ink, the other learners in the accent colour, the baselines grey.
- M14-training.png: the confirm round's validation checkpoints (reward on m10c_validation) against training steps,
  one panel per learner, the served seed in the accent colour, black dots where a check met the rule that lets a
  checkpoint be kept (T2 and T1a); read from models/m14/confirm/*_validation.json
  (local, git-ignored).
Reads docs/learn/data/M14-dev.json and M14-policies.json (committed).
"""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from eval.generator import M10C_FAMILIES
from eval.m10c import EQUIVALENCE
from eval.m14 import ARMS, CONFIRM_DIR
from eval.plot_control import ACCENT, IMG, NEUTRAL, titled
from sim.plot import GRID, LINE_WIDTH, SURFACE, TEXT, TEXT_MUTED

DATA = Path("docs/learn/data")
LABELS = {"all": "F1, F2, F3, F5", "f1": "F1 load surge", "f2": "F2 new goal", "f3": "F3 fast dynamics", "f5": "F5 easy"}
NAMES = {"td3": "TD3", "sac": "SAC", "tqc": "TQC", "crossq": "CrossQ", "ppo": "PPO", "static": "static",
         "formula_est": "formula_est"}
LEARNERS = ARMS[1:]  # the four learners compared with TD3


def colour(executor: str) -> str:
    return TEXT if executor == "td3" else ACCENT if executor in LEARNERS else NEUTRAL


def plot_dev() -> Figure:
    dev = json.loads((DATA / "M14-dev.json").read_text())
    fig = Figure(figsize=(13, 4.6), facecolor=SURFACE, layout="constrained")
    diff_ax, means_ax = fig.subplots(1, 2, width_ratios=[1.25, 1])

    groups = ["all", *M10C_FAMILIES]
    y = np.arange(len(groups))[::-1] * (len(LEARNERS) + 1.5)
    diff_ax.axvspan(-EQUIVALENCE, EQUIVALENCE, color=GRID, alpha=0.6, linewidth=0, label="equivalence: ±0.05")
    diff_ax.axvline(0, color=TEXT_MUTED, linewidth=0.8)
    for j, learner in enumerate(LEARNERS):
        r1 = dev["r1_vs_td3"][learner]
        rows = [(r1["mean"], *r1["ci95"])] + [(r1["by_family"][f]["mean"], *r1["by_family"][f]["ci95"])
                                              for f in M10C_FAMILIES]
        for k, (mean, low, high) in enumerate(rows):
            yy = y[k] + (len(LEARNERS) - 1) / 2 - j
            diff_ax.hlines(yy, low, high, color=ACCENT, linewidth=1.6, alpha=0.85)
            diff_ax.scatter([mean], [yy], s=22, color=ACCENT, zorder=3)
            if k == 0:
                diff_ax.annotate(f"{NAMES[learner]}: {r1['reading']}", (high, yy), xytext=(5, 0),
                                 textcoords="offset points", fontsize=7, va="center", color=TEXT)
            else:
                diff_ax.annotate(NAMES[learner], (high, yy), xytext=(4, 0), textcoords="offset points", fontsize=6.5,
                                 va="center", color=TEXT_MUTED)
    diff_ax.set_yticks(y, [LABELS[g] for g in groups], fontsize=8.5)
    diff_ax.set_xlabel("learner minus TD3, mean intent met (95 % interval, bootstrap by instance)", color=TEXT_MUTED,
                       fontsize=8.5)
    diff_ax.legend(frameon=False, fontsize=8, loc="lower left")
    titled(diff_ax, f"(a) R1: each learner against TD3 ({dev['intents']} dev intents)")

    executors = [*ARMS, "formula_est", "static"]
    x = np.arange(len(executors))
    pooled = [dev["means"][e]["all"] for e in executors]
    f3 = [dev["means"][e]["f3"] for e in executors]
    means_ax.vlines(x, f3, pooled, color=GRID, linewidth=1.2, zorder=1)
    means_ax.scatter(x, pooled, s=46, color=[colour(e) for e in executors], zorder=3, label="F1, F2, F3, F5 pooled")
    means_ax.scatter(x, f3, s=46, facecolors=SURFACE, edgecolors=[colour(e) for e in executors], linewidths=1.5,
                     zorder=3, label="F3 fast dynamics")
    for k, (p, q) in enumerate(zip(pooled, f3, strict=True)):
        above, below = (7, -13) if p >= q else (-13, 7)  # the higher point's label above it, the lower one's below
        means_ax.annotate(f"{p:.2f}", (k, p), xytext=(0, above), textcoords="offset points", ha="center",
                          fontsize=7.5, color=TEXT)
        means_ax.annotate(f"{q:.2f}", (k, q), xytext=(0, below), textcoords="offset points", ha="center",
                          fontsize=7.5, color=TEXT_MUTED)
    means_ax.set_xticks(x, [NAMES[e] for e in executors], fontsize=8)
    means_ax.set_ylim(0, 1.05)
    means_ax.set_ylabel("mean intent met", color=TEXT_MUTED, fontsize=8.5)
    means_ax.legend(frameon=False, fontsize=8, loc="lower right")
    r2 = dev["r2_best_vs_formula_est"]
    titled(means_ax, f"(b) every executor on dev; R2 ({NAMES[r2['arm']]} vs formula_est): {r2['reading']}")
    return fig


def plot_training(folder: Path = CONFIRM_DIR) -> Figure:
    policies = json.loads((DATA / "M14-policies.json").read_text())
    fig = Figure(figsize=(14, 3.4), facecolor=SURFACE, layout="constrained")
    axes = fig.subplots(1, len(ARMS), sharey=True)
    for ax, arm in zip(axes, ARMS, strict=True):
        served = policies[arm]["median_seed"]
        for path in sorted(folder.glob(f"{served.split('_seed')[0]}_seed*_validation.json")):
            name = path.name.removesuffix("_validation.json")
            history = json.loads(path.read_text())
            steps = [m["step"] / 1000 for m in history]
            mine = name == served
            ax.plot(steps, [m["reward"] for m in history], color=ACCENT if mine else NEUTRAL,
                    linewidth=LINE_WIDTH if mine else 1.0, alpha=1.0 if mine else 0.6, zorder=3 if mine else 2)
            kept = [m for m in history if m["t2_pass"] and m["t1a_pass"]]  # may be kept (rl.sweep.checkpoint_reward)
            ax.scatter([m["step"] / 1000 for m in kept], [m["reward"] for m in kept], s=18, color=TEXT, zorder=4)
            equal = history[-1]["equal_split_reward"]
        ax.axhline(equal, color=TEXT_MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_xlabel("training steps (thousands)", color=TEXT_MUTED, fontsize=8)
        how = "best checkpoint" if not policies[arm]["fallback_to_final_model"] else "final model"
        titled(ax, f"{NAMES[arm]} ({policies[arm]['config']})\nserved {served.split('_')[-1]}, {how}")
    axes[0].text(0.02, 0.02, "dashed: equal split\nblack dots: checks with T2 and T1a >= 0.90 (may be kept)", fontsize=7,
                 color=TEXT_MUTED, transform=axes[0].transAxes)
    axes[0].set_ylabel("validation reward", color=TEXT_MUTED, fontsize=8.5)
    return fig


def main(out_dir: Path = IMG) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, fig in (("M14-dev.png", plot_dev()), ("M14-training.png", plot_training())):
        fig.savefig(out_dir / name, dpi=150, facecolor=SURFACE)
        print(f"wrote {out_dir / name}")


if __name__ == "__main__":
    main()
