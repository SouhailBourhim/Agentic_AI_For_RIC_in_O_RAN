"""The figures of M17, new operator wording (run `eval.m17 --table` first).

  uv run python -m eval.plot_m17

Writes, from the committed tables only (docs/learn/data/M17-{summary,items,runs}.csv):
- docs/learn/img/M17-parse.png: left, the blind set's parse accuracy (majority of 5 repeats) with its Wilson 95 %
  interval, for the whole set and per writer, language and style, over a band showing M08b's held-out interval
  (the reference of the pre-registered reading); right, per writer, how each intent's majority reply went: right,
  a question back (safe miss), no valid JSON, or a wrong objective handed to the verifier (silent wrong).
- docs/learn/img/M17-loop.png: per instance, paraphrase minus template intent met (mean over its intents), sorted,
  with the paired mean and its cluster-bootstrap 95 % interval.
Grey is everything; purple marks what the reading is about (the whole set, silent wrongs, the paired mean).
"""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from eval.m17 import ITEMS_CSV, KINDS, RUNS_CSV, SUMMARY_CSV
from eval.plot_control import ACCENT, IMG, NEUTRAL, titled
from sim.plot import SURFACE, TEXT, TEXT_MUTED

KIND_LABELS = {"correct": "right", "safe_miss": "question back", "unparsable": "no valid JSON",
               "silent_wrong": "wrong objective (silent)"}
KIND_COLOURS = {"correct": "#cfcec8", "safe_miss": "#8f8e89", "unparsable": "#3d3c39", "silent_wrong": ACCENT}


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_parse(summary: list[dict], items: list[dict]) -> Figure:
    fig = Figure(figsize=(11, 4.2), facecolor=SURFACE, layout="constrained")
    acc_ax, kind_ax = fig.subplots(1, 2, width_ratios=[1.15, 1])
    rows = [r for r in summary if r["part"] == "parse" and r["group"] != "M08b held-out (reference)"]
    [ref] = [r for r in summary if r["group"] == "M08b held-out (reference)"]
    acc_ax.axvspan(100 * float(ref["low_95"]), 100 * float(ref["high_95"]), color=NEUTRAL, alpha=0.12, linewidth=0)
    acc_ax.text(100 * float(ref["low_95"]) + 0.5, len(rows) - 0.45, "M08b held-out\n(19/20, 95 %)", fontsize=7.5,
                color=TEXT_MUTED, va="bottom")
    for y, r in enumerate(rows):
        v, lo, hi = (100 * float(r[c]) for c in ("value", "low_95", "high_95"))
        colour = ACCENT if r["group"] == "all" else NEUTRAL
        acc_ax.hlines(y, lo, hi, color=colour, linewidth=1.6)
        acc_ax.scatter([v], [y], s=48, color=colour, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        acc_ax.text(101, y, f"{r['k']}/{r['n']}", va="center", fontsize=7.5, color=TEXT_MUTED)
    labels = [r["group"].replace("=", ": ") + (f" — {r['reading']}" if r["reading"] else "") for r in rows]
    acc_ax.set_yticks(range(len(rows)), labels, fontsize=8)
    acc_ax.set_ylim(-0.6, len(rows) + 0.4)
    acc_ax.invert_yaxis()
    acc_ax.set_xlim(0, 108)
    titled(acc_ax, "Parse step on the blind set: intents right (Wilson 95 %)")
    acc_ax.set_xlabel("intents right, %", color=TEXT_MUTED, fontsize=8.5)

    writers = ["all"] + sorted({i["writer"] for i in items})
    for y, writer in enumerate(writers):
        mine = [i for i in items if writer == "all" or i["writer"] == writer]
        left = 0
        for kind in reversed(KINDS):  # right first, the least safe last
            count = sum(i["kind"] == kind for i in mine)
            if count:
                kind_ax.barh(y, count, left=left, height=0.6, color=KIND_COLOURS[kind], edgecolor=SURFACE, linewidth=2,
                             label=KIND_LABELS[kind] if y == 0 else None)
                ink = SURFACE if kind in ("unparsable", "silent_wrong") else TEXT
                kind_ax.text(left + count / 2, y, str(count), ha="center", va="center", fontsize=7.5, color=ink)
            left += count
    kind_ax.set_yticks(range(len(writers)), writers, fontsize=8.5)
    kind_ax.invert_yaxis()
    titled(kind_ax, "What the majority reply was, per writer")
    kind_ax.set_xlabel("intents", color=TEXT_MUTED, fontsize=8.5)
    fig.legend(loc="outside lower center", ncols=4, frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.suptitle("M17: the parse step on operator wording it was never tuned on", color=TEXT, fontsize=11,
                 x=0.01, ha="left")
    return fig


def plot_loop(summary: list[dict], runs: list[dict]) -> Figure:
    fig = Figure(figsize=(8, 3.6), facecolor=SURFACE, layout="constrained")
    ax = fig.subplots()
    per: dict[str, dict[str, list[float]]] = {}
    for r in runs:
        per.setdefault(r["instance"], {}).setdefault(r["wording"], []).append(float(r["intent_met"]))
    diffs = sorted((float(np.mean(w["paraphrase"]) - np.mean(w["template"])), name)
                   for name, w in per.items() if "paraphrase" in w and "template" in w)
    xs = range(len(diffs))
    ax.scatter(xs, [100 * d for d, _ in diffs], s=30, color=NEUTRAL, edgecolors=SURFACE, linewidths=1.2, zorder=3)
    ax.set_xticks(xs, [n for _, n in diffs], rotation=90, fontsize=7)
    ax.axhline(0, color=TEXT_MUTED, linewidth=1, linestyle=":")
    paired = [r for r in summary if r["part"] == "loop, paraphrase minus template"]
    if paired:
        [p] = paired
        v, lo, hi = (100 * float(p[c]) for c in ("value", "low_95", "high_95"))
        ax.axhspan(lo, hi, color=ACCENT, alpha=0.12, linewidth=0)
        ax.axhline(v, color=ACCENT, linewidth=1.6)
        ax.text(0, hi + 1, f"mean {v:+.1f} points [{lo:+.1f}, {hi:+.1f}] — {p['reading']}", fontsize=8, color=TEXT)
    titled(ax, "LLM + RL: paraphrase minus template intent met, per instance")
    ax.set_ylabel("intent met, points of %", color=TEXT_MUTED, fontsize=8.5)
    return fig


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    summary = read(SUMMARY_CSV)
    figures = []
    if ITEMS_CSV.exists():
        figures.append(("M17-parse.png", plot_parse(summary, read(ITEMS_CSV))))
    if RUNS_CSV.exists():
        figures.append(("M17-loop.png", plot_loop(summary, read(RUNS_CSV))))
    for name, fig in figures:
        fig.savefig(IMG / name, dpi=150)
        print(IMG / name)


if __name__ == "__main__":
    main()
