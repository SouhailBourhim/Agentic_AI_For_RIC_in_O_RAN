"""The figure of M18, the guards on wording they were not written from (run `eval.m18 --table` first).

  uv run python -m eval.plot_m18

Writes docs/learn/img/M18-guards.png from the committed summary only (docs/learn/data/M18-summary.csv). One row per
arm (a model, raw or with the guards, on one set), uncontested intents only, each intent counted by the majority of
its 5 replies:
- left, the share of intents whose reply was a silent wrong (a wrong objective handed to the verifier), with its
  Wilson 95 % interval;
- right, what the majority reply was: right, a question back (safe miss), no valid JSON, or a silent wrong.
The first group is Part A′'s registered reading (qwen3:8b on the whole fresh set); the other two pair OTel with
qwen3:8b on the same English intents (descriptive). Purple marks what the reading is about (silent wrongs), as in
M17's figure; raw replies are hollow markers, guarded ones filled; qwen3:8b is a circle, OTel a square.
"""

import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from eval.m17 import KINDS
from eval.m18 import DATA, MODEL, OTEL
from eval.plot_control import ACCENT, IMG, titled
from eval.plot_m17 import KIND_COLOURS, KIND_LABELS
from sim.plot import SURFACE, TEXT, TEXT_MUTED

SUMMARY = DATA / "M18-summary.csv"
OUT = IMG / "M18-guards.png"
MODELS = {MODEL: ("qwen3:8b", "o"), OTEL: ("OTel-LLM", "s")}
ARMS = {"raw": "raw", "guarded": "+ guards"}
XMAX = 45  # %, a display choice: every interval so far ends below 35 %
# (set as eval.m18 names it, the group's heading, the models drawn): the registered reading first.
GROUPS = (("m18/general", "M18 fresh set, all intents — A′, registered", (MODEL,)),
          ("m18/general, English", "M18 fresh set, English intents — telecom model, descriptive", (MODEL, OTEL)),
          ("m17/general, English", "M17 set, English intents — telecom model, descriptive", (MODEL, OTEL)))


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def arm_rows(summary: list[dict]) -> list[dict]:
    """One dict per arm drawn, in GROUPS order: its heading, label, model, arm and each kind's row of the summary.
    An arm whose rows are not in the summary (not run) is left out."""
    by_key = {(r["part"], r["group"]): r for r in summary}
    out = []
    for group, heading, models in GROUPS:
        for model in models:
            for arm in ARMS:
                kinds = {k: by_key.get((f"{group}, {model}", f"{arm}: {k}")) for k in KINDS}
                if all(kinds.values()):
                    out.append({"heading": heading, "label": f"{MODELS[model][0]} {ARMS[arm]}", "model": model,
                                "arm": arm, "kinds": kinds})
    return out


def positions(rows: list[dict]) -> list[float]:
    """y of each row, top to bottom, with a gap (for the heading) before each new group."""
    ys, y, last = [], 0.0, None
    for r in rows:
        if r["heading"] != last:
            y += 0.9 if last is not None else 0.0
            last = r["heading"]
        ys.append(y)
        y += 1.0
    return ys


def plot(summary: list[dict]) -> Figure:
    """The two panels side by side, sharing the arms' rows; the title carries A′'s registered reading."""
    rows = arm_rows(summary)
    ys = positions(rows)
    fig = Figure(figsize=(11, 1.6 + 0.36 * ys[-1]), facecolor=SURFACE, layout="constrained")
    share_ax, kind_ax = fig.subplots(1, 2, width_ratios=[1, 1.1], sharey=True)
    for y, r in zip(ys, rows):
        silent = r["kinds"]["silent_wrong"]
        v, lo, hi = (100 * float(silent[c]) for c in ("value", "low_95", "high_95"))
        share_ax.hlines(y, lo, hi, color=ACCENT, linewidth=1.6, alpha=0.55)
        share_ax.scatter([v], [y], s=46, marker=MODELS[r["model"]][1], zorder=3, linewidths=1.5, clip_on=False,
                         color=ACCENT if r["arm"] == "guarded" else SURFACE, edgecolors=ACCENT)
        share_ax.text(XMAX + 1, y, f"{silent['k']}/{silent['n']}", va="center", fontsize=7.5, color=TEXT_MUTED)
        left = 0
        for kind in reversed(KINDS):  # right first, the least safe last
            count = int(r["kinds"][kind]["k"])
            if count:
                kind_ax.barh(y, count, left=left, height=0.62, color=KIND_COLOURS[kind], edgecolor=SURFACE, linewidth=2)
                ink = SURFACE if kind in ("unparsable", "silent_wrong") else TEXT
                kind_ax.text(left + count / 2, y, str(count), ha="center", va="center", fontsize=7.5, color=ink)
            left += count
    headings = {r["heading"]: y for y, r in reversed(list(zip(ys, rows)))}  # each group's first row
    for heading, y in headings.items():
        share_ax.annotate(heading, xy=(0, y - 0.62), xycoords=("figure fraction", "data"), xytext=(8, 0),
                          textcoords="offset points", fontsize=8.5, color=TEXT, fontweight="bold", va="center",
                          annotation_clip=False)
    share_ax.set_yticks(ys, [r["label"] for r in rows], fontsize=8.5)
    share_ax.set_ylim(ys[-1] + 0.6, -1.0)
    share_ax.set_xlim(-1, XMAX + 5)
    share_ax.set_xticks(range(0, XMAX + 1, 10))
    titled(share_ax, "Silent wrongs, with Wilson 95 %")
    share_ax.set_xlabel("uncontested intents, %", color=TEXT_MUTED, fontsize=8.5)
    titled(kind_ax, "What the majority of 5 replies was")
    kind_ax.set_xlabel("uncontested intents", color=TEXT_MUTED, fontsize=8.5)
    handles = [Line2D([], [], marker="s", ls="none", ms=9, mfc=KIND_COLOURS[k], mec=KIND_COLOURS[k],
                      label=KIND_LABELS[k]) for k in reversed(KINDS)
               if any(int(r["kinds"][k]["k"]) for r in rows)]  # only the kinds that occur
    handles += [Line2D([], [], marker="o", ls="none", ms=7, mfc=SURFACE, mec=ACCENT, mew=1.5, label="raw reply"),
                Line2D([], [], marker="o", ls="none", ms=7, mfc=ACCENT, mec=ACCENT, mew=1.5, label="with the guards")]
    handles += [Line2D([], [], marker=marker, ls="none", ms=7, mfc=SURFACE, mec=TEXT_MUTED, mew=1.5, label=name)
                for name, marker in MODELS.values()]  # the marker's shape names the model
    fig.legend(handles=handles, loc="outside lower center", ncols=7, frameon=False, fontsize=8.5, labelcolor=TEXT)
    [reading] = [r for r in summary if r["part"] == "A′ (registered)"]
    fig.suptitle(f"M18: the guards on wording they were not written from — A′ {reading['reading'] or 'not read'} "
                 f"(silent wrongs {reading['k']} raw, {reading['value']} guarded, of {reading['n']})",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    return fig


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    plot(read(SUMMARY)).savefig(OUT, dpi=150)
    print(OUT)


if __name__ == "__main__":
    main()
