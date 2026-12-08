"""Every registered comparison of the project in one figure (M15).

One row per comparison whose rule was written before its runs. Each row shows:
- the paired difference, the first arm minus the second, as a share of the window met or of the request
  delivered;
- its 95 % interval, where the registered scorer wrote one;
- the rule's threshold, as a tick;
- what was concluded, in the scorer's words.
Rows are grouped by the question they answer in CLAIMS.md, and each one starts with its claim number.

Everything is read from the committed outputs of the eval scripts (docs/learn/data/), and the thresholds are
imported from those scripts. Nothing is rescored: an interval appears only where the scorer computed one.
Four rows take the difference of two means the scorer wrote, because their rules are stated on that
difference: M11b′'s rules A and B per family, and M11d's D pooled per cell.

  uv run python -m eval.plot_final        writes docs/learn/img/M15-evidence.png
"""

import csv
import json
import textwrap
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from eval import m09d, m10c, m10d, m11b, m11b_testbed, m11d, m13, m13_testbed, m13b, m16_testbed, m18

DATA = Path("docs/learn/data")
OUT = Path("docs/learn/img/M15-evidence.png")
SOURCES = ("M09d-hypotheses.csv", "M10c-result.json", "M14-dev.json", "M11b-test.json", "M11b-testbed.json",
           "M11d-dev.json", "M13-test.json", "M13-testbed.json", "M13b-dev.json", "M10d-s1.json",
           "M09c-selection.csv", "M16-testbed.json", "M17-summary.csv", "M18-benchmark.csv")

# The kinds of evidence in CLAIMS.md. Each kind gets one of the first three categorical slots of the dataviz
# reference palette (they pass the colour-vision checks for every pair) and its own marker, so a kind is
# never told by colour alone.
KINDS = {
    "test": ("held-out test, scored once", "#257de0", "o"),
    "dev": ("dev only, rule written first", "#f47230", "s"),
    "testbed": ("testbed check, rule written first", "#00b894", "D"),
}
INK, INK_2, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LEARNERS = {"sac": "SAC", "tqc": "TQC", "crossq": "CrossQ", "ppo": "PPO"}


@dataclass(frozen=True)
class Row:
    claim: str  # CLAIMS.md number
    study: str  # the checkpoint and the rule, e.g. "M09d P1"
    label: str  # what is compared: first arm − second arm
    kind: str  # a key of KINDS
    value: float
    interval: tuple[float, float] | None  # 95 %, only where the scorer wrote one
    thresholds: tuple[float, ...]  # the registered threshold, or the two ends of an equivalence band
    reading: str  # "holds" / "fails", or the scorer's own words


def load(name: str) -> dict | list[dict]:
    path = DATA / name
    return json.loads(path.read_text()) if path.suffix == ".json" else list(csv.DictReader(path.open()))


def holds(ok: bool) -> str:
    return "holds" if ok else "fails"


def m09d_row(claim: str, name: str, label: str, threshold: float) -> Row:
    """One M09d hypothesis on the held-out test seeds: superiority (threshold 0) or non-inferiority."""
    row = {r["hypothesis"]: r for r in load("M09d-hypotheses.csv")}[name]
    return Row(claim, f"M09d {name}", label, "test", float(row["mean_diff"]),
               (float(row["low_95"]), float(row["high_95"])), (threshold,), holds(row["pass_95"] == "True"))


def chain_rows() -> list[Row]:
    """Is the chain worth it: LLM + RL against static, RL only and the LLM alone (M09d)."""
    return [m09d_row("C11", "P1", "F1: LLM + RL − static", 0.0),
            m09d_row("C12", "P2", "F2: LLM + RL − RL only", 0.0),
            m09d_row("C13", "P3a", "F3: LLM + RL − LLM only", 0.0),
            m09d_row("C15", "P5", "F5: LLM + RL − static", -m09d.MARGIN)]


def executor_rows() -> list[Row]:
    """Is RL the right executor: RL against the formula (M09d P4, M10c′ H1, M14 R2), other learners against
    TD3 (M14 R1), and the champion M16 promoted against the one it replaced. M10c′ and M14 read an interval
    against a ±0.05 equivalence band."""
    band = (-m10c.EQUIVALENCE, m10c.EQUIVALENCE)
    h1 = load("M10c-result.json")["h1"]
    m14 = load("M14-dev.json")
    r2 = m14["r2_best_vs_formula_est"]
    rows = [m09d_row("C14", "P4", "F3: LLM + RL − LLM + formula (M09d)", -m09d.MARGIN),
            Row("C19", "M10c′ H1", "m10: RL − formula_est (M10c′)", "test", h1["mean"], tuple(h1["ci95"]), band,
                h1["reading"]),
            Row("C29", "M14 R2", f"m10: {LEARNERS[r2['arm']]} − formula_est (M14)", "dev", r2["mean"],
                tuple(r2["ci95"]), band, r2["reading"])]
    for arm, r1 in m14["r1_vs_td3"].items():
        rows.append(Row("C29", "M14 R1", f"m10: {LEARNERS[arm]} − TD3 (M14)", "dev", r1["mean"], tuple(r1["ci95"]),
                        band, r1["reading"]))
    return rows + champion_rows()


def champion_rows() -> list[Row]:
    """M16: the dev benchmark that let v18 (TQC) through the gate (higher mean than v7, and no family more than
    0.02 below it: eval.benchmark's rule, recorded as beats_champion), then the paired testbed check, one row per
    scenario (median of v18 − v7 over the pairs that count, read against m16_testbed's two thresholds)."""
    bench = {r["study"]: r for r in load("M09c-selection.csv")}["m16_tqc"]
    rows = [Row("C30", "M16 bench", "m09 dev, LLM + RL: v18 (TQC) − v7 (TD3) (M16)", "dev",
                float(bench["mean_met"]) - float(bench["v7_mean_met"]), None, (0.0,),
                holds(bench["beats_champion"] == "True"))]
    verdict = load("M16-testbed.json")["verdict"]
    for scenario, v in verdict.items():
        rows.append(Row("C31", "M16 testbed", f"testbed {scenario.upper()}: v18 − v7 (median of {len(v['v18_minus_v7'])})",
                        "testbed", v["median"], None, (m16_testbed.WORSE, m16_testbed.BETTER), v["reading"]))
    return rows


def monitor_rows() -> list[Row]:
    """M11b′ on the m11b_test split: rule A (RL + monitor within 0.05 of the formula in every family) and rule B
    (within 0.02 of RL alone where RL alone was better), each at its worst family; then the testbed check."""
    test = load("M11b-test.json")
    rows = []
    for cell in ("m10", "m09"):
        means = {f: m for f, m in test[cell]["means"].items() if f != "all"}
        worst = min(means, key=lambda f: means[f]["rl_mon"] - means[f]["formula_est"])
        rows.append(Row("C25", "M11b′ A", f"{cell}, worst family {worst.upper()}: RL + monitor − formula_est", "test",
                        means[worst]["rl_mon"] - means[worst]["formula_est"], None, (-m11b.PROMISE_MARGIN,),
                        holds(all(v["A"] for v in test[cell]["verdicts"].values()))))
    verdicts, means = test["m10"]["verdicts"], test["m10"]["means"]
    judged = [f for f, v in verdicts.items() if v["B"] is not None]  # only where RL alone beat the formula
    worst = min(judged, key=lambda f: means[f]["rl_mon"] - means[f]["rl"])
    rows.append(Row("C25", "M11b′ B", f"m10, worst family {worst.upper()}: RL + monitor − RL alone", "test",
                    means[worst]["rl_mon"] - means[worst]["rl"], None, (-m11b.NO_HARM_MARGIN,),
                    holds(all(verdicts[f]["B"] for f in judged))))
    bed = load("M11b-testbed.json")["verdict"]
    rows.append(Row("C25", "M11b testbed", "testbed S3: with − without monitor (median of 3)", "testbed",
                    bed["median"], None, (m11b_testbed.HELPS,), bed["reading"]))
    return rows


def around_rows() -> list[Row]:
    """Around the executor: the runtime monitor (M11b′), the shield (M11d), the verifier's offer (M13, M13b)
    and the demand the gNB measures (M10d)."""
    rows = monitor_rows()
    shield = load("M11d-dev.json")
    for cell in ("m10", "m09"):
        pooled = shield[cell]["means"]["all"]
        rows.append(Row("C26", "M11d D", f"{cell}: shield + monitor − monitor (M11d)", "dev",
                        pooled["shield_mon"] - pooled["rl_mon"], None, (m11d.SOME_GAIN,),
                        holds(shield["rules"]["D_gain"][cell])))
    offer = load("M13-test.json")["verdict"]
    rows += [Row("C27", "M13 G", "delivered: offer − reject (M13)", "test", offer["G_gain"], None, (m13.GAIN,),
                 holds(offer["G"])),
             Row("C27", "M13 H", "guarantee in force: offer − reject (M13)", "test", offer["H_in_force_change"],
                 None, (-m13.NO_HARM,), holds(offer["H"]))]
    bed = load("M13-testbed.json")["verdict"]  # the scorer's no-harm rule, eval/m13_testbed.py
    rows.append(Row("C27", "M13 testbed", "testbed S3, guarantee: offer − reject (median of 3)", "testbed",
                    bed["median_harm"], None, (m13_testbed.NO_HARM,), holds(bed["median_harm"] >= m13_testbed.NO_HARM)))
    aware = load("M13b-dev.json")["verdict"]
    rows += [Row("C28", "M13b G", "delivered: load-aware offer − reject (M13b)", "dev", aware["G_gain_where_offered"],
                 None, (m13b.GAIN,), holds(aware["G"])),
             Row("C28", "M13b H", "guarantee in force: load-aware offer − reject (M13b)", "dev",
                 aware["H_in_force_change"], None, (-m13b.NO_HARM,), holds(aware["H"]))]
    demand = load("M10d-s1.json")["h_d"]
    rows.append(Row("C24", "M10d H-d", "testbed S1, LLM + RL: measured − iperf3 demand (M10d)", "testbed",
                    demand["rl_measured_minus_offered"], None, (-m10d.H_D_MARGIN,), holds(demand["holds"])))
    return rows


def wording_rows() -> list[Row]:
    """M17 Part B: the same dev instances played with the template wording and with paraphrases written on outside
    sentences, LLM + RL with v18; the paired difference and the interval eval.m17 wrote, read against 0. Then M18's
    dev benchmark: LLM + RL with the guards and reflect by rule minus M16's runs of the same policy, paired by
    intent, read against eval.m18's non-inferiority margin. M17 Part A (C32) and M18 Part A′ (C34) are not drawn:
    their readings are counts of silent wrongs, not paired differences."""
    row = {r["part"]: r for r in load("M17-summary.csv")}["loop, paraphrase minus template"]
    [bench] = [r for r in load("M18-benchmark.csv") if r["group"] == "all families"]
    return [Row("C33", "M17 B", "m09 dev, LLM + RL: paraphrase − template (M17)", "dev", float(row["value"]),
                (float(row["low_95"]), float(row["high_95"])), (0.0,), row["reading"]),
            Row("C36", "M18 bench", "m09 dev, LLM + RL: guards, rule reflect − M16 (M18)", "dev",
                float(bench["mean_diff"]), (float(bench["low_95"]), float(bench["high_95"])), (-m18.MARGIN,),
                bench["reading"])]


# (title, rows, x range). The ranges are display choices: a value outside its panel's range is drawn at the
# edge, marked "off scale", and its number stays in the text column.
PANELS = (("Is the chain worth it? LLM + RL against simpler controllers (M09d)", chain_rows, (-0.2, 0.62)),
          ("Is RL the right executor? RL against a formula, and other learners", executor_rows, (-0.36, 0.12)),
          ("Around the executor: monitor, shield, offers, measured demand", around_rows, (-0.1, 0.2)),
          ("Does it hold on new wording, and what does the fix cost? (M17, M18)", wording_rows, (-0.1, 0.2)))


def signed(x: float) -> str:
    """Three decimals, rounded half away from zero as the notes do (M09d's CSV keeps four: −0.0135 is −0.014)."""
    rounded = Decimal(repr(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return "0.000" if rounded == 0 else f"{rounded:+}".replace("-", "−")


def number(row: Row) -> str:
    """The value as the text column prints it, with the interval when there is one."""
    if row.interval is None:
        return signed(row.value)
    return f"{signed(row.value)}  [{signed(row.interval[0])}, {signed(row.interval[1])}]"


def draw_panel(fig: Figure, ax, title: str, rows: list[Row], xlim: tuple[float, float]) -> None:
    text = blended_transform_factory(fig.transFigure, ax.transData)  # x on the figure, y on the rows
    ys = range(len(rows), 0, -1)  # first row at the top
    ax.axvline(0.0, color=BASELINE, lw=1.0, zorder=1)
    for y, row in zip(ys, rows):
        name, colour, marker = KINDS[row.kind]
        for threshold in row.thresholds:
            ax.plot([threshold, threshold], [y - 0.3, y + 0.3], color=INK_2, lw=1.4, zorder=2)
        if row.interval is not None:
            ax.plot(row.interval, [y, y], color=colour, lw=2.0, solid_capstyle="round", zorder=3)
        inside = min(max(row.value, xlim[0]), xlim[1])
        x = inside if inside == row.value else inside + 0.015 * (xlim[1] - xlim[0]) * (1 if inside == xlim[0] else -1)
        ax.plot(x, y, marker=marker, ms=7, mfc=colour, mec="white", mew=1.5, zorder=4, clip_on=False)
        if inside != row.value:
            ax.text(x, y + 0.3, "off scale", fontsize=6.5, color=INK_2, va="bottom", ha="left")
        ax.text(0.665, y, number(row), transform=text, fontsize=8, color=INK, va="center")
        ax.text(0.885, y, textwrap.fill(row.reading, 16), transform=text, fontsize=8, color=INK, va="center",
                linespacing=1.1)
    ax.set_yticks(list(ys), [f"{row.claim}   {row.label}" for row in rows], fontsize=8, color=INK)
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.set_xlim(*xlim)
    ax.tick_params(axis="x", labelsize=7.5, colors=INK_2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.annotate(title, xy=(0.012, 1.0), xycoords=("figure fraction", "axes fraction"), xytext=(0, 9),
                textcoords="offset points", fontsize=9, color=INK, fontweight="bold", va="bottom")


def plot(out: Path = OUT) -> Path:
    panels = [(title, rows(), xlim) for title, rows, xlim in PANELS]
    sizes = [len(rows) for _, rows, _ in panels]
    fig = Figure(figsize=(10.0, 1.9 + 0.3 * sum(sizes) + 0.5 * len(panels)), facecolor="white")
    grid = fig.add_gridspec(len(panels), 1, height_ratios=sizes, hspace=0.32,
                            left=0.375, right=0.64, top=1 - 1.3 / fig.get_figheight(), bottom=0.06)
    axes = [fig.add_subplot(grid[i]) for i in range(len(panels))]
    for ax, (title, rows, xlim) in zip(axes, panels):
        draw_panel(fig, ax, title, rows, xlim)
    axes[-1].set_xlabel("paired difference (share)", fontsize=7.5, color=INK_2)
    fig.text(0.012, 1 - 0.18 / fig.get_figheight(), "Every registered comparison, at v1.1", fontsize=12,
             fontweight="bold", color=INK, va="top")
    fig.text(0.012, 1 - 0.47 / fig.get_figheight(),
             "Paired difference, first arm − second, as a share of the window met (of the request delivered for "
             "M13/M13b's 'delivered'). Line: 95 % interval, where the scorer computed one.\nTick: the threshold "
             "registered before the runs (two ticks: an equivalence band). Right: the value and what was "
             "concluded, in the scorer's words.", fontsize=7.5, color=INK_2, va="top", linespacing=1.4)
    handles = [Line2D([], [], marker=marker, ms=7, mfc=colour, mec="white", mew=1.5, ls="none", label=name)
               for name, colour, marker in KINDS.values()]
    handles.append(Line2D([], [], color=INK_2, marker="|", ms=9, mew=1.4, ls="none", label="registered threshold"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 1 - 0.12 / fig.get_figheight()),
               ncol=2, fontsize=7.5, frameon=False, labelcolor=INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    return out


def table() -> str:
    """The figure as text, one line per row: the table view that carries every value without the plot."""
    lines = [f"{'claim':5} {'study':13} {'kind':8} {'value [95 % interval]':32} {'threshold':16} reading"]
    for title, rows, _ in PANELS:
        lines.append(f"-- {title}")
        for row in rows():
            thresholds = " / ".join(signed(t) for t in row.thresholds)
            lines.append(f"{row.claim:5} {row.study:13} {row.kind:8} {number(row):32} {thresholds:16} {row.reading}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
    print(f"written {plot()}")
