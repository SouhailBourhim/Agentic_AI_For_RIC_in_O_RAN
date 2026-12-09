"""The explanatory plots of the final report, computed by the code the system runs, not read from any run.

  uv run python -m eval.plot_report      writes docs/report/figures/plot-*.pdf (for the report) and .png

Five plots, each showing how one piece behaves, with the function that piece uses, so a plot cannot drift from
the code:
- plot-recompense: the reward of one step (sim.reward.compute_reward_batch), a target and a latency bound;
- plot-lissage: the split filter (sim.cell.smooth_split) at the served alpha and the training one;
- plot-scenarios: the three testbed scenarios S1-S3 (eval.testbed_scenarios), traffic and intents;
- plot-familles: one dev instance of each benchmark family (eval.generator.generate, split "dev");
- plot-canal: the M10 cell's channel factor at the current cell revision (eval.sim_profiles.channel_of). The M10a
  note's own figure was drawn at revision 1 and stays as it was.
No run result is plotted (the F6/F7 instances read the M09a calibration, an input of the generator). Labels
are in French, like the report. The figures are 16 cm wide, the report's text width,
so they are included at scale 1.
"""

import math
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from eval.generator import C as BENCH_CAPACITY_MBPS
from eval.generator import SECONDS, generate
from eval.scenarios import ScenarioIntent
from eval.sim_profiles import channel_of
from eval.testbed_scenarios import SCENARIOS, SEGMENTS, TESTBED_CAPACITY_MBPS
from rl.policy import SMOOTHING_ALPHA
from rl.runner import SERVED_SMOOTHING_ALPHA
from sim.cell import CellConfig, smooth_split
from sim.plot import GRID, LINE_WIDTH, SLICE_COLOURS, SLICE_LABELS, SURFACE, TEXT, TEXT_MUTED, _style
from sim.reward import LATENCY_PENALTY, SHORTFALL_PENALTY, compute_reward_batch
from verifier.objective import DEFAULT_OBJECTIVE, SLICES

OUT_DIR = Path("docs/report/figures")
WIDTH_IN = 16 / 2.54  # the report's text width
RC = {"pdf.fonttype": 42, "font.size": 8}  # TrueType in the PDF, so the text stays text

# One dev instance per family; the index picks the variant (f1: a below 20, b from 20; f4: a below 30, b from 30).
FAMILY_PANELS = [("f1", 0, "F1a : pointe URLLC, borne"), ("f1", 20, "F1b : cible relevée en deux temps"),
                 ("f2", 0, "F2 : but nouveau, cellule pleine"), ("f3", 0, "F3 : URLLC alterne vite"),
                 ("f4", 1, "F4a : intentions empilées"), ("f4", 30, "F4b : cible hors du domaine"),
                 ("f5", 0, "F5 : cellule moins chargée"), ("f6", 0, "F6 : demandes en conflit"),
                 ("f7", 0, "F7 : la forme de S3")]
CHANNEL_SEEDS = range(2000)  # as the M10a note's figure: enough for smooth histograms, about a second to draw
SCENARIO_TITLES = {"s1": "S1 : pointe URLLC", "s2": "S2 : intention à mi-parcours", "s3": "S3 : intentions en conflit"}


# ---------------------------------------------------------------- the numbers


def segments_to_steps(segments: list[tuple[float, dict[str, float]]]) -> dict[str, tuple]:
    """The testbed's (seconds, Mb/s per slice) segments as the generator's steps: slice -> ((start_s, Mb/s), ...)."""
    steps: dict[str, list] = {s: [] for s in SLICES}
    start = 0.0
    for duration, loads in segments:
        for s in SLICES:
            steps[s].append((start, loads[s]))
        start += duration
    return {s: tuple(v) for s, v in steps.items()}


def traffic(steps: dict[str, tuple], seconds: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Piecewise-constant traffic per slice, one value per second from 0 to `seconds`."""
    t = np.arange(seconds + 1, dtype=float)
    out = {}
    for s in SLICES:
        starts = np.array([start for start, _ in steps[s]])
        values = np.array([mbps for _, mbps in steps[s]])
        out[s] = values[np.searchsorted(starts, t, side="right") - 1]
    return t, out


def filter_response(alpha: float, seconds: int, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The applied split, tick by tick: row 0 is `before`, row k the split after k ticks of the actor outputting
    `after`. The plot draws row k at second k, so the jump is seen at t = 1 s."""
    applied = [np.asarray(before, dtype=float)]
    for _ in range(seconds):
        applied.append(smooth_split(applied[-1], after, alpha))
    return np.array(applied)


def seconds_to_90(alpha: float) -> int:
    """Seconds until the filter has covered 90 % of a jump: the remaining gap is (1 - alpha)^n."""
    return 1 if alpha >= 1.0 else math.ceil(math.log(0.1) / math.log(1.0 - alpha))


def reward_vs_urllc_throughput(urllc_mbps: np.ndarray, target_mbps: float, version: str = "v1") -> np.ndarray:
    """One step's reward as URLLC's served throughput varies, the other slices fixed; no latency bound.

    The objective is the default one's weights, with or without a URLLC target (0 means none). Why these inputs:
    URLLC offers more than the target (at least 30 Mb/s), so all of the target can be missed and the slope below it
    shows the whole shortfall penalty; eMBB and BE serve 30 and 20 of the 35 and 25 Mb/s they offer, plausible
    values that only shift the curve, since the reward is a sum over slices."""
    n = len(urllc_mbps)
    weights = np.tile(DEFAULT_OBJECTIVE.weights.as_list(), (n, 1))
    targets = np.tile([0.0, target_mbps, 0.0], (n, 1))
    throughput = np.column_stack([np.full(n, 30.0), urllc_mbps, np.full(n, 20.0)])
    loads = np.tile([35.0, max(30.0, target_mbps + 10.0), 25.0], (n, 1))
    no_bound = np.full(n, np.nan)
    return compute_reward_batch(weights, targets, no_bound, throughput, loads, np.zeros(n),
                                CellConfig().capacity_mbps, version=version)


def latency_penalty(excess: np.ndarray, version: str) -> np.ndarray:
    """The latency part of the reward, as a positive cost, for a relative excess (latency - bound) / bound."""
    n = len(excess)
    bound = 10.0
    zeros = np.zeros((n, 3))
    reward = compute_reward_batch(np.tile([1 / 3, 1 / 3, 1 / 3], (n, 1)), zeros, np.full(n, bound), zeros, zeros,
                                  bound * (1.0 + excess), CellConfig().capacity_mbps, version=version)
    return -reward


# ---------------------------------------------------------------- the figures


def fr(x: float, digits: int | None = None) -> str:
    """A number written the French way, with a decimal comma."""
    return (f"{x:g}" if digits is None else f"{x:.{digits}f}").replace(".", ",")


def styled(ax: Axes, title: str, ylabel: str = "") -> None:
    """The project's axis style, a panel title, and decimal commas on both axes."""
    _style(ax, ylabel)
    ax.set_title(title, loc="left", color=TEXT, fontsize=8.5)
    ax.tick_params(labelsize=7)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda x, _: fr(round(x, 6))))


def plot_reward() -> Figure:
    """(a) A target changes the slope of the reward below it, (b) the latency cost of v1 and v2. A 20 Mb/s URLLC
    target is the order of the testbed's (S1: 21 Mb/s); 0-35 Mb/s covers below and above it."""
    fig = Figure(figsize=(WIDTH_IN, 2.5), facecolor=SURFACE, layout="constrained")
    ax_thr, ax_lat = fig.subplots(1, 2)

    target = 20.0
    urllc = np.linspace(0.0, 35.0, 351)
    with_target = reward_vs_urllc_throughput(urllc, target)
    without = reward_vs_urllc_throughput(urllc, 0.0)
    styled(ax_thr, "(a) Le débit URLLC servi, avec ou sans cible", "récompense du pas")
    ax_thr.plot(urllc, without, color=TEXT_MUTED, lw=LINE_WIDTH, label="sans cible")
    ax_thr.plot(urllc, with_target, color=SLICE_COLOURS["urllc"], lw=LINE_WIDTH, label=f"cible de {target:g} Mb/s")
    ax_thr.axvline(target, color=TEXT_MUTED, lw=0.8, ls=":")
    w = DEFAULT_OBJECTIVE.weights.urllc
    ax_thr.annotate(f"pente ({fr(w)} + {fr(SHORTFALL_PENALTY)}) / C", (target * 0.45, float(np.interp(target * 0.45, urllc,
                    with_target))), xytext=(6, -12), textcoords="offset points", fontsize=7, color=TEXT)
    ax_thr.annotate(f"pente {fr(w)} / C", (target * 1.4, float(np.interp(target * 1.4, urllc, with_target))),
                    xytext=(0, -14), textcoords="offset points", fontsize=7, color=TEXT)
    ax_thr.set_xlabel("débit URLLC servi (Mb/s), les autres tranches fixes", color=TEXT_MUTED, fontsize=8)
    ax_thr.legend(frameon=False, fontsize=7, loc="upper left")

    excess = np.linspace(0.0, 4.0, 401)
    styled(ax_lat, "(b) La latence au-dessus de la borne", "coût de latence")
    ax_lat.plot(excess, latency_penalty(excess, "v1"), color=SLICE_COLOURS["urllc"], lw=LINE_WIDTH,
                label="v1 = min(1, x) : entraînement (v7, v18)")
    ax_lat.plot(excess, latency_penalty(excess, "v2"), color=TEXT_MUTED, lw=LINE_WIDTH, ls="--",
                label="v2 = ln(1 + x) : test d'objectif")
    ax_lat.set_xlabel("dépassement x = (latence − borne) / borne", color=TEXT_MUTED, fontsize=8)
    ax_lat.legend(frameon=False, fontsize=7, loc="lower right")
    ax_lat.set_ylim(0, LATENCY_PENALTY * 1.75)
    return fig


def plot_filter() -> Figure:
    """How long the filter takes to follow a jump of the actor's output, at each alpha the project used. The jump
    takes URLLC from a third of the cell to half, a typical move when a URLLC target arrives; 40 s shows the
    served alpha's 90 % point (22 s) with room after it. The result does not depend on the jump's size."""
    fig = Figure(figsize=(WIDTH_IN, 2.3), facecolor=SURFACE, layout="constrained")
    ax = fig.subplots()
    before, after = np.full(3, 1 / 3), np.array([0.25, 0.50, 0.25])
    seconds = 40
    t = np.arange(-3, seconds + 1)
    raw = np.where(t < 1, before[1], after[1])
    styled(ax, "La part URLLC appliquée quand la sortie de l'acteur saute à t = 1 s", "part des PRB")
    ax.step(t, raw, where="post", color=TEXT, lw=0.9, ls=":", label="sortie de l'acteur (normalisée)")
    curves = [(1.0, "α = 1 : sans filtre", TEXT_MUTED, "-"),
              (SMOOTHING_ALPHA, f"α = {fr(SMOOTHING_ALPHA, 2)} : entraînement de v7", TEXT_MUTED, "--"),
              (SERVED_SMOOTHING_ALPHA, f"α = {fr(SERVED_SMOOTHING_ALPHA, 2)} : servi, et entraînement de v18",
               SLICE_COLOURS["urllc"], "-")]
    for alpha, label, colour, style in curves:
        applied = filter_response(alpha, seconds, before, after)[:, 1]
        ax.plot(t, np.concatenate([np.full(3, before[1]), applied]), color=colour, lw=LINE_WIDTH, ls=style,
                label=label, drawstyle="steps-post")
        n = seconds_to_90(alpha)
        ax.plot([n], [applied[n]], "o", color=colour, ms=4)
        ax.annotate(f"90 % à {n} s", (n, applied[n]), xytext=(4, -10), textcoords="offset points", fontsize=7,
                    color=TEXT)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
    ax.set_xlabel("secondes", color=TEXT_MUTED, fontsize=8)
    ax.set_xlim(t[0], t[-1])
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    return fig


def draw_traffic(ax: Axes, steps: dict[str, tuple], intents: tuple[ScenarioIntent, ...], seconds: int,
                 capacity_mbps: float | None = None) -> None:
    """Offered traffic per slice (lines), each intent's targets over its window (dashed), its submission (dotted)."""
    t, loads = traffic(steps, seconds)
    if capacity_mbps is not None:
        ax.plot(t, sum(loads.values()), color=GRID, lw=LINE_WIDTH * 1.4, zorder=1)
        ax.axhline(capacity_mbps, color=TEXT, lw=0.8, ls=":", zorder=1)
    for s in SLICES:
        ax.plot(t, loads[s], color=SLICE_COLOURS[s], lw=LINE_WIDTH, drawstyle="steps-post", zorder=3)
    for k, intent in enumerate(intents, 1):
        start, end = intent.window
        ax.axvline(intent.at_s, color=TEXT_MUTED, lw=0.7, ls=":", zorder=2)
        ax.annotate(str(k), (intent.at_s, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -8),
                    textcoords="offset points", fontsize=7, color=TEXT, fontweight="bold")
        for s, target in intent.targets.items():
            ax.hlines(target, start, end, colors=SLICE_COLOURS[s], linestyles=(0, (4, 2)), lw=1.2, zorder=4)
        bound = intent.max_latency_ms
        if bound is not None:
            ax.annotate(f"< {bound:g} ms", (end, intent.targets.get("urllc", 0.0)), xytext=(-2, 3),
                        textcoords="offset points", ha="right", fontsize=6.5, color=TEXT)
    ax.set_xlim(0, seconds)


def legend_handles(with_total: bool) -> tuple[list, list[str]]:
    """One shared legend per figure instead of one per panel: the panels draw the same kinds of lines."""
    handles = [Line2D([], [], color=SLICE_COLOURS[s], lw=LINE_WIDTH) for s in SLICES]
    labels = [f"trafic {SLICE_LABELS[s]}" for s in SLICES]
    handles.append(Line2D([], [], color=TEXT_MUTED, lw=1.2, ls=(0, (4, 2))))
    labels.append("cible, sur la durée de l'intention")
    if with_total:
        handles += [Line2D([], [], color=GRID, lw=LINE_WIDTH * 1.4), Line2D([], [], color=TEXT, lw=0.8, ls=":")]
        labels += ["trafic total", f"capacité ({TESTBED_CAPACITY_MBPS:g} Mb/s)"]
    return handles, labels


def plot_scenarios() -> Figure:
    """The testbed's three scenarios as iperf3 plays them, with the total against the cell's capacity, so that the
    overload of S1's and S3's surges shows."""
    fig = Figure(figsize=(WIDTH_IN, 2.6), facecolor=SURFACE, layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, name in zip(axes, ("s1", "s2", "s3")):
        scenario = SCENARIOS[name]
        styled(ax, SCENARIO_TITLES[name], "Mb/s" if name == "s1" else "")
        draw_traffic(ax, segments_to_steps(SEGMENTS[name]), scenario.intents, scenario.seconds,
                     capacity_mbps=TESTBED_CAPACITY_MBPS)
        ax.set_xlabel("secondes", color=TEXT_MUTED, fontsize=8)
    axes[0].set_ylim(0, 100)
    handles, labels = legend_handles(with_total=True)
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=7)
    return fig


def plot_families() -> Figure:
    """One dev instance per family (and per variant of F1 and F4), to show what each family tests. Dev seeds only:
    the test splits are refused by generate() and must not be drawn."""
    fig = Figure(figsize=(WIDTH_IN, 6.4), facecolor=SURFACE, layout="constrained")
    axes = fig.subplots(3, 3, sharex=True, sharey=True)
    for ax, (family, index, title) in zip(axes.flat, FAMILY_PANELS):
        instance = generate(family, index, "dev")
        styled(ax, title)
        draw_traffic(ax, instance.steps, instance.intents, SECONDS)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mb/s", color=TEXT_MUTED, fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("secondes", color=TEXT_MUTED, fontsize=8)
    axes[0, 0].set_ylim(0, 50)
    handles, labels = legend_handles(with_total=False)
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=7)
    fig.suptitle(f"Une instance de dév. par famille (360 s ; C = {BENCH_CAPACITY_MBPS:g} Mb/s ; numéros : les "
                 "intentions, dans l'ordre)", color=TEXT_MUTED, fontsize=7.5, x=0.01, ha="left")
    return fig


def channel_factors(seeds: range, seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """The channel factor of the M10 cell, as the simulator draws it for each seed (eval.sim_profiles.channel_of):
    every second of every UE, and each UE's mean over its run."""
    traces = [channel_of("m10", seed, seconds).factors[:seconds] for seed in seeds]
    return np.concatenate([f.ravel() for f in traces]), np.concatenate([f.mean(axis=0) for f in traces])


def plot_channel() -> Figure:
    """The M10 cell's channel factor at the current cell revision (sim.channel): (a) the three UE of one dev
    instance (F1a, index 0), (b) every second over CHANNEL_SEEDS seeds, (c) each UE's mean over its run. Factor 1 is
    the Mb/s per PRB of the declared capacity, what the verifier and the controllers assume."""
    fig = Figure(figsize=(WIDTH_IN, 2.5), facecolor=SURFACE, layout="constrained")
    trace_ax, second_ax, mean_ax = fig.subplots(1, 3, width_ratios=[2.0, 1, 1])
    example = channel_of("m10", generate("f1", 0, "dev").seed, SECONDS)
    t = np.arange(SECONDS)
    styled(trace_ax, "(a) Les trois UE d'une exécution (F1a, dév.)", "facteur")
    for i, s in enumerate(SLICES):
        trace_ax.plot(t, example.factors[:, i], color=SLICE_COLOURS[s], lw=LINE_WIDTH,
                      label=f"{SLICE_LABELS[s]} : {example.speed_kmh[i]:.0f} km/h, "
                            f"{fr(example.mean_sinr_db[i], 1)} dB en moyenne")
    trace_ax.axhline(1.0, color=TEXT_MUTED, lw=0.8, ls=(0, (4, 3)))
    trace_ax.set_xlim(0, SECONDS)
    trace_ax.set_ylim(0, 2.1)
    trace_ax.set_xlabel("secondes", color=TEXT_MUTED, fontsize=8)
    trace_ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncols=1)
    per_second, per_ue = channel_factors(CHANNEL_SEEDS, SECONDS)
    for ax, values, title in ((second_ax, per_second, "(b) Chaque seconde"), (mean_ax, per_ue, "(c) Moyenne par UE")):
        styled(ax, title)
        ax.hist(values, bins=np.linspace(0, 1.8, 46), color=TEXT_MUTED, edgecolor=SURFACE, linewidth=0.5)
        ax.axvline(1.0, color=TEXT, lw=0.8)
        ax.annotate(f"{len(CHANNEL_SEEDS)} graines\nmoyenne {fr(values.mean(), 3)}\n"
                    f"5–95 % : {fr(np.percentile(values, 5), 2)} à "
                    f"{fr(np.percentile(values, 95), 2)}", (0.03, 0.97), xycoords="axes fraction", va="top",
                    fontsize=6.5, color=TEXT)
        ax.set_yticks([])
        ax.set_xlabel("facteur", color=TEXT_MUTED, fontsize=8)
    return fig


PLOTS = {"plot-recompense": plot_reward, "plot-lissage": plot_filter, "plot-scenarios": plot_scenarios,
         "plot-familles": plot_families, "plot-canal": plot_channel}


def save(fig: Figure, name: str, out_dir: Path) -> list[Path]:
    """PDF for the report (vector, text kept as text), PNG for a quick look."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=200, metadata={"CreationDate": None} if path.suffix == ".pdf" else None)
    return paths


def main(out_dir: Path = OUT_DIR) -> list[Path]:
    """Draw every plot into out_dir (a test passes a temporary folder) and return the files written."""
    written = []
    with rc_context(RC):
        for name, plot in PLOTS.items():
            written += save(plot(), name, out_dir)
    return written


if __name__ == "__main__":
    for path in main():
        print(f"wrote {path}")
