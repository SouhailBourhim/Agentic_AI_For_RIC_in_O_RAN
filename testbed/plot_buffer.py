"""Figure for docs/learn/KPIs-and-buffers.md: how big the gNB's RLC queue gets, from KPM alone.

  uv run python testbed/plot_buffer.py

KPM gives no queue size, but Little's law gives one: in a FIFO queue, what is queued = departure
rate x time spent waiting (L = lambda W). Per KPM report, lambda is DRB.UEThpDl (what left the RLC
queue) and W is DRB.RlcSduDelayDl (how long the SDUs that left had waited). The product, in Mb, is
how much was queued when those SDUs arrived.

During the 3 x 40 Mb/s overload of M07a (testbed/results/m07a/), the estimate climbs and then
stays flat at OAI's RLC AM buffer limit: 10 MB x 5 = 400 Mb per DRB. The simulator's limit per
slice (sim/cell.py, max_backlog_mb) is drawn too, and so is the simulator's own queue equation
(sim.cell.step_slice) replayed with the testbed's numbers and the OAI limit.
"""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parent))  # testbed/, for plot_m07a
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `import sim`
from plot_m07a import SLICES, iperf_series, load_kpm  # noqa: E402
from sim.cell import CellConfig, step_slice  # noqa: E402
from sim.plot import LINE_WIDTH, SLICE_COLOURS, SLICE_LABELS, SURFACE, TEXT, TEXT_MUTED, _style  # noqa: E402

RESULTS = Path("testbed/results/m07a")
RUN = "patched_together_40M_40M_40M"
OUT = Path("docs/learn/img/KPIs-rlc-queue.png")

# OAI v3.0.0 (var/build/oai, from testbed/gnb/build.sh). A downlink DRB is RLC AM by default
# (um_on_default_drb = 0, openair2/GNB_APP/gnb_paramdef.h:148; our gnb.conf does not set it).
OAI_RLC_TX_MAXSIZE_BYTES = 10_000_000  # common/platform_constants.h:70
OAI_AM_FACTOR = 5  # openair2/LAYER2/nr_rlc/nr_rlc_entity.c:83, ret->tx_maxsize = tx_maxsize * 5
BITS_PER_BYTE = 8
# Seconds shown after the sender stops: long enough for a full buffer to drain at the served rate.
DRAIN_S = 18


def oai_am_buffer_mb() -> float:
    """The most an RLC AM entity holds before it drops new SDUs, in Mb (10^6 bits)."""
    return OAI_RLC_TX_MAXSIZE_BYTES * OAI_AM_FACTOR * BITS_PER_BYTE / 1e6


def queue_estimate_mb(delay_ms: np.ndarray, thr_mbps: np.ndarray) -> np.ndarray:
    """Little's law per report: queued Mb = served Mb/s x seconds waited."""
    return np.asarray(thr_mbps) * np.asarray(delay_ms) / 1000.0


def offered_mbps(path: Path) -> float:
    """The rate the iperf3 sender was told to send (its own record, not the file name)."""
    return json.loads(path.read_text())["start"]["test_start"]["target_bitrate"] / 1e6


def fluid_queue_mb(offered: float, served: float, cap_mb: float, seconds: int, drain_s: int = 0) -> np.ndarray:
    """The simulator's queue equation (sim.cell.step_slice), one slice given the whole of a cell
    that serves `served` Mb/s, with a buffer of cap_mb: `seconds` of `offered` Mb/s, then
    `drain_s` seconds of nothing. Returns the backlog at the end of each second."""
    cfg = CellConfig(capacity_mbps=served, max_backlog_mb=cap_mb)
    backlog, out = 0.0, []
    for k in range(seconds + drain_s):
        load = offered if k < seconds else 0.0
        backlog = step_slice(1.0, load, backlog, cfg.base_latency_ms["embb"], cfg).backlog_mb
        out.append(backlog)
    return np.array(out)


def seen_by_departures(queue_mb: np.ndarray, served: float) -> tuple[np.ndarray, np.ndarray]:
    """What a Little's-law estimate from departures shows: the SDU that arrives at the end of
    second k finds queue_mb[k] ahead of it, leaves queue_mb[k] / served seconds later, and its
    wait x the departure rate gives back queue_mb[k]. Returns (departure times, queue found)."""
    t_arrival = np.arange(1, len(queue_mb) + 1, dtype=float)
    return t_arrival + queue_mb / served, queue_mb


def slice_series(kpm: dict, s: str) -> dict[str, np.ndarray | float]:
    """One slice during the run (3 s before, DRAIN_S after): time in the run, queue estimate, inputs."""
    start, t_iperf, _ = iperf_series(RESULTS / f"{RUN}_{s}.json")
    k = kpm[s]
    window = (k["t"] >= start - 3) & (k["t"] <= t_iperf[-1] + DRAIN_S)
    thr = k["thp"][window]
    return {
        "t": k["t"][window] - start,
        "queue_mb": queue_estimate_mb(k["delay"][window], thr),
        "served_mbps": float(np.median(thr[thr > 0.5 * thr.max()])),  # while the slice was sending
        "offered_mbps": offered_mbps(RESULTS / f"{RUN}_{s}.json"),
        "seconds": int(round(t_iperf[-1] - start)),  # iperf_series gives absolute times
    }


def plateau_s(d: dict, cap_mb: float) -> tuple[float, float]:
    """When departing SDUs should all have found a full buffer: the queue is full from
    cap / (offered - served) s until the sender stops, and each SDU leaves cap / served s after it
    arrived. One second is trimmed at each end, for the 1 s reports."""
    wait = cap_mb / d["served_mbps"]
    full_from = cap_mb / (d["offered_mbps"] - d["served_mbps"])
    return full_from + wait + 1.0, d["seconds"] + wait - 1.0


def plateau_median_mb(d: dict, cap_mb: float) -> float:
    """Median of the KPM queue estimate over the predicted plateau."""
    lo, hi = plateau_s(d, cap_mb)
    inside = (d["t"] >= lo) & (d["t"] <= hi)
    return float(np.median(d["queue_mb"][inside]))


def all_series() -> dict[str, dict]:
    """slice_series for the three slices of the overload run."""
    kpm = load_kpm(RESULTS / "patched_monitor_raw.jsonl")
    return {s: slice_series(kpm, s) for s in SLICES}


def plot_queue(series: dict[str, dict]) -> Figure:
    """One panel per slice: the KPM queue estimate against the simulator's queue equation run with
    the testbed's numbers and OAI's buffer, plus both buffer limits."""
    cap = oai_am_buffer_mb()
    sim_cap = CellConfig().max_backlog_mb
    fig = Figure(figsize=(13, 4.6), facecolor=SURFACE, layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, s in zip(axes, SLICES):
        d = series[s]
        fluid = fluid_queue_mb(d["offered_mbps"], d["served_mbps"], cap, d["seconds"], DRAIN_S)
        ax.plot(np.arange(1, len(fluid) + 1), fluid, color=TEXT_MUTED, linewidth=1.0, linestyle="--",
                label=f"sim queue equation ({d['offered_mbps']:.0f} in, {d['served_mbps']:.1f} out): queue now")
        t_dep, found = seen_by_departures(fluid, d["served_mbps"])
        ax.plot(t_dep, found, color=TEXT_MUTED, linewidth=LINE_WIDTH, label="same, as the SDUs leaving saw it")
        ax.plot(d["t"], d["queue_mb"], color=SLICE_COLOURS[s], linewidth=LINE_WIDTH, marker="o", markersize=3,
                label="KPM: UEThpDl × RlcSduDelayDl")
        ax.set_xlim(-3, d["seconds"] + DRAIN_S)
        ax.axhline(cap, color=TEXT, linewidth=1.0, linestyle=":")
        ax.annotate(f"OAI RLC AM buffer {cap:.0f} Mb", (0, cap), xytext=(2, 4), textcoords="offset points",
                    color=TEXT, fontsize=8)
        ax.axhline(sim_cap, color=TEXT_MUTED, linewidth=1.0, linestyle=":")
        ax.annotate(f"simulator buffer {sim_cap:.0f} Mb", (0, sim_cap), xytext=(2, 4), textcoords="offset points",
                    color=TEXT_MUTED, fontsize=8)
        ax.set_ylim(0, cap * 1.15)
        ax.set_title(SLICE_LABELS[s], color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("time in the run (s)", color=TEXT_MUTED, fontsize=8)
        _style(ax, "queued in RLC (Mb)" if s == "embb" else "")
    handles, labels = axes[0].get_legend_handles_labels()  # same three lines in every panel: one legend
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle(f"Overload (3 × 40 Mb/s): the RLC queue fills to OAI's AM buffer limit, "
                 f"{cap / sim_cap:.0f} × the simulator's", color=TEXT, fontsize=12, x=0.01, ha="left")
    return fig


def main(out: Path = OUT) -> Path:
    """Write the figure and print, per slice, the numbers the note quotes."""
    out.parent.mkdir(parents=True, exist_ok=True)
    series, cap = all_series(), oai_am_buffer_mb()
    plot_queue(series).savefig(out, dpi=120)
    for s in SLICES:
        d = series[s]
        lo, hi = plateau_s(d, cap)
        print(f"{s}: offered {d['offered_mbps']:.1f} Mb/s, served {d['served_mbps']:.1f} Mb/s, "
              f"full buffer = {cap / d['served_mbps']:.1f} s of wait, "
              f"KPM estimate {lo:.1f}-{hi:.1f} s: median {plateau_median_mb(d, cap):.1f} Mb")
    return out


if __name__ == "__main__":
    print(main())
