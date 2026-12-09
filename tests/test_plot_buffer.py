"""testbed/plot_buffer.py: Little's-law queue estimate and the 400 Mb plateau on committed M07a data."""

import json
import sys

import numpy as np
import pytest

sys.path.insert(0, "testbed")
import plot_buffer  # noqa: E402
from plot_m07a import SLICES, load_kpm  # noqa: E402


def test_oai_am_buffer_is_400_mb():
    assert plot_buffer.oai_am_buffer_mb() == 400.0


def test_queue_estimate_is_rate_times_wait():
    # 25 Mb/s served, SDUs waited 2000 ms -> 50 Mb were queued ahead of them
    assert plot_buffer.queue_estimate_mb(np.array([2000.0, 0.0]), np.array([25.0, 25.0])).tolist() == [50.0, 0.0]


def test_fluid_queue_fills_then_holds_at_the_cap():
    q = plot_buffer.fluid_queue_mb(offered=40.0, served=25.0, cap_mb=60.0, seconds=6)
    assert q.tolist() == pytest.approx([15.0, 30.0, 45.0, 60.0, 60.0, 60.0])


def test_fluid_queue_drains_after_the_sender_stops():
    q = plot_buffer.fluid_queue_mb(offered=40.0, served=25.0, cap_mb=60.0, seconds=4, drain_s=3)
    assert q.tolist() == pytest.approx([15.0, 30.0, 45.0, 60.0, 35.0, 10.0, 0.0])


def test_departures_see_the_queue_they_found_on_arrival():
    t_dep, found = plot_buffer.seen_by_departures(np.array([0.0, 50.0]), served=25.0)
    assert t_dep.tolist() == [1.0, 4.0]  # arrived at 2 s behind 50 Mb served at 25 Mb/s: leaves at 4 s
    assert found.tolist() == [0.0, 50.0]


def test_run_length_is_relative_not_epoch():
    kpm = load_kpm(plot_buffer.RESULTS / "patched_monitor_raw.jsonl")
    record = json.loads((plot_buffer.RESULTS / f"{plot_buffer.RUN}_embb.json").read_text())
    assert plot_buffer.slice_series(kpm, "embb")["seconds"] == record["start"]["test_start"]["duration"]


@pytest.mark.parametrize("s", SLICES)
def test_overload_plateau_matches_oai_buffer(s):
    # Median over the plateau the fluid model predicts; single reports scatter by a few %.
    kpm, cap = load_kpm(plot_buffer.RESULTS / "patched_monitor_raw.jsonl"), plot_buffer.oai_am_buffer_mb()
    d = plot_buffer.slice_series(kpm, s)
    assert plot_buffer.plateau_median_mb(d, cap) == pytest.approx(cap, rel=0.02)


def test_main_writes_the_png(tmp_path):
    out = plot_buffer.main(tmp_path / "q.png")
    assert out.exists() and out.stat().st_size > 10_000
