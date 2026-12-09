"""The report's explanatory plots draw what the code does: the traffic of the scenarios and instances, the filter's
response and the reward's slopes. A wrong index or a stale constant in eval.plot_report would show a behaviour the
system doesn't have; these checks compare its numbers with the modules it plots."""

import math
from pathlib import Path

import numpy as np

from eval import plot_report
from eval.generator import SECONDS, generate
from eval.sim_profiles import channel_of
from eval.testbed_scenarios import SEGMENTS
from rl.policy import SMOOTHING_ALPHA
from rl.runner import SERVED_SMOOTHING_ALPHA
from sim.cell import CellConfig
from sim.reward import LATENCY_PENALTY, SHORTFALL_PENALTY
from verifier.objective import DEFAULT_OBJECTIVE, SLICES


def test_the_scenario_traffic_is_the_segments_second_by_second() -> None:
    for name, segments in SEGMENTS.items():
        t, loads = plot_report.traffic(plot_report.segments_to_steps(segments), 360)
        start = 0
        for duration, segment in segments:
            inside = (t >= start) & (t < start + duration)
            for s in SLICES:
                assert np.all(loads[s][inside] == segment[s]), (name, s, start)
            start += duration


def test_the_instance_traffic_follows_its_steps() -> None:
    instance = generate("f3", 0, "dev")  # many steps on URLLC
    t, loads = plot_report.traffic(instance.steps, SECONDS)
    for start, mbps in instance.steps["urllc"]:
        assert loads["urllc"][int(start)] == mbps


def test_the_filter_covers_90_percent_of_a_jump_when_the_formula_says() -> None:
    before, after = np.full(3, 1 / 3), np.array([0.25, 0.5, 0.25])
    for alpha in (1.0, SMOOTHING_ALPHA, SERVED_SMOOTHING_ALPHA):
        n = plot_report.seconds_to_90(alpha)
        applied = plot_report.filter_response(alpha, 40, before, after)[:, 1]
        gap = (after[1] - applied) / (after[1] - before[1])
        assert gap[n] <= 0.1 + 1e-12 and (n == 1 or gap[n - 1] > 0.1)
        assert np.allclose(plot_report.filter_response(alpha, 5, before, after).sum(axis=1), 1.0)
    assert plot_report.seconds_to_90(SERVED_SMOOTHING_ALPHA) == math.ceil(math.log(0.1) / math.log(0.9))


def test_the_reward_slopes_are_the_weight_plus_the_shortfall_penalty_below_the_target() -> None:
    urllc = np.array([5.0, 10.0, 25.0, 30.0])
    reward = plot_report.reward_vs_urllc_throughput(urllc, target_mbps=20.0)
    w, capacity = DEFAULT_OBJECTIVE.weights.urllc, CellConfig().capacity_mbps
    assert math.isclose((reward[1] - reward[0]) / 5.0, (w + SHORTFALL_PENALTY) / capacity)
    assert math.isclose((reward[3] - reward[2]) / 5.0, w / capacity)
    without = plot_report.reward_vs_urllc_throughput(urllc, target_mbps=0.0)
    assert np.allclose(reward[2:], without[2:])  # above the target, the target costs nothing


def test_the_latency_cost_is_v1_capped_and_v2_logarithmic() -> None:
    excess = np.array([0.0, 0.5, 1.0, 3.0])
    assert np.allclose(plot_report.latency_penalty(excess, "v1"), LATENCY_PENALTY * np.minimum(1.0, excess))
    assert np.allclose(plot_report.latency_penalty(excess, "v2"), LATENCY_PENALTY * np.log1p(excess))


def test_the_channel_plot_draws_the_simulators_channel_at_mean_one() -> None:
    per_second, per_ue = plot_report.channel_factors(range(3), 50)
    first = channel_of("m10", 0, 50).factors
    assert np.array_equal(per_second[:150], first.ravel())
    assert np.allclose(per_ue[:3], first.mean(axis=0))
    per_second, _ = plot_report.channel_factors(range(400), SECONDS)
    assert abs(per_second.mean() - 1.0) < 0.02  # 1 on average by construction (sim.channel.MEAN_EFFICIENCY_BPS_HZ)


def test_main_writes_a_pdf_and_a_png_per_plot(tmp_path: Path) -> None:
    written = plot_report.main(tmp_path)
    assert sorted(p.name for p in written) == sorted(f"{name}.{ext}" for name in plot_report.PLOTS for ext in ("pdf", "png"))
    assert all(p.stat().st_size > 0 for p in written)
