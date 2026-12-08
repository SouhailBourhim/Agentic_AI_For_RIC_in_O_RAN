"""M15: the evidence figure plots what the registered scorers wrote, and each row's reading agrees with its rule.

A wrong file, field or sign in eval.plot_final would put a number next to the wrong verdict; these checks catch
that without rescoring anything: they compare with the committed files and the scorers' own reading functions.
"""

import csv
import json
from pathlib import Path

from eval import m10c, m14, m16_testbed, m17, m18, plot_final

ROWS = [row for _, rows, _ in plot_final.PANELS for row in rows()]


def test_every_source_file_is_committed() -> None:
    assert all((plot_final.DATA / name).exists() for name in plot_final.SOURCES)


def test_the_m09d_rows_are_the_scorer_s_numbers() -> None:
    table = {r["hypothesis"]: r for r in csv.DictReader((plot_final.DATA / "M09d-hypotheses.csv").open())}
    plotted = {row.study: row for row in ROWS if row.study.startswith("M09d")}
    assert sorted(plotted) == ["M09d P1", "M09d P2", "M09d P3a", "M09d P4", "M09d P5"]
    for study, row in plotted.items():
        source = table[study.removeprefix("M09d ")]
        assert row.value == float(source["mean_diff"])
        assert row.interval == (float(source["low_95"]), float(source["high_95"]))


def test_the_interval_rows_are_the_scorer_s_numbers_and_readings() -> None:
    h1 = json.loads((plot_final.DATA / "M10c-result.json").read_text())["h1"]
    dev = json.loads((plot_final.DATA / "M14-dev.json").read_text())
    expected = [(h1["mean"], h1["reading"]), (dev["r2_best_vs_formula_est"]["mean"], dev["r2_best_vs_formula_est"]["reading"])]
    expected += [(r1["mean"], r1["reading"]) for r1 in dev["r1_vs_td3"].values()]
    plotted = [row for row in ROWS if row.study in ("M10c′ H1", "M14 R2", "M14 R1")]
    assert [(row.value, row.reading) for row in plotted] == expected
    for row in plotted:  # the reading is what the registered reading function says of the interval
        reading = m14.versus_td3 if row.study == "M14 R1" else m10c.reading
        assert row.reading == reading(*row.interval)


def test_every_pass_fail_row_agrees_with_its_threshold() -> None:
    """'holds' exactly when the value (the low end of the interval, if any) is at or above the threshold."""
    judged = [row for row in ROWS if row.reading in ("holds", "fails")]
    assert len(judged) == 17  # the other 12 rows carry the scorer's own words (formula better, non-inferior...)
    for row in judged:
        (threshold,) = row.thresholds
        measured = row.interval[0] if row.interval else row.value
        assert (measured >= threshold) == (row.reading == "holds"), row


def test_every_row_names_a_claim_and_a_kind() -> None:
    claims = (Path("docs") / "CLAIMS.md").read_text()
    for row in ROWS:
        assert f"| {row.claim} |" in claims, row.claim
        assert row.kind in plot_final.KINDS


def test_the_figure_is_written(tmp_path: Path) -> None:
    out = plot_final.plot(tmp_path / "evidence.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_m16_rows_are_the_benchmark_s_and_the_testbed_scorer_s_numbers() -> None:
    bench = {r["study"]: r for r in csv.DictReader((plot_final.DATA / "M09c-selection.csv").open())}["m16_tqc"]
    verdict = json.loads((plot_final.DATA / "M16-testbed.json").read_text())["verdict"]
    plotted = [row for row in ROWS if row.claim in ("C30", "C31")]
    assert plotted[0].value == float(bench["mean_met"]) - float(bench["v7_mean_met"])
    assert plotted[0].reading == ("holds" if bench["beats_champion"] == "True" else "fails")
    assert [(row.value, row.reading) for row in plotted[1:]] == [(v["median"], v["reading"]) for v in verdict.values()]
    for row in plotted[1:]:  # the reading is the testbed scorer's, from the plotted median
        assert row.reading == m16_testbed.reading([row.value])


def test_the_m17_row_is_the_scorer_s_paired_difference() -> None:
    summary = {r["part"]: r for r in csv.DictReader((plot_final.DATA / "M17-summary.csv").open())}
    row = summary["loop, paraphrase minus template"]
    (plotted,) = [r for r in ROWS if r.claim == "C33"]
    assert (plotted.value, plotted.interval) == (float(row["value"]), (float(row["low_95"]), float(row["high_95"])))
    assert plotted.reading == row["reading"] == m17.loop_reading(*plotted.interval)


def test_the_m18_row_is_the_benchmark_s_paired_difference_and_reading() -> None:
    [bench] = [r for r in csv.DictReader((plot_final.DATA / "M18-benchmark.csv").open()) if r["group"] == "all families"]
    (plotted,) = [r for r in ROWS if r.claim == "C36"]
    assert (plotted.value, plotted.interval) == (float(bench["mean_diff"]), (float(bench["low_95"]), float(bench["high_95"])))
    assert plotted.thresholds == (-m18.MARGIN,)
    assert plotted.reading == bench["reading"] == ("non-inferior" if plotted.interval[0] >= -m18.MARGIN else "not shown")
