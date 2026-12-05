"""M16's testbed check (eval/m16_testbed.py): what it plays and how it scores, without the testbed.

What these tests hold: each repeat plays every scenario with both images, each pair back to back with the first arm
alternating; a pair counts only when both runs are valid and fast enough; the reading follows the registered
thresholds; each arm's run gets its own image through compose's RL_XAPP_IMAGE; the image check runs on the image it is
given; and the code hash tells two images with the same .py files from two with different ones.
"""

import subprocess
from pathlib import Path

import pytest

from eval import m16_testbed as m16
from eval import testbed_control


def test_each_repeat_plays_every_pair_back_to_back_with_the_first_arm_alternating() -> None:
    firsts = []
    for repeat in m16.REPEATS:
        played = m16.order(repeat)
        assert sorted(played) == sorted((s, a) for s in m16.SCENARIOS for a, _ in m16.ARMS)
        for i, scenario in enumerate(m16.SCENARIOS):
            assert {played[2 * i][0], played[2 * i + 1][0]} == {scenario}
            firsts.append(played[2 * i][1])
    for i in range(len(m16.SCENARIOS)):  # the same scenario, one repeat later: the other arm first
        assert firsts[i] != firsts[i + len(m16.SCENARIOS)]
    assert firsts.count("v7") in (4, 5) and firsts.count("v18") in (4, 5)


def run(valid: bool = True, per_prb: float = 0.72) -> dict:
    return {"valid": valid, "per_prb": per_prb, "met": 0.9, "fallbacks": 0}


def test_a_pair_counts_only_when_both_runs_are_valid_and_carry_enough_per_prb() -> None:
    assert m16.counts({"v7": run(), "v18": run()})
    assert not m16.counts({"v7": run(valid=False), "v18": run()})
    assert not m16.counts({"v7": run(), "v18": run(per_prb=0.67)})
    assert m16.counts({"v7": run(per_prb=m16.MIN_PER_PRB), "v18": run()})


def test_the_reading_follows_the_registered_thresholds() -> None:
    assert m16.reading([]) == "inconclusive: no pair counts"
    assert m16.reading([0.01, -0.2, 0.03]) == "better"
    assert m16.reading([0.0, -0.04, 0.02]) == "no measurable difference"
    assert m16.reading([-0.06, -0.3, 0.1]) == "worse on the testbed"
    assert m16.reading([-0.05]) == "no measurable difference"  # the bound itself is not worse


def test_each_arm_runs_its_own_image_through_compose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    compose = Path("testbed/rfsim-flexric").glob("docker-compose*.y*ml")
    assert any("${RL_XAPP_IMAGE:-agentic-ric/rl-xapp:latest}" in f.read_text() for f in compose)
    played = []
    monkeypatch.setattr(m16, "RESULTS", tmp_path)
    monkeypatch.setattr(m16, "check_images", lambda: None)
    monkeypatch.setattr(m16, "require_testbed_up", lambda: None)

    def fake_play(run, scale, results, agent_env):
        played.append((run.study, agent_env["RL_XAPP_IMAGE"]))
        work = results / run.run_id
        work.mkdir(parents=True)
        (work / "run.json").write_text('{"valid": true}')
        return work

    monkeypatch.setattr(m16, "play", fake_play)
    m16.play_all()
    assert len(played) == len(m16.REPEATS) * len(m16.SCENARIOS) * len(m16.ARMS)
    assert set(played) == {("v7", "agentic-ric/rl-xapp:v7"), ("v18", "agentic-ric/rl-xapp:v18")}
    played.clear()
    m16.play_all()  # resumes: nothing left to play
    assert played == []


def test_the_image_check_runs_on_the_image_it_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd)
        out = f"{testbed_control.TESTBED_CAPACITY_MBPS} {testbed_control.SERVED_SMOOTHING_ALPHA}"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(testbed_control.subprocess, "run", fake_run)
    testbed_control.check_image("agentic-ric/rl-xapp:v7")
    testbed_control.check_image()
    assert "agentic-ric/rl-xapp:v7" in seen[0] and testbed_control.RL_IMAGE in seen[1]


def code_hash(root: Path) -> str:
    out = subprocess.run(["python", "-c", m16.CODE_HASH.replace("/app", str(root))], capture_output=True, text=True,
                         check=True)
    return out.stdout.strip()


def test_the_code_hash_tells_same_code_from_different_code(tmp_path: Path) -> None:
    """Both images have their code at /app, so the hash is taken at one root: a different model file keeps it, a
    changed or added .py file changes it."""
    (tmp_path / "rl").mkdir()
    (tmp_path / "model").mkdir()
    (tmp_path / "rl" / "runner.py").write_text("x = 1\n")
    (tmp_path / "model" / "td3.zip").write_bytes(b"v7 weights")
    first = code_hash(tmp_path)
    (tmp_path / "model" / "td3.zip").unlink()
    (tmp_path / "model" / "tqc.zip").write_bytes(b"v18 weights")  # the model differs by design
    assert code_hash(tmp_path) == first
    (tmp_path / "rl" / "runner.py").write_text("x = 2\n")
    assert code_hash(tmp_path) != first
    (tmp_path / "rl" / "runner.py").write_text("x = 1\n")
    (tmp_path / "rl" / "extra.py").write_text("")
    assert code_hash(tmp_path) != first


def test_the_written_score_keeps_the_first_tries_apart_from_the_scored_pairs(monkeypatch: pytest.MonkeyPatch,
                                                                             tmp_path: Path) -> None:
    """--write stores the verdict from the pairs played last, and the pairs set aside by --replay only as reported."""
    monkeypatch.setattr(m16, "RESULTS", tmp_path)
    for arm, _ in m16.ARMS:
        for scenario in m16.SCENARIOS:
            for repeat in m16.REPEATS:
                (tmp_path / m16.run_of(arm, scenario, repeat).run_id).mkdir(parents=True)
    first = tmp_path / m16.run_of("v7", "s2", 1).run_id
    for arm, _ in m16.ARMS:
        (tmp_path / m16.run_of(arm, "s2", 1).run_id).with_name("repeat1_lowcap").mkdir()
    met = {"v7": 0.8, "v18": 0.9}

    def fake_measure(work: Path, scenario: str) -> dict:
        lowcap = work.name.endswith("_lowcap")
        arm = work.relative_to(tmp_path).parts[0]
        return {"valid": True, "per_prb": 0.5 if lowcap else 0.75, "met": 0.0 if lowcap else met[arm], "fallbacks": 0}

    monkeypatch.setattr(m16, "measure", fake_measure)
    out = m16.write(tmp_path / "M16-testbed.json")
    assert first.with_name("repeat1_lowcap").exists()
    assert list(out["first_tries_not_scored"]) == ["s2/repeat1"]
    assert not out["first_tries_not_scored"]["s2/repeat1"]["counts"]
    assert out["verdict"]["s2"]["v18_minus_v7"] == pytest.approx([0.1, 0.1, 0.1])
    assert (tmp_path / "M16-testbed.json").exists()


def test_the_m16_figure_draws_from_the_committed_files_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from eval import plot_m16

    monkeypatch.setattr(plot_m16, "MODELS", tmp_path / "absent")  # nothing git-ignored is read when drawing
    fig = plot_m16.plot()
    assert len(fig.axes) == 4
    fig.savefig(tmp_path / "m16.png")


def test_the_m16_table_marks_the_checkpoint_each_run_kept(tmp_path: Path) -> None:
    import csv
    import json

    from eval import plot_m16

    def check(step: int, t1a: bool, t1b: float) -> dict:
        return {"step": step, "t1a_share_positive": 0.95 if t1a else 0.8, "t1b_captured": t1b, "reward": 0.2,
                "t2_pass": True, "t1a_pass": t1a, "t1a_required": True}

    models = tmp_path / "models"
    models.mkdir()
    (models / "tqc_v9_noswitch_seed100_validation.json").write_text(json.dumps(
        [check(50_000, True, 0.6), check(75_000, False, 0.9), check(100_000, True, 0.7)]))
    model = {"material_cases": 98, "t1a_share_positive": 0.95, "t1b_captured": 0.8, "t1a_pass": True,
             "t1b_pass": True, "t2_pass": True, "pass": True, "reward": 0.29, "equal_split_reward": 0.15,
             "original_gap": float("nan")}
    test = tmp_path / "test_result.json"
    test.write_text(json.dumps({"split": "m16_test", "material_threshold": 0.02, "t1a_min": 0.9, "t1b_min": 0.5,
                                "min_share": 0.05, "models": {"tqc_v9_noswitch_seed100_best": model}}))
    plot_m16.table(models, test, tmp_path)
    with (tmp_path / "M16-validation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["kept"] for r in rows] == ["False", "False", "True"]  # 75k has the best T1b but fails T1a
    assert "original_gap" not in json.loads((tmp_path / "M16-heldout.json").read_text())["models"][
        "tqc_v9_noswitch_seed100_best"]
