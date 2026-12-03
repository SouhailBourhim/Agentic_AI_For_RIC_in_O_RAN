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
