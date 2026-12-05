"""M16 on the testbed: the new champion v18 (TQC) against v7 (TD3), paired on the same cell, the same day (rules in
DECISIONS 2026-12-03).

  xapps/rl/build.sh 7 && xapps/rl/build.sh     both images from today's code (v7, then the champion v18)
  uv run python -m eval.m16_testbed --play     3 repeats x S1, S2, S3 x {v7, v18}, order rotated; resumes if stopped
  uv run python -m eval.m16_testbed --score    which pairs count, then the verdict per scenario
  uv run python -m eval.m16_testbed --write    the same, plus the first tries set aside, into
                                               docs/learn/data/M16-testbed.json (committed; read by eval.plot_m16)
  uv run python -m eval.m16_testbed --replay   once, after --score: replays the pairs that didn't count (the first try
                                               is kept as repeatN_lowcap, reported, not scored)

Both arms are LLM + RL as served (the runtime monitor on); only the policy inside the RL xApp image differs, and the
two images must hold the same code (checked before playing). A pair (scenario, repeat) counts when both runs are valid
and each carried >= 0.68 Mb/s per PRB (M11b's rule). Verdict per scenario, over the pairs that count: the median of
v18 - v7 on intent 1's met; < -0.05 worse on the testbed, > 0 better, otherwise no measurable difference.
Raw runs: eval/results/m16_testbed/ (git-ignored).
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from eval.m11b_testbed import MIN_PER_PRB, per_prb
from eval.metrics import load_run, measure_run
from eval.testbed_control import TestbedRun, check_image, play, require_testbed_up, scenario_as_played
from store.events import read_events

RESULTS = Path("eval/results/m16_testbed")
SCORE_FILE = Path("docs/learn/data/M16-testbed.json")
ARMS = (("v7", "agentic-ric/rl-xapp:v7"), ("v18", "agentic-ric/rl-xapp:v18"))
SCENARIOS = ("s1", "s2", "s3")
REPEATS = (1, 2, 3)
BETTER, WORSE = 0.0, -0.05
# Hashes every .py file the image runs, so two images built from different code are caught before a run is played.
CODE_HASH = ("import hashlib, pathlib; h = hashlib.sha256()\n"
             "for p in sorted(pathlib.Path('/app').rglob('*.py')): h.update(str(p).encode() + p.read_bytes())\n"
             "print(h.hexdigest())")


def run_of(arm: str, scenario: str, repeat: int) -> TestbedRun:
    return TestbedRun(arm, scenario, "proposed", repeat)


def order(repeat: int) -> list[tuple[str, str]]:
    """(scenario, arm) in playing order: each scenario's pair is played back to back, and which arm goes first
    alternates by scenario and by repeat, so slow drift of the cell favours neither policy."""
    out = []
    for i, scenario in enumerate(SCENARIOS):
        arms = [a for a, _ in ARMS]
        out += [(scenario, a) for a in (arms if (repeat + i) % 2 else arms[::-1])]
    return out


def image_of(arm: str) -> str:
    return dict(ARMS)[arm]


def check_images() -> None:
    """Both images run this code (capacity, filter), hold the version their tag says, and the same .py files."""
    hashes = {}
    for arm, image in ARMS:
        check_image(image)
        label = subprocess.run(["docker", "image", "inspect", image, "--format",
                                '{{index .Config.Labels "org.agentic-ric.model.version"}}'],
                               capture_output=True, text=True, check=False).stdout.strip()
        if label != arm.removeprefix("v"):
            raise SystemExit(f"{image} holds model version {label or 'none'}, not {arm}: run xapps/rl/build.sh {arm[1:]}")
        hashes[arm] = subprocess.run(["docker", "run", "--rm", "--entrypoint", "/opt/venv/bin/python", image, "-c",
                                      CODE_HASH], capture_output=True, text=True, check=True).stdout.strip()
    if len(set(hashes.values())) != 1:
        raise SystemExit(f"the images run different code ({hashes}): rebuild both from this commit")


def play_all() -> None:
    check_images()
    require_testbed_up()
    for repeat in REPEATS:
        for scenario, arm in order(repeat):
            run = run_of(arm, scenario, repeat)
            if (RESULTS / run.run_id / "run.json").exists():
                continue
            work = play(run, 1.0, results=RESULTS, agent_env={"RL_XAPP_IMAGE": image_of(arm)})
            spec = json.loads((work / "run.json").read_text())
            print(run.run_id, "valid" if spec["valid"] else spec["problems"], flush=True)


def measure(work: Path, scenario: str) -> dict:
    """Validity, the cell's Mb/s per PRB, intent 1's met, and how often the runtime monitor took over (reported only)."""
    spec = json.loads((work / "run.json").read_text())
    events = read_events(work / "events.jsonl")
    intents = measure_run(work, scenario_as_played(scenario, events))["intents"]
    return {"valid": spec["valid"], "per_prb": per_prb(load_run(work)[0]), "met": intents[0]["intent_met"],
            "fallbacks": sum(e["event"] == "executor_fallback" for e in events)}


def counts(pair: dict[str, dict]) -> bool:
    return all(r["valid"] and r["per_prb"] >= MIN_PER_PRB for r in pair.values())


def reading(diffs: list[float]) -> str:
    if not diffs:
        return "inconclusive: no pair counts"
    median = float(np.median(diffs))
    return "better" if median > BETTER else "worse on the testbed" if median < WORSE else "no measurable difference"


def pairs() -> dict:
    out = {}
    for scenario in SCENARIOS:
        for repeat in REPEATS:
            pair = {arm: measure(RESULTS / run_of(arm, scenario, repeat).run_id, scenario) for arm, _ in ARMS}
            out[f"{scenario}/repeat{repeat}"] = {"counts": counts(pair), **pair}
    return out


def score() -> dict:
    out = pairs()
    verdict = {}
    for scenario in SCENARIOS:
        counting = [out[f"{scenario}/repeat{r}"] for r in REPEATS if out[f"{scenario}/repeat{r}"]["counts"]]
        diffs = [p["v18"]["met"] - p["v7"]["met"] for p in counting]
        verdict[scenario] = {"v18_minus_v7": diffs, "median": float(np.median(diffs)) if diffs else None,
                             "reading": reading(diffs)}
    out["verdict"] = verdict
    return out


def first_tries() -> dict:
    """The pairs played before a replay (repeatN_lowcap), measured the same way: reported, never scored."""
    out = {}
    for scenario in SCENARIOS:
        for repeat in REPEATS:
            works = {arm: (RESULTS / run_of(arm, scenario, repeat).run_id).with_name(f"repeat{repeat}_lowcap")
                     for arm, _ in ARMS}
            if all(w.exists() for w in works.values()):
                pair = {arm: measure(work, scenario) for arm, work in works.items()}
                out[f"{scenario}/repeat{repeat}"] = {"counts": counts(pair), **pair}
    return out


def write(path: Path = SCORE_FILE) -> dict:
    out = {"rule": "a pair counts when both runs are valid and each carried >= 0.68 Mb/s per PRB; verdict per "
                   "scenario: median of v18 - v7 on intent 1's met, < -0.05 worse, > 0 better (DECISIONS 2026-12-03)",
           **score(), "first_tries_not_scored": first_tries()}
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def replay() -> None:
    """Keep each pair that didn't count as repeatN_lowcap, then play it again (once: a second failure is left out)."""
    result = pairs()
    for scenario in SCENARIOS:
        for repeat in REPEATS:
            key = f"{scenario}/repeat{repeat}"
            if not result[key]["counts"]:
                set_aside(scenario, repeat)
    play_all()


def set_aside(scenario: str, repeat: int) -> None:
    for arm, _ in ARMS:
        work = RESULTS / run_of(arm, scenario, repeat).run_id
        kept = work.with_name(f"{work.name}_lowcap")
        if kept.exists():
            raise SystemExit(f"{kept} exists: {scenario} repeat {repeat} was replayed already, it is left out")
        work.rename(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--play", action="store_true")
    group.add_argument("--score", action="store_true")
    group.add_argument("--replay", action="store_true")
    group.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.play:
        play_all()
    elif args.replay:
        replay()
    elif args.write:
        print(json.dumps(write()["verdict"], indent=1), f"\nwrote {SCORE_FILE}")
    else:
        print(json.dumps(score(), indent=1, default=float))


if __name__ == "__main__":
    main()
