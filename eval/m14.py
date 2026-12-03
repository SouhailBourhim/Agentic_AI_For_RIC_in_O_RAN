"""M14: is M10c''s "formula better" specific to TD3? Four other learners on the same recipe, dev only (exploratory).

  uv run python -m eval.m14 --choose-configs   after rl.sweep m14-tune: one config per learner -> M14-configs.json
  uv run python -m eval.m14 --choose           after rl.sweep m14-confirm: the median seed per learner -> M14-policies.json
  uv run python -m eval.m14 --dev              every arm, static and formula_est on the 160 m10c dev instances -> M14-dev.json

Same mode as M10b and M10c': no LLM; each intent's stated facts go through the real verifier and apply step, and only
the executor differs. Every choice above is made on the goal test's m10c_validation split, never on the dev instances,
which are only played at the end. Dev only, by Souhail's choice (2026-12-01): there is no held-out split here, so the
readings are indications, not claims; the rules are in docs/DECISIONS.md (M14 pre-registration).
Raw runs: eval/results/m14/ (git-ignored). Tables: docs/learn/data/M14-*.
"""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from eval import benchmark, m10b
from eval.generator import M10C_FAMILIES, Instance, dev_instances
from eval.harness import RunSpec, run_once
from eval.m10c import EQUIVALENCE, reading
from eval.sim_profiles import KPI_DELAY_TICKS, channel_of, noise_std
from eval.validate_sim import CLOCK_OFFSET_S
from rl import algos, m09
from rl.runner import SERVED_SMOOTHING_ALPHA
from rl.sweep import M14_CHOICE, M14_CONFIRM_SEEDS, M14_TUNE_SEEDS, checkpoint_reward, config_tag, median_seeds, run_name

PROFILE = "m10"
RESULTS = Path("eval/results/m14")
DATA = Path("docs/learn/data")
POLICIES = DATA / "M14-policies.json"
TUNE_DIR, CONFIRM_DIR = Path("models/m14/tune"), Path("models/m14/confirm")
ARMS = ("td3",) + algos.M14_ALGOS  # one RL executor per learner; TD3 is the reference (R1)
BASELINES = ("static", "formula_est")  # formula_est: M10b's comparator, the one M10c' lost to (R2)
RL = "m10_rl"  # the harness's executor for "the run's policy file", at the m10c recipe's alpha
WORKERS = 8


# ---------------------------------------------------------------- the choices (goal-test validation only)


def seed_score(model: Path) -> tuple[float, float] | None:
    """A tune-round seed's score: its best validation reward among checks that beat the equal split (T2), with that
    check's T1a for ties. None if no check beat the equal split."""
    history = model.with_name(f"{model.stem}_validation.json")
    if not history.exists():
        raise SystemExit(f"{history} is missing: has the tune round finished?")
    passing = [m for m in json.loads(history.read_text()) if m["t2_pass"]]
    if not passing:
        return None
    best = max(passing, key=lambda m: (m["reward"], m["t1a_share_positive"]))
    return best["reward"], best["t1a_share_positive"]


def config_score(config: str, folder: Path = TUNE_DIR, seeds: tuple[int, ...] = M14_TUNE_SEEDS) -> tuple[float, float]:
    """A config's score: the median over its seeds of (reward, T1a); a seed that never beat the equal split counts as
    the lowest possible score, so it pulls the median down instead of being dropped."""
    scores = [seed_score(folder / f"{run_name(config, s)}.zip") or (float("-inf"), float("-inf")) for s in seeds]
    return statistics.median(s[0] for s in scores), statistics.median(s[1] for s in scores)


def choose_configs(folder: Path = TUNE_DIR, out: Path = M14_CHOICE) -> dict:
    """Per learner, the config with the highest median validation reward, then the highest median T1a."""
    scores = {c: config_score(c, folder) for c in algos.TUNE_CONFIGS}
    chosen = {a: max(algos.configs_of(a), key=lambda c: scores[c]) for a in algos.M14_ALGOS}
    result = {"chosen": chosen, "scores": {c: {"reward": r, "t1a": t} for c, (r, t) in scores.items()}}
    out.write_text(json.dumps(result, indent=1))
    return result


def arm_configs() -> dict[str, str]:
    """The config each arm of the confirm round uses: TD3's M10c' recipe, and the chosen config of every other learner."""
    if not M14_CHOICE.exists():
        raise SystemExit("run --choose-configs first")
    return {"td3": "td3", **json.loads(M14_CHOICE.read_text())["chosen"]}


def choose(folder: Path = CONFIRM_DIR) -> dict:
    """Per arm, the median seed by validation reward (rl.sweep.median_seeds, as M10c'); if it kept no checkpoint, its
    final model (M10c''s registered fallback), so each arm plays whatever training gave."""
    policies = {}
    for arm, config in arm_configs().items():
        recipe = config_tag(config)[1:]  # sac_m10c_a_seed90.zip -> algo "sac", recipe "m10c_a"
        runs = [folder / f"{run_name(config, s)}.zip" for s in M14_CONFIRM_SEEDS]
        if missing := [r for r in runs if not r.exists()]:
            raise SystemExit(f"{len(missing)} confirm runs missing, e.g. {missing[0]}")
        best = median_seeds(folder, (recipe,), algo=arm)[recipe]
        ranked = sorted(runs, key=lambda r: -1e9 if checkpoint_reward(r) is None else checkpoint_reward(r))
        median = ranked[(len(ranked) - 1) // 2]
        policies[arm] = {"config": config, "median_seed": median.stem, "file": str(best if best else median),
                         "fallback_to_final_model": best is None,
                         "checkpoints_kept": sum(checkpoint_reward(r) is not None for r in runs),
                         "validation_reward": {r.stem: checkpoint_reward(r) for r in runs}}
    POLICIES.write_text(json.dumps(policies, indent=1))
    return policies


# ---------------------------------------------------------------- the dev runs


def study_of(executor: str) -> str:
    """Each RL arm plays in its own study, so the runs of five policies with the same executor name do not collide."""
    return "dev" if executor in BASELINES else f"dev_{executor}"


def play(job: tuple[Instance, str, str | None]) -> Path:
    """One executor on one instance of the m10 cell, as eval.m10c.play; an RL arm is m10_rl on its own file."""
    inst, executor, policy = job
    learned = executor in ARMS
    work = m10b.work_of(inst, RL if learned else executor, study_of(executor), RESULTS)
    if (work / "run.json").exists():
        return work
    alpha = m09.M10C_ALPHA if learned else SERVED_SMOOTHING_ALPHA  # the alpha each executor is served at (M10c')
    spec = RunSpec(study_of(executor), inst.name, "scripted", inst.seed, alpha=alpha, delay_ticks=KPI_DELAY_TICKS,
                   executor=RL if learned else executor)
    return run_once(spec, inst.scenario(), work, Path(policy) if learned else None,
                    cfg=benchmark.profile_cell(inst, PROFILE), traffic=inst.traffic(noise_std()),
                    clock_offset_s=CLOCK_OFFSET_S, channel=channel_of(PROFILE, inst.seed))


def score(instances: list[Instance]) -> list[dict]:
    """All rows, the RL arms renamed to their learner. The verifier is deterministic and sees the same intents in
    every run, so its answers must agree across all seven executors (m10b.score checks it within a study)."""
    rows = m10b.score(instances, BASELINES, "dev", RESULTS)
    for arm in ARMS:
        rows += [{**r, "executor": arm} for r in m10b.score(instances, [RL], study_of(arm), RESULTS)]
    answers: dict[tuple[str, int], bool] = {}
    for r in rows:
        if answers.setdefault((r["instance"], r["intent"]), r["accepted"]) != r["accepted"]:
            raise RuntimeError(f"{r['instance']} intent {r['intent']}: the verifier answered differently across arms")
    return rows


def versus_td3(low: float, high: float, margin: float = EQUIVALENCE) -> str:
    """R1's readings of a learner-minus-TD3 interval, in M10c''s order and with its ±0.05 equivalence margin."""
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    if low > -margin and high < margin:
        return "equivalent"
    return "inconclusive"


def comparison(rows: list[dict], a: str, b: str) -> dict:
    """a minus b over accepted intents: the mean, its 95 % cluster-bootstrap interval, and the same per family."""
    mean, low, high = m10b.paired_interval(rows, a, b)
    families = {f: m10b.paired_interval([r for r in rows if r["family"] == f], a, b) for f in M10C_FAMILIES}
    return {"mean": mean, "ci95": [low, high],
            "by_family": {f: {"mean": m, "ci95": [lo, hi]} for f, (m, lo, hi) in families.items()}}


def summary(rows: list[dict]) -> dict:
    """R1 (each learner against TD3), R2 (the best arm against formula_est), then what is reported only."""
    means = {e: m10b.family_means(rows, e) for e in ARMS + BASELINES}
    r1 = {}
    for arm in algos.M14_ALGOS:
        r1[arm] = comparison(rows, arm, "td3")
        r1[arm]["reading"] = versus_td3(*r1[arm]["ci95"])
    best = max(ARMS, key=lambda a: means[a]["all"])  # TD3 included: if it stays best, R2 repeats M10c' on dev
    r2 = {"arm": best, **comparison(rows, best, "formula_est")}
    r2["reading"] = reading(*r2["ci95"])  # M10c''s words: RL superior / formula better / equivalent / inconclusive
    return {"r1_vs_td3": r1, "r2_best_vs_formula_est": r2, "means": means,
            "intents": len({(r["instance"], r["intent"]) for r in rows if r["accepted"]})}


def dev() -> dict:
    """Play and score the 160 dev instances; the expectation of nothing, the report of M14."""
    if not POLICIES.exists():
        raise SystemExit("run --choose first")
    policies = json.loads(POLICIES.read_text())
    instances = dev_instances(M10C_FAMILIES)
    jobs = [(i, e, None) for i in instances for e in BASELINES] + \
           [(i, arm, policies[arm]["file"]) for i in instances for arm in ARMS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for n, work in enumerate(pool.map(play, jobs, chunksize=4), 1):
            if n % 100 == 0 or n == len(jobs):
                print(f"[{n}/{len(jobs)}] {work}", flush=True)
    rows = score(instances)
    out = {**summary(rows), "policies": {a: policies[a]["file"] for a in ARMS}}
    m10b.write_rows(DATA / "M14-dev-runs.csv", rows)
    (DATA / "M14-dev.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--choose-configs", action="store_true")
    group.add_argument("--choose", action="store_true")
    group.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    if args.choose_configs:
        result = choose_configs()
    elif args.choose:
        result = choose()
    else:
        result = dev()
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
