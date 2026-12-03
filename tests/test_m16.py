"""M16: SAC and TQC on the champion's line (M09h's v9_noswitch recipe), and the promotion path they take.

What these tests hold: the M16 seeds and the held-out split m16_test are fresh; m16_test is played as M09h's m10_test
(the m09 cell, 28 values), runs only with --final and never twice, and the promotion gate accepts it; the M16
command lines train on v9_noswitch with the learner's config and name the files so the goal test sees one recipe per
learner; M14's rounds keep their names and configs; a learner trained this way is served with 28 inputs and
registered with profile m09; and the RL xApp image installs every third-party package the runner imports at startup
(it lacked sb3-contrib after M14).
"""

import ast
import json
import sys
from pathlib import Path

import pytest

from eval import spent
from mlops import registry
from rl import algos, goal_test, sweep
from rl.policy import SlicePolicy
from rl.train import train
from sim.env import OBS_SIZE_WITH_APPLIED

# ---------------------------------------------------------------- seeds and the held-out split


def test_the_m16_seeds_were_never_used_for_training() -> None:
    used = set(sweep.DEV_SEEDS + sweep.CONFIRM_SEEDS + sweep.M09C_DEV_SEEDS + sweep.M09C_CONFIRM_SEEDS
               + sweep.M09H_DEV_SEEDS + sweep.M09H_CONFIRM_SEEDS + sweep.M10C_SEEDS + sweep.M14_TUNE_SEEDS
               + sweep.M14_CONFIRM_SEEDS + tuple(range(20, 25)))
    assert len(sweep.M16_SEEDS) == 5 and not used & set(sweep.M16_SEEDS)


def seeds_of(split: str) -> set[int]:
    """Every seed a calibrated-cell split draws from (goal_test.m09_case_set): scenarios, objectives, reward episodes."""
    cases = goal_test.m09_case_set(split)
    base = goal_test.M09_SEEDS[split]
    return (set(range(base, base + goal_test.M09_SCENARIOS)) | set(range(base + 100, base + 100 + goal_test.M09_OBJECTIVES))
            | set(cases.reward_seeds))


def test_m16_test_is_fresh_and_built_as_m10_test() -> None:
    mine = seeds_of("m16_test")
    for other in goal_test.M09_SEEDS:
        if other != "m16_test":
            assert not mine & seeds_of(other), other
    assert goal_test.setting_of("m16_test") == goal_test.setting_of("m10_test")  # m09 cell, 28 values, filter 0.10
    assert goal_test.setting_of("m16_test").env["applied_split"] is True
    assert "m16_test" in goal_test.FINAL_SPLITS and "m16_test" in registry.CALIBRATED_TEST_SPLITS
    assert goal_test.result_dir_of("m16_test", 0.05) == Path("runs/m16")


def test_m16_test_needs_final_and_is_never_played_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(goal_test, "M16_RESULT_DIR", tmp_path / "runs")
    with pytest.raises(SystemExit, match="--final"):
        goal_test.run_split("m16_test", [], final=False, min_share=0.05)
    register = tmp_path / "spent.json"
    monkeypatch.setattr(spent, "SPENT_FILE", register)
    spent.mark_spent("goal_test/m16_test", tmp_path / "runs" / "test_result.json", path=register)
    with pytest.raises(SystemExit, match="spent"):
        goal_test.run_split("m16_test", [], final=True, min_share=0.05)


# ---------------------------------------------------------------- the round


def test_m16_commands_train_v9_noswitch_with_the_learners_config() -> None:
    for config, algo in (("sac_m16", "sac"), ("tqc_m16", "tqc")):
        cmd = sweep.command(config, 100, "m16")
        assert cmd[cmd.index("--config") + 1] == config and cmd[cmd.index("--m09") + 1] == "v9_noswitch"
        assert cmd[cmd.index("--relabel") + 1] == "0.8" and cmd[cmd.index("--min-share") + 1] == "0.05"
        assert cmd[cmd.index("--timesteps") + 1] == "400000" and "--algo" not in cmd
        name = sweep.run_name(config, 100)
        assert name == f"{algo}_v9_noswitch_seed100"
        assert goal_test.recipe_of(f"{name}_best") == f"{algo}_v9_noswitch"  # one recipe per learner: every seed must pass
        assert algos.CONFIGS[config].kwargs == algos.CONFIGS[f"{algo}_b"].kwargs  # M14's chosen setting


def test_m14_keeps_its_configs_and_names() -> None:
    assert len(algos.TUNE_CONFIGS) == 9 and not set(algos.M16_CONFIGS) & set(algos.TUNE_CONFIGS)
    assert sweep.run_name("sac_b", 90) == "sac_m10c_b_seed90" and sweep.run_name("td3", 90) == "td3_m10c_seed90"
    cmd = sweep.command("tqc_b", 90, "m14/confirm")
    assert cmd[cmd.index("--m09") + 1] == "m10c" and cmd[cmd.index("--tag") + 1] == "_m10c_b"


@pytest.mark.parametrize("config", ["sac_m16", "tqc_m16"])
def test_a_learner_on_v9_noswitch_is_served_with_28_inputs_and_registered_as_m09(config: str, tmp_path: Path) -> None:
    path = train(seed=0, timesteps=150, threads=1, relabel=0.8, surge_max=5.0, load_scale=1.2, min_share=0.05,
                 m09_recipe="v9_noswitch", config=config, tag=sweep.config_tag(config), group=str(tmp_path),
                 track=False)
    assert path.name == f"{algos.CONFIGS[config].algo}_v9_noswitch_seed0.zip"
    policy = SlicePolicy.load(path)
    assert policy.n_inputs == OBS_SIZE_WITH_APPLIED
    settings = json.loads(path.with_suffix(".json").read_text())
    assert settings["action_noise"] is None  # the recipe's OU noise is TD3's; entropy learners explore by themselves
    assert registry.trained_setting(path, "profile") == registry.M09_PROFILE  # gate check: the M09c setting
    assert registry.trained_min_share(path) == str(registry.MIN_SLICE_SHARE)  # gate check 0: the deployed floor


# ---------------------------------------------------------------- the RL xApp image


IMAGE_PACKAGES = ("rl", "sim", "store", "backends", "verifier", "xapps")  # what xapps/rl/build.sh copies
DISTRIBUTION = {"sb3_contrib": "sb3-contrib", "stable_baselines3": "stable-baselines3"}


def startup_imports(module: str, seen: set[str]) -> set[str]:
    """Top-level names imported when `module` is imported, following the project's own modules (imports inside
    functions or try blocks are left out: the runner imports MLflow lazily and falls back without it)."""
    if module in seen:
        return set()
    seen.add(module)
    path = Path(*module.split("."))
    source = path.with_suffix(".py") if path.with_suffix(".py").exists() else path / "__init__.py"
    found: set[str] = set()
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            # `from rl import algos` imports the module rl.algos: follow it, not only the package rl
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names
                                     if Path(*node.module.split("."), f"{a.name}.py").exists()]
        else:
            names = []
        for name in names:
            found.add(name.split(".")[0])
            module_file = Path(*name.split(".")).with_suffix(".py")
            if module_file.exists() or (Path(*name.split(".")) / "__init__.py").exists():
                found |= startup_imports(name, seen)
    return found


def test_the_rl_xapp_image_installs_what_the_runner_imports() -> None:
    lines = Path("xapps/rl/requirements.txt").read_text().splitlines()
    installed = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    imported = startup_imports("rl.runner", set()) | startup_imports("xapps.kpm_monitor", set())
    local = {name for name in imported if Path(name).is_dir() or Path(f"{name}.py").exists()}
    assert local <= set(IMAGE_PACKAGES), f"the image lacks the project packages {local - set(IMAGE_PACKAGES)}"
    third_party = imported - local - set(sys.stdlib_module_names) - {"__future__"}
    missing = {DISTRIBUTION.get(name, name) for name in third_party} - installed
    assert not missing, f"xapps/rl/requirements.txt lacks {missing}"
