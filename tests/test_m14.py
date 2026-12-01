"""M14: the other learners (SAC, TQC, CrossQ, PPO) on the M10c' recipe, and the dev-only comparison's rules.

What these tests hold: every config builds and learns on the m10c env, and the file it saves is served by SlicePolicy
like a TD3 file (right class from the name, shares in [0, 1] that sum to 1); PPO acts in [-1, 1] and is mapped back,
and cannot be given objective relabeling; earlier rounds' command lines do not change; the config and seed rules of
eval.m14 do what DECISIONS says on small synthetic histories.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from gymnasium import spaces
from gymnasium.wrappers import RescaleAction

from eval import m14
from rl import algos, m09, sweep
from rl.policy import SlicePolicy
from rl.relabel import RelabelReplayBuffer
from rl.train import ValidationCheckpoint, make_model, train
from sim.env import OBS_SIZE_WITH_EFFICIENCY, SlicingEnv


def m10c_env() -> SlicingEnv:
    """The M10c' training env, as rl.train builds it for --m09 m10c."""
    r = m09.RECIPES["m10c"]
    return SlicingEnv(episode_steps=m09.EPISODE_STEPS, action_filter_alpha=r["alpha"], min_share=0.05, load_scale=1.2,
                      surge_range=(1.5, 5.0), reward_version=r["reward"],
                      **m09.training_options("m10", "on", True, 0.0, True))


def build(config: str):
    """A config's model on the m10c env, as rl.train builds it (PPO in [-1, 1], without relabeling)."""
    env = m10c_env()
    on_policy = algos.CONFIGS[config].algo in algos.ON_POLICY
    if on_policy:
        env = RescaleAction(env, np.float32(-1.0), np.float32(1.0))
    model = make_model(env, seed=0, relabel=0.0 if on_policy else 0.8, reward_version=m09.RECIPES["m10c"]["reward"],
                       noise="ou", gamma=m09.option("m10c", "gamma"), config=config)
    if not on_policy:
        model.learning_starts = 100
    return model


# ---------------------------------------------------------------- building, learning, serving


@pytest.mark.parametrize("config", ["sac_c", "tqc_a", "crossq_a", "ppo_b"])
def test_each_learner_learns_and_its_file_is_served_like_td3s(config: str, tmp_path: Path) -> None:
    model = build(config)
    model.learn(total_timesteps=300)
    path = tmp_path / f"{sweep.run_name(config, 80)}.zip"
    model.save(path)
    policy = SlicePolicy.load(path)
    assert type(policy.model).__name__ == type(model).__name__  # the class read back from the file's name
    assert policy.n_inputs == OBS_SIZE_WITH_EFFICIENCY
    obs, _ = m10c_env().reset(seed=4)
    raw = policy.raw_action(obs)
    assert raw.shape == (3,) and np.all(raw >= 0.0) and np.all(raw <= 1.0)
    assert policy.raw_action(obs) == pytest.approx(raw)  # deterministic when served
    assert policy.action(obs).sum() == pytest.approx(1.0)


def test_the_off_policy_learners_take_the_relabeling_buffer_and_the_shared_values() -> None:
    for config in ("sac_a", "tqc_b", "crossq_b"):
        model = build(config)
        assert isinstance(model.replay_buffer, RelabelReplayBuffer)
        assert model.replay_buffer.relabel_fraction == 0.8
        assert (model.batch_size, model.buffer_size, model.gamma) == (256, 200_000, m09.option("m10c", "gamma"))
        assert model.action_noise is None  # the entropy bonus explores, not added noise
    assert build("sac_b").learning_rate == 3e-4 and build("sac_a").learning_rate == 1e-3
    assert build("sac_c").target_entropy == -6.0
    assert build("crossq_a").policy.net_arch["qf"] == [512, 512]  # the [1024, 1024] default was too slow (DECISIONS)


def test_the_td3_config_is_the_m10c_recipe_with_its_ou_noise() -> None:
    model = build("td3")
    assert type(model).__name__ == "TD3" and type(model.action_noise).__name__ == "OrnsteinUhlenbeckActionNoise"
    assert model.learning_rate == 1e-3 and model.tau == 0.005


def test_ppo_refuses_relabeling_and_a_zero_to_one_action_space() -> None:
    with pytest.raises(ValueError, match="on-policy"):
        make_model(RescaleAction(m10c_env(), np.float32(-1.0), np.float32(1.0)), seed=0, relabel=0.8, config="ppo_a")
    with pytest.raises(ValueError, match="-1, 1"):
        make_model(m10c_env(), seed=0, config="ppo_a")
    model = build("ppo_b")
    assert (model.n_steps, model.ent_coef, model.batch_size) == (4096, 0.01, 64)


def test_an_action_in_minus_one_to_one_is_served_in_zero_to_one() -> None:
    class Stub:
        action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE_WITH_EFFICIENCY,), np.float32)

        def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
            return np.array([-1.0, 0.0, 1.0], dtype=np.float32), None

    raw = SlicePolicy(Stub(), alpha=1.0).raw_action(np.zeros(OBS_SIZE_WITH_EFFICIENCY))
    assert raw == pytest.approx([0.0, 0.5, 1.0])


def test_the_checkpoint_reads_ppos_rollout_buffer_for_the_spread(tmp_path: Path) -> None:
    model = build("ppo_a")
    path = tmp_path / "ppo_m10c_a_seed0.zip"
    callback = ValidationCheckpoint(every=1000, path=path, start=1000, min_share=0.05, m09_recipe="m10c")
    model.learn(total_timesteps=400, callback=callback)  # PPO still collects one whole rollout: 2048 steps
    history = json.loads(path.with_name(f"{path.stem}_validation.json").read_text())
    assert [h["step"] for h in history] == [1000, 2000]
    assert all(h["t1a_required"] and h["action_spread"] >= 0 for h in history)


def test_train_names_the_file_by_its_learner_and_records_the_config(tmp_path: Path) -> None:
    path = train(seed=0, timesteps=150, threads=1, relabel=0.8, surge_max=5.0, load_scale=1.2, min_share=0.05,
                 m09_recipe="m10c", config="sac_b", tag="_m10c_b", group=str(tmp_path), track=False)
    assert path.name == "sac_m10c_b_seed0.zip" and SlicePolicy.load(path).model.__class__.__name__ == "SAC"
    settings = json.loads(path.with_suffix(".json").read_text())
    assert (settings["algo"], settings["config"], settings["config_kwargs"]) == ("sac", "sac_b", {"learning_rate": 3e-4})
    assert settings["action_noise"] is None


# ---------------------------------------------------------------- names and the sweep


def test_a_file_name_gives_its_learner_as_before_m14() -> None:
    assert algos.algo_of_file("models/m02/td3v2_seed0.zip") == "td3"
    assert algos.algo_of_file("ddpg_seed1.zip") == "ddpg"
    assert algos.algo_of_file("td3_noreward_floor_seed20_best.zip") == "td3"
    assert algos.algo_of_file("crossq_m10c_a_seed80.zip") == "crossq"
    assert algos.algo_of_file("ppo_m10c_b_seed91_best.zip") == "ppo"
    assert algos.algo_of_file("champion.zip") == "ddpg"  # as SlicePolicy.load read an unknown name before M14


def test_earlier_rounds_keep_their_command_lines() -> None:
    old = sweep.command("m10c", 70, "m10c")[1:]
    assert old == ["-m", "rl.train", "--algo", "td3", "--tag", "_m10c", "--seed", "70", "--timesteps", "400000",
                   "--threads", "2", "--val-every", "25000", "--group", "m10c", "--m09", "m10c", "--relabel", "0.8",
                   "--surge-max", "5.0", "--load-scale", "1.2", "--min-share", "0.05"]
    assert sweep.command("full", 10, "m02b/confirm")[1:6] == ["-m", "rl.train", "--algo", "td3", "--tag"]
    assert sweep.run_name("v9_noswitch", 51) == "td3_v9_noswitch_seed51"


def test_m14_commands_and_names() -> None:
    ppo = sweep.command("ppo_a", 80, "m14/tune")
    assert "--algo" not in ppo and ppo[ppo.index("--relabel") + 1] == "0.0"
    assert ppo[ppo.index("--timesteps") + 1] == "2000000" and ppo[ppo.index("--val-every") + 1] == "100000"
    sac = sweep.command("sac_c", 81, "m14/tune")
    assert sac[sac.index("--relabel") + 1] == "0.8" and sac[sac.index("--m09") + 1] == "m10c"
    assert sweep.run_name("sac_c", 81) == "sac_m10c_c_seed81"
    assert sweep.run_name("td3", 90) == "td3_m10c_seed90"  # the same name as M10c''s TD3, in models/m14/confirm
    assert set(algos.PROBE_MINUTES) == set(algos.CONFIGS)
    order = [c for c, _ in sweep.longest_first([(c, 80) for c in algos.TUNE_CONFIGS])]
    assert order[0] == "crossq_a" and order[-1].startswith("ppo")
    assert sorted(algos.TUNE_CONFIGS) == sorted(order) and len(algos.TUNE_CONFIGS) == 9
    assert {algos.CONFIGS[c].algo for c in algos.TUNE_CONFIGS} == set(algos.M14_ALGOS)


def test_the_m14_seeds_were_never_used_for_training() -> None:
    used = set(sweep.DEV_SEEDS + sweep.CONFIRM_SEEDS + sweep.M09C_DEV_SEEDS + sweep.M09C_CONFIRM_SEEDS
               + sweep.M09H_DEV_SEEDS + sweep.M09H_CONFIRM_SEEDS + sweep.M10C_SEEDS + tuple(range(20, 25)))
    assert not used & set(sweep.M14_TUNE_SEEDS + sweep.M14_CONFIRM_SEEDS)
    assert not set(sweep.M14_TUNE_SEEDS) & set(sweep.M14_CONFIRM_SEEDS)


# ---------------------------------------------------------------- eval.m14's rules


def _history(folder: Path, config: str, seed: int, checks: list[tuple[bool, float, float]]) -> None:
    """A tune run's validation file: (t2_pass, reward, t1a) per check."""
    entries = [{"t2_pass": t2, "reward": reward, "t1a_share_positive": t1a, "t1a_pass": t1a >= 0.9,
                "t1b_captured": 0.5, "t1a_required": True} for t2, reward, t1a in checks]
    (folder / f"{sweep.run_name(config, seed)}_validation.json").write_text(json.dumps(entries))


def test_a_config_is_scored_by_the_median_seed_and_a_seed_that_never_beat_the_equal_split_counts_lowest(
        tmp_path: Path) -> None:
    for seed, checks in zip(sweep.M14_TUNE_SEEDS, ([(True, 0.10, 0.8), (True, 0.20, 0.7)],  # best passing: 0.20
                                                   [(False, 0.90, 0.9), (True, 0.05, 0.6)],  # 0.90 failed T2
                                                   [(False, 0.30, 0.9)])):  # never passed: lowest
        _history(tmp_path, "sac_a", seed, checks)
    assert m14.config_score("sac_a", tmp_path) == (0.05, 0.6)


def test_each_learner_gets_its_config_with_the_highest_median_reward(tmp_path: Path) -> None:
    for config in algos.TUNE_CONFIGS:
        reward = {"sac_b": 0.3, "tqc_a": 0.2, "crossq_b": 0.25, "ppo_a": 0.1}.get(config, 0.15)
        for seed in sweep.M14_TUNE_SEEDS:
            _history(tmp_path, config, seed, [(True, reward, 0.8)])
    result = m14.choose_configs(tmp_path, tmp_path / "configs.json")
    assert result["chosen"] == {"sac": "sac_b", "tqc": "tqc_a", "crossq": "crossq_b", "ppo": "ppo_b"}  # ppo_b 0.15


def test_r1_readings() -> None:
    assert m14.versus_td3(0.01, 0.08) == "better"
    assert m14.versus_td3(-0.08, -0.01) == "worse"
    assert m14.versus_td3(-0.03, 0.04) == "equivalent"
    assert m14.versus_td3(-0.06, 0.04) == "inconclusive"
