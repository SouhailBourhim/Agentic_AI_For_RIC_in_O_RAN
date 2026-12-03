"""M14: the learners compared with TD3, and the few configurations each one is tried with.

Why this file exists. Up to M10c', every policy was TD3 (DDPG before it), the algorithm the proposal named.
M10c' found "formula better" on the m10 cell, and the question it leaves is whether that is TD3's fault.
M14 trains four other learners on exactly the M10c' recipe (rl/m09.py, RECIPES["m10c"]); only the learner
and its own hyperparameters change. The protocol is in docs/DECISIONS.md (M14 pre-registration).

The learners, in one line each (docs/learn/M14-algorithms.md explains them):
- SAC: off-policy actor-critic like TD3, but the actor is a Gaussian squashed by tanh and the objective adds an
  entropy bonus, so it explores by itself (no action noise). Twin critics, like TD3.
- TQC (sb3-contrib): SAC whose critics predict 25 quantiles of the return instead of its mean, and drop the highest
  ones to fight over-estimation more finely than TD3's min of two.
- CrossQ (sb3-contrib): SAC without target networks; batch renormalisation in the critic keeps it stable. Fewer
  moving parts, usually more sample-efficient.
- PPO: on-policy. It learns from the last batch of its own steps and then throws them away, so the
  objective-relabeling buffer (rl/relabel.py) cannot be used. It needs more environment steps; it gets 5x TD3's.

What every off-policy learner shares with TD3's M10c' recipe (rl/train.py HYPERPARAMETERS): the buffer (200k,
relabeling 0.8), batch 256, learning starts 5000, one gradient step per env step, tau 0.005, [256, 256] networks,
learning rate 1e-3, gamma from the recipe (0.98). A config only states what it changes on top of that.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sb3_contrib import TQC, CrossQ
from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm

# The model file's name starts with the algorithm (td3_m10c_seed72.zip), which is how SlicePolicy.load knows the class.
CLASSES: dict[str, type[BaseAlgorithm]] = {"ddpg": DDPG, "td3": TD3, "sac": SAC, "tqc": TQC, "crossq": CrossQ,
                                           "ppo": PPO}
ACTION_NOISE = ("ddpg", "td3")  # deterministic actors: exploration is noise added to the action
ENTROPY = ("sac", "tqc", "crossq")  # stochastic actors: exploration comes from the entropy bonus
OFF_POLICY = ACTION_NOISE + ENTROPY  # these keep a replay buffer, so they can use objective relabeling
ON_POLICY = ("ppo",)

OFF_POLICY_TIMESTEPS = 400_000  # as TD3 in M09h and M10c'
PPO_TIMESTEPS = 2_000_000  # on-policy uses each step once: 5x the steps (DECISIONS M14)


@dataclass(frozen=True)
class Config:
    """One learner with its settings. `kwargs` override the shared hyperparameters (off-policy) or PPO's defaults."""

    algo: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    timesteps: int = OFF_POLICY_TIMESTEPS
    val_every: int = 25_000
    val_start: int = 50_000
    recipe: str = "m10c"  # the rl/m09.py recipe it trains on: M10c' for M14, M09h's v9_noswitch for M16


# PPO's settings that are not SB3's defaults: gamma comes from the recipe, as for every learner; the network is the
# same size as TD3's (SB3's PPO default is [64, 64]).
PPO_COMMON: dict[str, Any] = {"n_steps": 2048, "batch_size": 64, "n_epochs": 10, "learning_rate": 3e-4,
                              "clip_range": 0.2, "gae_lambda": 0.95, "ent_coef": 0.0}

CONFIGS: dict[str, Config] = {
    # TD3's M10c' recipe, unchanged: the reference arm of the confirm round.
    "td3": Config("td3"),
    # SAC: the shared values, then SB3's own learning rate, then a lower entropy target (default is -3, one per action).
    "sac_a": Config("sac"),
    "sac_b": Config("sac", {"learning_rate": 3e-4}),
    "sac_c": Config("sac", {"target_entropy": -6.0}),
    # TQC: SB3-contrib's quantile settings (25 quantiles, 2 critics, drop 2 per critic); the two learning rates.
    "tqc_a": Config("tqc"),
    "tqc_b": Config("tqc", {"learning_rate": 3e-4}),
    # CrossQ: no target network (tau unused); its policy_delay 3; a wide critic, then TD3's size. The library's default
    # critic is [1024, 1024]: 12 steps/s under load here, ~9.5 h per run, so [512, 512] (Souhail, 2026-12-01).
    "crossq_a": Config("crossq", {"net_arch": {"pi": [256, 256], "qf": [512, 512]}}),
    "crossq_b": Config("crossq", {"net_arch": [256, 256]}),
    # PPO: SB3's defaults, then longer rollouts with an entropy bonus. Validation is costlier per step saved, so rarer.
    "ppo_a": Config("ppo", {}, PPO_TIMESTEPS, 100_000, 200_000),
    "ppo_b": Config("ppo", {"n_steps": 4096, "ent_coef": 0.01}, PPO_TIMESTEPS, 100_000, 200_000),
    # M16: the setting M14 chose for SAC and TQC (sac_b, tqc_b), on the champion's line: M09h's v9_noswitch recipe on
    # the calibrated m09 cell, the one the promotion gate accepts. Only the learner differs from M09h's TD3.
    "sac_m16": Config("sac", {"learning_rate": 3e-4}, recipe="v9_noswitch"),
    "tqc_m16": Config("tqc", {"learning_rate": 3e-4}, recipe="v9_noswitch"),
}
TUNE_CONFIGS = tuple(name for name, c in CONFIGS.items() if name != "td3" and c.recipe == "m10c")  # M14's 9 configs
M16_CONFIGS = ("sac_m16", "tqc_m16")

# Minutes of training per run, measured on 2026-12-01 with 10 runs side by side at 2 threads each (validation adds
# ~4 s per check). Only used to start the longest runs first (rl.sweep.longest_first) and to tell how long a round takes.
PROBE_MINUTES: dict[str, float] = {"td3": 80, "sac_a": 122, "sac_b": 115, "sac_c": 115, "tqc_a": 233, "tqc_b": 223,
                                   "crossq_a": 290, "crossq_b": 180, "ppo_a": 47, "ppo_b": 48,
                                   "sac_m16": 115, "tqc_m16": 223}  # M16: as sac_b and tqc_b
M14_ALGOS = ("sac", "tqc", "crossq", "ppo")


def configs_of(algo: str) -> tuple[str, ...]:
    """The tune-round configs of one learner, in their order."""
    return tuple(name for name in TUNE_CONFIGS if CONFIGS[name].algo == algo)


def algo_of_file(path: str | Path) -> str:
    """The learner that saved a model file, read from the start of its name (td3v2_seed0.zip is TD3). A name that
    starts with none of them is DDPG, as SlicePolicy.load read it before M14. The longest matching prefix wins."""
    name = Path(path).name
    matches = [algo for algo in CLASSES if name.startswith(algo)]
    return max(matches, key=len) if matches else "ddpg"
