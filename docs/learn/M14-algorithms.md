# M14: other RL learners against TD3 on the M10c′ recipe (dev only)

## 1. What we built

M10c′ found "formula better" on the m10 cell with a TD3 policy, and TD3 was only ever chosen because the proposal named DDPG and TD3 was its planned fallback. M14 asks whether that result is TD3's fault. Four other learners were trained on exactly the M10c′ recipe: SAC, TQC, CrossQ (off-policy, with the same objective-relabeling buffer) and PPO (on-policy, without it). Each learner got 2 or 3 configs on 3 tune seeds, the best config by validation went to a 5-seed confirm round beside TD3, and one policy per learner played the 160 m10c dev instances. The protocol was committed before any training (DECISIONS, 2026-12-01). **Result, dev only:**
- SAC is "better" than TD3 by +0.022 [0.006, 0.038], a gain inside the ±0.05 equivalence margin.
- TQC and CrossQ are "equivalent" to TD3.
- PPO is "worse", −0.079.
- The best learner (SAC) still loses to `formula_est`, −0.026 [−0.043, −0.009], "formula better".

So M10c′'s conclusion does not depend on TD3.

## 2. Where it sits in the architecture

M14 changes only the inside of the **RL xApp box** of figure 2: the learning algorithm that turns the goal-conditioned observation into a PRB split. Everything around it is unchanged: the same 34 inputs, the same verifier in front, the same apply step, the same `SlicePolicy` interface the runner calls. The upper layers (LangGraph, gateway, Hermes) never see which learner sits there. This is also the box where the proposal said "DDPG" without comparing alternatives, which M14 now does on the simulator.

## 3. How it works

The learners in one paragraph each, for someone who knows TD3:
- **TD3**: deterministic actor, twin critics (the min of two Q estimates), delayed actor updates, target smoothing. Explores with noise added to the action (OU noise in the m10c recipe).
- **SAC**: the actor outputs a Gaussian squashed by tanh, and the objective adds an entropy bonus whose weight is tuned automatically toward a target entropy. It explores by itself, so no action noise. Twin critics like TD3. Served deterministically = the mean action.
- **TQC**: SAC whose critics predict 25 quantiles of the return instead of its mean; the highest quantiles are dropped (2 per critic) before averaging. Over-estimation is cut more finely than TD3's min of two.
- **CrossQ**: SAC without target networks. Batch renormalisation in the critic keeps learning stable without them. Fewer moving parts and usually more sample-efficient per step, but each step costs more.
- **PPO**: on-policy. It collects a rollout of its own steps (2048 or 4096), takes a few epochs of clipped gradient steps on it, then throws it away. A replay buffer is never kept, so the objective relabeling of [rl/relabel.py](../../rl/relabel.py) cannot be used. It gets 2M steps, 5× the others.

The code path:

1. **One table of learners and configs** ([rl/algos.py:32](../../rl/algos.py#L32)). `CLASSES` maps a name to its SB3 / sb3-contrib class. `CONFIGS` ([rl/algos.py:59](../../rl/algos.py#L59)) holds `td3` and the 9 tune configs, each stating only what it changes on top of the shared M10c′ values (buffer 200k, relabel 0.8, batch 256, learning starts 5000, tau 0.005, [256, 256], lr 1e-3, gamma 0.98).
2. **Building the model** ([`make_model`, rl/train.py:89](../../rl/train.py#L89)).
   - PPO goes to [`make_ppo`](../../rl/train.py#L155), which refuses relabeling and a [0, 1] action space.
   - The others share one dict of values. Action noise is added only for TD3/DDPG ([rl/train.py:130](../../rl/train.py#L130)). CrossQ drops `tau`, because it has no target network.
   - A config's `net_arch` goes into `policy_kwargs`.
3. **PPO's action space** ([rl/train.py:315](../../rl/train.py#L315)). PPO's Gaussian is centred on 0. In [0, 1] it was clipped to 0 for two of the three slices at the start. The env is wrapped in `RescaleAction` to [−1, 1]. [`SlicePolicy.raw_action`](../../rl/policy.py#L71) maps an action back to [0, 1] when the model's space is not [0, 1]. Earlier models are served exactly as before.
4. **Loading by file name** ([rl/policy.py:52](../../rl/policy.py#L52)). `algos.algo_of_file` reads the learner from the start of the file name (`tqc_m10c_b_seed91_best.zip` → TQC). The longest prefix wins, and a name with no prefix is DDPG, as before M14.
5. **Validation checkpoints** (`ValidationCheckpoint`, [rl/train.py:168](../../rl/train.py#L168)).
   - The schedule is M10c′'s: every 25k steps from 50k; for PPO, every 100k from 200k.
   - A check may be kept if it beats the equal split (T2) and T1a ≥ 0.90. T1b and then reward rank the kept checks ([`checkpoint_reward`, rl/sweep.py:141](../../rl/sweep.py#L141)).
   - For PPO, the action spread is read from its rollout buffer ([rl/train.py:225](../../rl/train.py#L225)).
6. **The rounds** ([rl/sweep.py:184](../../rl/sweep.py#L184)).
   - `m14-tune` runs 9 configs × seeds 80-82; `m14-confirm` runs TD3 + the 4 chosen configs × seeds 90-94. Neither seed set was ever used before.
   - Both rounds run 15 at a time, the longest runs first ([`longest_first`](../../rl/sweep.py#L87)).
7. **The config choice** ([`choose_configs`, eval/m14.py:64](../../eval/m14.py#L64)).
   - A seed's score is its best validation reward among checks that pass T2 ([`seed_score`](../../eval/m14.py#L44)).
   - A config's score is the median over its 3 seeds. A seed that never passed T2 counts as the lowest score.
   - Per learner, the highest median wins. The result was committed (026d267) before the confirm round.
8. **The policy choice** ([`choose`, eval/m14.py:80](../../eval/m14.py#L80)). Per arm, the median seed by its kept checkpoint's reward (`median_seeds`, as M10c′). If that seed kept none, its final model is used (M10c′'s registered fallback).
9. **Dev and the readings** ([`dev`, eval/m14.py:169](../../eval/m14.py#L169)).
   - The 160 dev instances (F1, F2, F3, F5) are played by static, formula_est and the five arms in scripted mode. Each arm is `m10_rl` on its own file, in its own study `dev_<arm>`.
   - R1 compares each learner with TD3 ([`versus_td3`](../../eval/m14.py#L136)): better / worse / equivalent (±0.05) / inconclusive, in that order. R2 compares the arm with the highest dev mean with formula_est, using M10c′'s readings.
   - Both use M10b's cluster bootstrap by instance.

```mermaid
flowchart LR
    R["rules in DECISIONS<br/>9386302"] --> T["tune: 9 configs x seeds 80-82<br/>validation only"]
    T --> C["one config per learner<br/>026d267"]
    C --> F["confirm: TD3 + 4 configs<br/>x seeds 90-94"]
    F --> P["median seed per arm<br/>(fallback: final model)"]
    P --> D["dev: 160 instances x 7 executors"]
    D --> R1["R1: learner vs TD3"]
    D --> R2["R2: best arm vs formula_est"]
```

## 4. How to run it and check it

Tests (no training, ~1 min):
```bash
uv run pytest -q tests/test_m14.py
```
17 tests, the main ones:
- Each learner trains ~300 steps, saves, and is served by `SlicePolicy` with valid shares.
- The off-policy learners sample the relabeling buffer.
- PPO refuses relabeling.
- A [−1, 1] action is served in [0, 1].
- The earlier rounds' command lines are unchanged.
- The M14 seeds were never used before.
- The config scoring and the R1 readings are checked.

The runs (Souhail ran the long ones):
```bash
uv run python -m rl.sweep m14-tune           # 27 runs, ~7 h at 15 in parallel (2026-12-01 20:00 → 02:55)
uv run python -m eval.m14 --choose-configs   # writes docs/learn/data/M14-configs.json, seconds
uv run python -m rl.sweep m14-confirm        # 25 runs, ~4 h 40 (2026-12-02 12:37 → 17:18)
uv run python -m eval.m14 --choose           # writes docs/learn/data/M14-policies.json
uv run python -m eval.m14 --dev              # 1120 runs, ~7 min; M14-dev.json and M14-dev-runs.csv
uv run python -m eval.plot_m14               # the two figures below
```

Time per run in the confirm round (seed 90, 15 runs side by side at 2 threads each):

| Learner | Minutes |
|---|---|
| PPO | 44 |
| TD3 | 96 |
| SAC | 148 |
| CrossQ | 222 |
| TQC | 279 |

**Check that nothing else moved.** In M14's dev run, static (0.601) and formula_est (0.826) give exactly M10c′'s dev numbers ([M14-dev.json](data/M14-dev.json), [M10c-dev.json](data/M10c-dev.json)). Before training, M10c′'s TD3 file was replayed through the new loading path and gave byte-identical `kpi.csv` on 8 of 8 dev runs (DECISIONS).

**The tune round** ([M14-configs.json](data/M14-configs.json), median validation reward over seeds 80-82):

| Learner | a | b | c | Chosen |
|---|---|---|---|---|
| SAC | 0.112 | 0.117 | 0.111 | sac_b (lr 3e-4) |
| TQC | 0.129 | 0.140 | — | tqc_b (lr 3e-4) |
| CrossQ | 0.067 | 0.079 | — | crossq_b (critic [256, 256]) |
| PPO | 0.072 | 0.098 | — | ppo_b (n_steps 4096, ent_coef 0.01) |

**The served policies** ([M14-policies.json](data/M14-policies.json)):

| Arm | Seeds that kept a checkpoint | Served |
|---|---|---|
| TD3 | 1 of 5 | seed 93, final model |
| SAC | 1 of 5 | seed 92, final model |
| TQC | 3 of 5 | seed 91, best checkpoint |
| CrossQ | 0 of 5 | seed 92, final model |
| PPO | 0 of 5 | seed 92, final model |

![M14 training](img/M14-training.png)

**How to read it.**
- The panels share one y axis. Each line is a confirm seed; the served one is in colour. The dashed line is the equal split. A black dot is a check that met T2 and T1a ≥ 0.90, so it may be kept.
- **TQC sits highest and flattest**, and is the only learner where most seeds meet the rule.
- **SAC is close to TD3.**
- **CrossQ is lower.**
- **PPO swings below the equal split** several times (seed 92 at 1.7M steps): on-policy learning without relabeling is unstable on this task.

![M14 dev](img/M14-dev.png)

**How to read it.**
- **(a) R1**, each learner minus TD3, pooled and per family, with 95 % intervals; the grey band is ±0.05.
  - SAC's pooled interval [0.006, 0.038] lies above 0, so the registered order reads "better". The same interval also lies inside ±0.05.
  - TQC [−0.001, 0.033] and CrossQ [−0.009, 0.024] are "equivalent". PPO [−0.110, −0.050] is "worse".
  - Per family, the off-policy learners gain on F1 and F3 (SAC +0.055 and +0.045; CrossQ +0.066 on F3) and lose on F2, the new-goal family (SAC −0.033, TQC −0.067). PPO collapses on F2 (−0.256).
- **(b)** Mean intent met per executor, pooled (filled) and on F3 alone (hollow).
  - Every learner is between 0.70 (PPO) and 0.80 (SAC) pooled, below formula_est's 0.83.
  - On F3 the learners reach 0.64-0.72 against formula_est's 0.86. The best arm still loses F3 by −0.163 [−0.183, −0.144] (R2 by family).

## 5. Choices and simplifications

- **Dev only, exploratory** (Souhail's choice). Rejected: a fresh held-out test split from the start. A held-out run costs a split and is only worth it if a learner looks better than TD3 *and* than the formula. The rule written beforehand was: propose M14b only in that case. It did not happen: SAC beat TD3 but R2 reads "formula better". So no M14b.
- **The fixed hyperparameters are the M10c′ recipe, and only the learner changes.** Rejected: tuning each learner freely. That would mix two questions (the learner, the tuning effort), and TD3 itself was never tuned beyond its recipe. The cost is that every learner runs at settings chosen for TD3. The small tune budget (2-3 configs) only shows the most sensitive knob (lr, entropy target, critic size).
- **PPO without relabeling, with 5× the steps.** Rejected: dropping PPO. Without relabeling it sees each objective only as often as it is sampled, which is why it was expected to be weaker. It is included to show what on-policy costs here, and it was indeed the weakest.
- **CrossQ's critic at [512, 512] for crossq_a, not the library's [1024, 1024]** (Souhail, 2026-12-01). The default ran at ~12 steps/s under load, ~9.5 h per run. crossq_b ([256, 256]) won the tune round anyway.
- **One policy per arm, by the median-seed rule.** Rejected: averaging all 5 seeds per arm on dev (5× the runs, and not what M10c′ did).
  - The bootstrap intervals are over instances only, for that one network. They do not include seed-to-seed variation.
  - That variation is about the size of SAC's gain: M10c′'s TD3 (seed 72, final model) scored 0.766 on the same dev set ([M10c-dev.json](data/M10c-dev.json)); M14's TD3 (seed 93, final model) scored 0.779; SAC's gain over TD3 is +0.022.
  - Four arms serve a final model. When four seeds kept no checkpoint, the "median" among them is set by seed order, not by quality. This is the registered rule, applied as written.
- **Five arms on one dev set, no multiplicity correction.** With four R1 comparisons, SAC's lower bound of 0.006 would not survive a Bonferroni-style correction. It is reported as an indication, as registered.
- **A real system** would tune each learner with its own budget and keep several seeds in production (an ensemble or a canary). Above all, it would test on the target radio, not only on the simulator. M14 runs only on the simulator.

## 6. What it means for the project

- M10c′'s "formula better" does not depend on TD3: four other learners, one tuned config each, do no better than the formula, and the best (SAC) is "formula better" by −0.026.
- The learner matters a little: SAC/TQC/CrossQ are at least as good as TD3. They gain on the fast-changing families (F1, F3) and lose on the new-goal family (F2).
- The gap to the formula on F3 shrinks from −0.208 (TD3 here: 0.651 vs 0.859) to −0.163 (SAC), but stays large.
- The served policy stays M10c′'s TD3. Nothing is registered or promoted (DECISIONS).
- If the RL executor is ever revisited, start from TQC: it is the most stable in validation, and the only learner whose served policy is a kept checkpoint. Its training is slower (~4.5 h per run here).

## 7. Questions to check understanding

1. **Why can SAC, TQC and CrossQ use the objective-relabeling buffer but PPO cannot?**
   Relabeling rewrites stored transitions with a different objective and recomputes their reward. That needs a learner that trains from old transitions (off-policy). PPO's update assumes the data came from the current policy, and it discards each rollout after a few epochs.
2. **Why is PPO trained in [−1, 1] and how is that served?**
   Its Gaussian policy starts centred on 0. In [0, 1], its first mean action was clipped to 0 for two of the three slices ([0.019, 0, 0]). With `RescaleAction` to [−1, 1] the centre maps to the middle of the range. `SlicePolicy.raw_action` maps the model's action back to [0, 1] when its space is not [0, 1].
3. **SAC's R1 interval is [0.006, 0.038]. Why is it "better" and not "equivalent", and why is that not a strong claim?**
   The registered order tests "better" (lower bound > 0) before "equivalent" (inside ±0.05), and it is both. The gain is smaller than the margin, it is one network per arm, and it is about the size of the gap between two TD3 seeds (0.779 vs 0.766). With four comparisons and no correction it is an indication only.
4. **Why does no M14b follow?**
   The rule fixed beforehand needs a learner "better" than TD3 *and* not "formula better" in R2. R2 compared SAC with formula_est and read "formula better" (−0.026 [−0.043, −0.009]), so the condition fails.
5. **How was the config of each learner chosen, and why could the dev result not influence it?**
   By the median over seeds 80-82 of each seed's best validation reward among checks beating the equal split, on `m10c_validation`. The choice was committed (026d267) before the confirm round. The dev instances were played only after the policies were chosen.
