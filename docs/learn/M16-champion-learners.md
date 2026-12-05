# M16: TQC becomes the champion (v18), then holds on the real testbed

## 1. What we built

M14 compared learners on the m10 cell, dev only, and served nothing. M16 asks the serving question: can SAC or TQC
replace the champion v7 (TD3) through the promotion gate the project already has? Both were trained on the
champion line's latest gate-compatible recipe (M09h's `v9_noswitch`, 28 inputs), 5 fresh seeds each, scored once on
a fresh held-out split `m16_test`. The rules were committed before training (DECISIONS 2026-12-03, `228a60d`).
**TQC passed on all 5 seeds and SAC failed on 3.** TQC's policy picked by the deployment rule (seed 101) beat v7 on
the dev benchmark, 0.887 against 0.791 intent met, and `promote --auto` made it **champion v18**. A paired check on
the real testbed (OAI rfsim + FlexRIC, pre-registered in `f924516`) then found v18 **equal to v7 on the real cell**:
"better" on S1 and S3 by the registered rule, by +0.003 and +0.010, and "no measurable difference" on S2.

## 2. Where it sits in the architecture

M16 swaps the policy inside the **RL xApp box** of figure 2, nothing else. The verifier, the LangGraph service, the
gateway and Hermes do not know which learner is inside: they see the same `SlicePolicy` interface and the same
`a1_policy` objective. The box changes only through the **MLOps promotion gate** (`mlops/registry.py`), the one path
by which a trained policy gets served. On the testbed side, the RL xApp image (`xapps/rl/build.sh`) carries the
champion's file, so the new policy reaches FlexRIC as a new image, with the same code.

## 3. How it works

1. **Two configs, one recipe** ([rl/algos.py:79-80](../../rl/algos.py#L79-L80)). `sac_m16` and `tqc_m16` take M14's
   chosen setting (learning rate 3e-4; TQC keeps sb3-contrib's 25 quantiles, 2 dropped per critic) on
   `recipe="v9_noswitch"`. No tune round: the configs come from M14.
2. **The training round** ([rl/sweep.py:199-200](../../rl/sweep.py#L199-L200)). `rl.sweep m16` launches
   2 configs × `M16_SEEDS` = 100-104 ([rl/sweep.py:46](../../rl/sweep.py#L46)), longest first, into `models/m16/`.
   [`config_tag`](../../rl/sweep.py#L65) names the files `tqc_v9_noswitch_seed101`, so the held-out test sees one
   recipe per learner.
3. **Which checkpoint a run keeps** ([`ValidationCheckpoint`, rl/train.py:168](../../rl/train.py#L168)). Every 25k
   steps from 50k, the policy is scored on `m10_validation`. A check may be kept only if it beats the equal split
   (T2) and moves at least 90 % of the material cases the right way (T1a); among those, the highest T1b wins, then
   reward. That file is `*_best.zip`.
4. **The held-out split** ([rl/goal_test.py:99-101](../../rl/goal_test.py#L99-L101)). `m16_test` is built as
   `m10_test` (the m09 cell, 28 inputs, KPIs 2 ticks late) on fresh seeds from 16000. It is in `FINAL_SPLITS`
   ([rl/goal_test.py:392](../../rl/goal_test.py#L392)), so it runs only with `--final`, once, and is then marked
   spent. A learner passes only if **every** seed passes T1a ≥ 0.90, T1b ≥ 0.50 and T2.
5. **The gate** ([`gate`, mlops/registry.py:192](../../mlops/registry.py#L192)). A registered version must have the
   deployed per-slice floor, a passing held-out test whose recipe passed on every seed, the m09 profile, a test split
   in `CALIBRATED_TEST_SPLITS` ([mlops/registry.py:64](../../mlops/registry.py#L64), which M16 extended with
   `m16_test`), and a dev benchmark that recorded LLM + RL beating the champion (`beats_champion`). Among the
   versions that pass, the highest validation T1b wins.
6. **The image** ([xapps/rl/build.sh:18-24](../../xapps/rl/build.sh#L18-L24)). With no argument it bakes the
   champion into `agentic-ric/rl-xapp:v<version>` and `:latest`; with a version (`build.sh 7`) it bakes that version
   only, without moving `:latest` ([`version_file`, mlops/registry.py:275](../../mlops/registry.py#L275)). M16 also
   added `sb3-contrib` to [xapps/rl/requirements.txt](../../xapps/rl/requirements.txt): since M14 the policy loader
   imports it, and an image built without it would fail at import, even for TD3.
7. **The paired testbed check** ([eval/m16_testbed.py](../../eval/m16_testbed.py)).
   - [`check_images`](../../eval/m16_testbed.py#L61) refuses to play unless both images pass the capacity and filter
     check, carry the model version their tag says, and hash to the same `.py` files
     ([`CODE_HASH`](../../eval/m16_testbed.py#L38)). Only the policy may differ.
   - [`order`](../../eval/m16_testbed.py#L47) plays each scenario's pair back to back, the first arm alternating by
     scenario and repeat, so slow drift of the cell favours neither.
   - [`play_all`](../../eval/m16_testbed.py#L77) gives each run its image through compose's `RL_XAPP_IMAGE`
     ([eval/testbed_control.py:362](../../eval/testbed_control.py#L362)), and resumes where it stopped.
   - [`counts`](../../eval/m16_testbed.py#L99): a pair counts when both runs are valid and each carried
     ≥ 0.68 Mb/s per PRB (M11b's rule). [`reading`](../../eval/m16_testbed.py#L103): the median of v18 − v7 on
     intent 1's met, > 0 better, < −0.05 worse, otherwise no measurable difference.
   - [`replay`](../../eval/m16_testbed.py#L152) plays the pairs that didn't count once more, keeping the first try as
     `repeatN_lowcap`; [`write`](../../eval/m16_testbed.py#L144) stores the score and the first tries (reported,
     not scored) in `docs/learn/data/M16-testbed.json`.
8. **Older studies stay on v7** ([`v7_policy`, eval/validate_sim.py:117](../../eval/validate_sim.py#L117)). Twelve
   eval scripts played "the served policy". Once v18 was served, replaying one of them would have played v18 under
   labels that say v7, so they now name v7's file.

## 4. The flow

```mermaid
flowchart LR
    R["rules in DECISIONS<br/>228a60d"] --> T["rl.sweep m16<br/>SAC, TQC x seeds 100-104"]
    T --> K["best checkpoint per run<br/>T2, T1a, then T1b"]
    K --> H["m16_test, once<br/>every seed must pass"]
    H -->|TQC 5/5| B["dev benchmark<br/>LLM + RL vs v7"]
    H -->|SAC 2/5| X["stops"]
    B --> G["register v17-v21<br/>promote --auto"]
    G --> C["champion v18"]
    C --> I["images v7, v18<br/>same code"]
    I --> P["testbed: S1-S3 x 3 pairs<br/>f924516"]
```

## 5. How to run it and check it

Training and the long runs are Souhail's; each was run once, in this order.

```bash
uv run python -m rl.sweep m16                                              # ~4 h, 10 runs into models/m16/
uv run python -m rl.goal_test --split m16_test --final --min-share 0.05    # ONCE; refuses a second time
uv run python -m eval.benchmark --dev --controllers proposed \
    --policy models/m16/tqc_v9_noswitch_seed101_best.zip --study m16_tqc   # ~20 min, needs Ollama
uv run python -m eval.benchmark --compare m16_tqc                          # appends to M09c-selection.csv
uv run python -m mlops.registry promote --auto                             # after registering the 5 TQC seeds
xapps/rl/build.sh 7 && xapps/rl/build.sh                                   # both images from one commit
uv run python -m eval.m16_testbed --play                                   # ~2.5 h, testbed + Ollama up
uv run python -m eval.m16_testbed --score                                  # which pairs count
uv run python -m eval.m16_testbed --replay                                 # once, for the pairs that didn't
uv run python -m eval.m16_testbed --write                                  # docs/learn/data/M16-testbed.json
```

Checks that need none of the above: `uv run pytest -q tests/test_m16.py tests/test_m16_testbed.py` (the seeds were
never used, `m16_test` is fresh and played only once, the image installs what the runner imports, each arm runs its
own image, the pair rule and the thresholds, the score file keeps first tries apart). `uv run python -m mlops.registry
status` names v18 as champion; `uv run python -m demo` serves it.

**The figure:**

```bash
uv run python -m eval.plot_m16 --table   # once: copies the git-ignored validation and test files into docs/learn/data
uv run python -m eval.plot_m16           # draws from committed files only
```

![M16: validation, held-out, dev benchmark and testbed](img/M16-champion.png)

How to read it (TQC purple, SAC grey):
- **(a)** Validation T1b at each checkpoint, one line per seed; the dot is the checkpoint each run kept. TQC's lines
  sit mostly above SAC's in the second half of training. Its kept checkpoints score 0.776-0.840, SAC's 0.633-0.723
  (`docs/learn/data/M16-validation.csv`).
- **(b)** The held-out test, one dot per seed. The shaded corner passes. All 5 TQC seeds are inside (T1a
  0.908-0.949, T1b 0.737-0.825); SAC's 100 (T1a 0.898), 102 (0.765) and 103 (0.816) are outside
  (`M16-heldout.json`). SAC needed all 5, so it stops here.
- **(c)** The dev benchmark, LLM + RL with v18 against v7, per family (`M09c-selection.csv`, row `m16_tqc`): F1
  0.982 vs 0.933, F2 0.994 vs 0.945, **F3 0.918 vs 0.605**, F4 0.702 vs 0.609, F5 1.000 vs 0.996; overall 0.887 vs
  0.791 over 265 intents, no family below v7. F3 (fast dynamics) is where v7 lost most since M09.
- **(d)** The testbed, one dot per pair that counts (`M16-testbed.json`). S1: 2 pairs, median +0.003. S2: 3 pairs,
  median 0.000. S3: 3 pairs, median +0.010. The black bar is the registered reading; the band is "no measurable
  difference". The S2 dot at −0.217 is the only pair kept from the first pass.

**What the testbed run went through.** The first pass played 18 runs. Only 1 of 9 pairs counted: the cell carried
0.41-0.71 Mb/s per PRB from run to run (0.16-0.17 in S1 repeat 1, played earlier with traffic that never connected),
and four runs that night lost an iperf3 flow (three best-effort flows that never connected, one URLLC flow whose
report never came back), in both arms and both positions. The replay, later the same night,
carried 0.72-0.77; 7 of its 8 pairs counted. S1 repeat 1 failed again (v18's eMBB control link dropped) and is left
out, as registered. Pairs that count, intent 1 met v7 / v18 (Mb/s per PRB):

| Pair | v7 | v18 | v18 − v7 |
|---|---|---|---|
| S1 r2 | 0.967 (0.759) | 0.973 (0.766) | +0.007 |
| S1 r3 | 0.973 (0.761) | 0.973 (0.763) | 0.000 |
| S2 r1 | 0.831 (0.701) | 0.615 (0.697) | −0.217 |
| S2 r2 | 0.950 (0.744) | 0.950 (0.734) | 0.000 |
| S2 r3 | 0.978 (0.768) | 0.983 (0.744) | +0.006 |
| S3 r1 | 0.946 (0.736) | 0.957 (0.741) | +0.010 |
| S3 r2 | 0.920 (0.721) | 0.933 (0.716) | +0.013 |
| S3 r3 | 0.980 (0.736) | 0.966 (0.745) | −0.013 |

## 6. Choices and simplifications

- **The recipe is M09h's `v9_noswitch`, not v7's own.** v7 was trained on the M02b cell (22 inputs), and since M09c
  the gate accepts only the calibrated m09 cell. Retraining v7's recipe with another learner would have produced
  something the gate refuses. Rejected: relaxing the gate's profile check, which would let a policy trained on an
  uncalibrated cell be served.
- **No tune round.** M14 had already chosen each learner's config on a similar recipe; a new tune round would have
  spent a fresh validation budget for a small expected gain. If the configs had been wrong for this recipe, both
  learners would have failed `m16_test` and v7 would have stayed (registered as the negative outcome).
- **Every seed must pass the held-out test.** One lucky seed is not a recipe. The same rule failed M09h's TD3 on
  this recipe (one seed at T1a 0.857), and here it stopped SAC, whose 2 passing seeds alone would have looked
  fine.
- **The testbed is not part of the gate.** The gate is the simulator's; the testbed check was registered as a
  report: a "worse" there would have gone into CLAIMS next to the promotion, and undoing it would have been
  Souhail's call. It came out equal, so nothing changed.
- **"Better" by a rule, not by a margin.** The registered threshold for "better" is a median above 0. The margins
  (+0.003, +0.010) are smaller than run-to-run noise on this testbed (M11b saw static alone vary 0.70-1.00 on S3). The
  honest summary is "v18 matches v7 on the real cell"; we kept the rule's words because they were fixed first.
- **Same code in both images, checked by hash.** Rebuilding v7's image from today's code was required: the old v7
  image ran older code, and a difference there would have been measured as a difference between policies.
- **Replay once, never twice.** A pair that fails twice is left out (S1 repeat 1), so S1's reading rests on 2 pairs.
  Replaying until everything counts would let the cell's noise choose which runs are scored.
- **A behaviour change reported, not scored.** In the demo, under the default objective before any intent, v18 gives
  URLLC 0.18 of the PRBs during the surge where v7 gave 0.43 (DECISIONS 2026-12-03). After the intent both meet it.
  No registered rule looks at the default objective; a real operator would want a check of the policy's behaviour
  with no intent in force.
- **What a real system would do differently:** a canary on a fraction of cells with live traffic before the
  champion moves, the testbed (or a digital twin) inside the gate rather than after it, and many more paired runs,
  so that a +0.01 difference could be resolved instead of read through a fixed threshold.

## 7. Questions to check understanding

1. **Why couldn't M16 simply retrain v7's recipe with TQC?**
   v7's recipe is the M02b cell with 22 inputs; the gate requires the calibrated m09 cell (profile check), so such a
   policy could never be promoted. M16 used M09h's `v9_noswitch`, the latest recipe the gate accepts.
2. **SAC's seeds 101 and 104 passed `m16_test`. Why did SAC still go no further?**
   The rule is per recipe: every one of the 5 seeds must pass. Seeds 100, 102 and 103 failed T1a (0.898, 0.765,
   0.816 < 0.90), so the gate's `recipe_all_pass` check refuses every SAC version.
3. **Five TQC versions passed. Why is v18 (seed 101) the champion?**
   The deployment rule picks, among passing versions, the highest validation T1b; seed 101's kept checkpoint had
   0.840, the highest. It was also the only one with a dev benchmark recorded as beating v7, which the gate requires.
4. **Why did the testbed check refuse to start until v7's image was rebuilt?**
   `check_images` hashes the `.py` files in both images and requires them equal. The old v7 image ran older code, so
   any difference measured would have mixed the policy with the code around it.
5. **S2 has one pair at −0.217. Why is S2's reading still "no measurable difference"?**
   The reading is the median over the pairs that count, not the mean or the worst. S2's three pairs give −0.217,
   0.000 and +0.006; the median is 0.000, inside [−0.05, 0].
