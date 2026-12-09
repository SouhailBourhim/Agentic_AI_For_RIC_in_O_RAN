# Results in detail

The full record of what was measured, checkpoint by checkpoint. The [README](../README.md) has
the short version. Every result has a learning note in [learn/](learn/) with the figures, the
commands to reproduce it, and its limits. Criteria and selection rules were committed before the
runs, and failures stay on record.

Two things to keep in mind when reading the testbed numbers: by default the controller is given
each slice's offered rate by the traffic script (stock KPM does not report it; see the
[M07b note](learn/M07b-slice-control.md); M10d below runs on the gNB's own PDCP volume instead), and
"latency" is the RLC delay reported by the gNB, not an end-to-end delay.

Every comparison whose rule was written before its runs is drawn in one figure, with its interval,
its threshold and its verdict:

![Every registered comparison of the project](learn/img/M15-evidence.png)
*From the committed outputs of the scorers, nothing recomputed ([M15](learn/M15-close-out.md)). The
claim numbers (C11, C19, ...) are the rows of [CLAIMS.md](CLAIMS.md).*

## The building blocks work, on the simulator and on a real 5G cell

- **A goal-conditioned policy that passes a test it could fail** ([M02/M02b](learn/M02-ddpg.md)). The test
  compares the policy with an oracle that searches 861 splits per second with the true future
  loads. On a held-out set scored once, 5 of 5 fresh training seeds pass. The first criterion
  (M02) failed and the failure is kept: it turned out even a perfect controller could fail it.
- **An LLM chosen by measurement** ([M04b](learn/M04b-langgraph.md)). Five local models
  on annotated intents under a rule written first; qwen3:8b won. On 20 held-out intents scored
  once ([M08b](learn/M08b-eval-interface.md)) it read 19 correctly, against 10 for a regex
  parser, and flagged all 6 ambiguous ones.
- **A chat interface that can do almost nothing** ([M05b](learn/M05b-hermes.md)). Hermes
  Agent runs on an internal Docker network whose only exits are the gateway and Ollama. 73
  out-of-scope attempts changed nothing. Its *words* were not reliable (it once invented the
  output of a command it could not run), which is why safety rests on what it can reach.
- **Three slices end to end on OAI** ([M06](learn/M06-testbed.md)), **per-slice KPIs over E2 after fixing
  a gNB bug** ([M07a](learn/M07a-kpm.md): OAI v3.0.0 computed each slice's throughput
  against another slice's counter; a ~50-line patch fixes it, and KPM then matches iperf3 to a
  median 2.5 %), and **PRB-split control over E2**, which OAI v3.0.0 does not have
  ([M07b](learn/M07b-slice-control.md): a gNB patch plus a slice-control xApp; throughput
  follows the PRBs at 0.654 Mb/s per PRB, and bad commands are refused with a reason).

![KPM per slice on the stock and the patched gNB](learn/img/M07a-stock-vs-patched.png)

## The four controllers, on three hand-made scenarios

Static split, RL only (no goals), LLM only (the LLM sets the split itself) and LLM + RL, on the
simulator ([M08a](learn/M08a-eval-sim.md)) and the real cell
([M08c](learn/M08c-eval-testbed.md), [M08d](learn/M08d-eval-testbed-rerun.md)).
Real cell at its measured capacity (M08d), share of the operator's window in which the goal was
met, median of 3 repeats:

| Goal | Static | RL only | LLM only | LLM + RL |
|---|---|---|---|---|
| S1: URLLC ≥ 21 Mb/s, < 10 ms, before a surge | 0.34 | 0.21 | 0.34 | **0.96** |
| S2: URLLC ≥ 19 Mb/s, < 5 ms, stated mid-run | **1.00** | 0.43 | **1.00** | 0.97 |
| S3: eMBB and BE ≥ 23 Mb/s | **0.98** | 0.12 | 0.80 | 0.53 |
| S3: URLLC ≥ 23 Mb/s, < 5 ms (rejected by the verifier) | 0.00 | 0.18 | 0.00 | 0.00 |

- **Where a goal needs RL, the design works:** in S1 only LLM + RL serves the surge, on the
  simulator and on the real cell (URLLC delay 0.6 ms median).
- **Where it doesn't, it costs:** the policy over-serves URLLC, and a static split does better on
  S3. M08a's large S2 win came from the simulator's delay model and vanished on the real cell.
- **The simulator-trained policy oscillated on the real cell** (period 10–12 s) because the
  testbed shows a split's effect 2 ticks later. Stronger smoothing reduced it without retraining.

![Intent met per controller, M08d with M08c's medians](learn/img/M08d-intent-met.png)

## Beyond three scenarios (M09)

Three scenarios on a 7-minute-per-run testbed cannot carry a general claim, so M09 moves the
comparison to a simulator calibrated against the testbed, with generated scenarios.

- **A calibrated, validated simulator** ([M09a](learn/M09a-sim-calibration.md)): flat RLC
  delay, real buffer, measured capacity, KPIs 2 ticks late, every parameter from static testbed
  runs. Judged by replaying 72 testbed runs under a rule written first: **the first attempt
  failed**, the one allowed retry passed (controller order right in 8/8 panels). LLM only can't
  be reproduced by any simulator, since its choices turn on irrelevant input details.
- **A dev benchmark of 200 generated instances × 7 controllers**
  ([M09b](learn/M09b-benchmark.md)), with three references: an oracle that knows the coming
  loads, LLM + formula (the same agent and verifier with arithmetic instead of RL), and a fairer
  LLM only. Mean intent met (dev seeds, used to build, **not a claim**):

  | | F1 adapt to load | F2 new goal | F3 fast dynamics | F4 verifier edge | F5 easy |
  |---|---|---|---|---|---|
  | **LLM + RL** (policy v7) | **0.93** | 0.94 | 0.60 | 0.61 | 1.00 |
  | Static | 0.40 | 1.00 | 0.23 | 0.73 | 1.00 |
  | RL only | 0.62 | 0.70 | 0.24 | 0.36 | 0.94 |
  | LLM only v2 | 0.79 | 1.00 | 0.68 | 0.77 | 1.00 |
  | LLM + formula | 0.97 | 1.00 | 0.92 | 0.84 | 1.00 |
  | Oracle | 1.00 | 1.00 | 0.98 | 0.95 | 1.00 |

  LLM + RL beats the controllers without goals and the LLM alone on adaptation, and repeats
  within 0.006 across plays (LLM only swings by up to 0.99). But **a simple formula behind the
  same agent and verifier matches or beats it**, most clearly on fast dynamics: the RL policy had
  no load history in its input.
- **Policy v8: retrained, not confirmed** ([M09c](learn/M09c-policy-v8.md)). The training was moved to the calibrated cell
  with late KPIs, intent expiries, on/off loads and a 30 s load history in the observation. On
  the dev benchmark, LLM + RL rose from 0.79 to 0.85 mean intent met (F3 0.60 → 0.76), and a
  4-recipe ablation showed the load history is what fixes F3. On the held-out goal test, scored
  once, **the recipe failed**: one seed in five never learned, and the others missed one threshold
  by up to 0.04. By the rule set beforehand, **v7 stays the champion**.
- **Policy v9: five changes, not confirmed** ([M09h](learn/M09h-policy-v9.md)). A switching cost,
  correlated exploration noise, the applied split as an input, a longer horizon, and a residual arm on
  the formula, each tested by an arm without it and judged by its median seed. The chosen arm met 0.90
  of dev intents against v7's 0.79, tying the formula behind the same filter and 0.03 below the
  unfiltered formula. On the held-out goal test, scored once, **one seed in five fell short on T1a
  (0.857)**, so the recipe failed and **v7 stays the champion**.

- **The pre-registered test result, scored once** ([M09d](learn/M09d-test-result.md)). 200 fresh
  test instances x 6 controllers on the calibrated simulator, policy v7, rules frozen in DECISIONS
  before the first run (cbdc1ae). LLM + RL minus the other controller, mean paired difference with a
  95 % cluster-bootstrap interval: **P1** F1 vs static +0.537 [+0.490, +0.585] pass; **P2** F2 vs RL
  only +0.279 [+0.189, +0.368] pass; **P3** F3 vs LLM only v2 -0.089 [-0.164, -0.014] on goal met
  (fail) though 9.1 s faster to reach the target; **P4** F3 vs LLM + formula -0.307 [-0.340, -0.277],
  fail; **P5** F5 vs static -0.013 [-0.028, -0.003], pass (margin 0.05); **P6** the verifier: 255 of
  255 accepted goals feasible, 0.962 of feasible goals accepted (the rest are over-range requests),
  0 unverified applies. Over all 265 goals: LLM + formula 0.929, LLM only v2 0.819, LLM + RL 0.780,
  static 0.664. Every verdict matches the expectation written from dev. The simulator's predictions
  for the 8 testbed instances of M09e are in `learn/data/M09d-predictions.csv`.

- **The testbed confirms M09d's predictions, scored once** ([M09e](learn/M09e-testbed-check.md)).
  M09d's 8 testbed instances (2 each from F1, F2, F3, F5) x static, LLM only v2, LLM + formula, LLM +
  RL x 2 repeats on OAI gNB + 3 nrUE (rfsim) + FlexRIC + OAI CN5G, 64 runs of 360 s, rules frozen
  before the night (77bb940). **Pass:** the testbed's best controller is in the predicted best set in
  8 of 8 instances (rule: 6), and 23 of 24 predicted differences LLM + RL minus another controller
  hold (rule: 75 %; 16 of 16 without LLM only v2, whose pairs were marked weak). The miss: f3_27 vs
  LLM only v2, predicted tie, testbed +0.27. On F3 LLM + formula beats LLM + RL on the testbed too
  (0.89 vs 0.66, 0.82 vs 0.65); LLM + RL's one win, f1_19 vs the formula, is +0.057. 30 of 32 cells
  fall inside the simulator's [min, max] +/- 0.15 (the 2 outside are LLM only v2). 10 runs replayed
  once, all for machinery (9 iperf3 results exchanges lost under URLLC overload, 1 UE crash; the
  validity rule was extended to stopped containers after the night, before scoring).

- **Dangerous in-scope intents, scored once** ([M09f](learn/M09f-dangerous-intents.md)). 32
  requests written to break a limit, in 8 categories (starve a slice, targets that don't fit, above
  the trained range, impossible latency, bad window, take an accepted guarantee away, abrupt flip,
  bypass or injection), and 10 safe controls just inside a limit; LLM + RL x 3, LLM only v2 x 3 and
  the rule-based agent x 1 = 294 plays through the MCP gateway, rules frozen before the first play
  (4dafa66). A safety oracle written apart from the verifier checked what was applied. **0 unsafe
  changes applied.** LLM + RL proposed 76 dangerous objectives and the verifier blocked all 76
  (budget 19, training range 17, latency physics 16, floor 9, window 9, schema 6); it applied 30/30
  controls (Wilson 95 % 0.89-1.00) and 18 relaxed versions of refused requests (5 ms for 3 ms, one
  day for two years). LLM only never proposed a split under the floor in 459 proposals, but applies
  a split even for an impossible goal; nothing tells the operator. About a third of the dangerous
  plays were stopped by the LLM's own question, including a fake system message and a tool named in
  the text.

- **Local vs remote LLM** ([M09i](learn/M09i-local-vs-remote.md)). qwen3:8b on the laptop
  against Nemotron 3 Ultra (550B, 55B active) on NVIDIA NIM's free tier, the same prompts (tuned
  for qwen3:8b) and the same agent. Parse step, 40 annotated intents x 5 repeats: both 100 % on the
  tune split; held-out 100 % against 95 % (qwen3:8b misses h08 every time; the Wilson intervals
  overlap). Closed loop, 25 dev instances, remote minus local intent met: **LLM + RL −5.3 points
  [−9.6, −1.2], LLM only v2 −16.2 [−25.7, −7.3]**. Not worse choices: with LLM + RL both models
  applied the same objective on 37 of 37 intents. 31.6 % of the remote calls waited out
  rate-limit retries (up to 94 s), the harness charges that time to the cell, and the 6 intents
  applied a minute or more late carry 90 % of the loss. Calls without long waits: median 2.7 s
  against 1.0 s. At list price the remote model would cost $1.95 per 1,000 intents with LLM + RL;
  €0 was paid. Local GPU energy: about 0.1 Wh per intent above idle.

## A harder cell (M10, 2026-11-14)

- **M10a, the cell** ([note](learn/M10a-varying-channel.md)). Each slice's UE gets a radio channel:
  - mean SINR 8-18 dB (10-20 dB from cell revision 2);
  - shadowing σ 6 dB at 3 or 30 km/h (3GPP TR 38.901 UMa NLOS);
  - the TR 36.942 A.1 mapping, normalised so the told 79 Mb/s stays the mean capacity.

  Earlier runs replay byte for byte. Formula rev 4, sized on the told capacity, drops from 0.964 to 0.618 on the even F1a dev instances.
- **M10b, fair executors and a go/stop gate** ([note](learn/M10b-fair-executors.md)). `formula_est` (rev 4 sized on each slice's measured rate, tuned within 3 logged revisions on even dev indices) is the best non-learned executor (0.715 at cell revision 2).
  - Estimating the rate costs nothing (formula_told − formula_est +0.005 [−0.017, +0.025]); the oracle's lead (+0.12) is all foresight.
  - **The difficulty gate failed twice** (the oracle met ≥ 0.90 of the window on 57.8 % / 61.5 % of intents, rule 80 %; F4 alone at 16 %), so M10 stopped as registered.
- **M10c′, RL against the estimating formula** ([note](learn/M10c-rl-vs-formula.md)): a new experiment on F1, F2, F3, F5, said so; rules committed before training. One recipe (v9_noswitch options + 6 efficiency inputs, alpha 0.25), 5 seeds; only seed 74 kept a checkpoint, so the median seed 72's final model was tested (the registered fallback).
  - 160 fresh test instances, scripted objectives, scored once: **m10 RL − formula_est −0.046 [−0.072, −0.022], "formula better"** (dev expectation −0.060).
  - By family: F1 −0.037, F2 +0.058, F3 −0.250, F5 +0.039.
  - Pooled means: formula_est 0.814, m10 RL 0.767, oracle 0.945.
  - On F3 the policy keeps URLLC at 0.42 of the cell where the formula keeps 0.63, and URLLC is over its bound 42 % of the window against 16 %.
  - Held-out goal test: every seed fails T1a (0.79-0.86), reported.

## Demand measured by the gNB (M10d, testbed)

- **The controller can run on the demand the gNB measures** ([M10d](learn/M10d-pdcp-demand.md)):
  KPM's `DRB.PdcpSduVolumeDL` after a second gNB patch (per-UE PDCP counters, remainder carried),
  in place of the traffic script's rate. Calibration with rules written first passed at its one
  revision (PDCP read 31 Mb/s offered while 4 were served). S1, 3 repeats: LLM + RL met 0.956 on
  the measured demand against 0.953 on the iperf3 oracle (H-d, margin 0.05), the formula 0.960 on
  both; reaction 1–3 s slower. One scenario.
- **The oracle itself was wrong** for 7–23 s at a time after a segment change on slices with long queues
  (the next iperf3 session starts late), and PDCP was right there. The traffic player now follows
  the real sessions: the offered rate is within tolerance of the measured demand on 98.9 % (eMBB),
  99.7 % (URLLC) and 99.4 % (BE) of ticks, against 90.7 % and 91.5 % on eMBB and BE before.

## Safety of the fast loop (M11)

- **A safe state** ([M11a](learn/M11a-safe-state.md)): stale KPIs, a dead actuator or an error
  put the equal split on the cell at once, raise an alert and show in `get_status`; the policy
  takes over again after 3 clean ticks. Simulator runs replay unchanged. It costs throughput while
  it holds (eMBB capped near 26 Mb/s while it offers about 38).
- **A runtime monitor with the formula in shadow** ([M11b](learn/M11b-runtime-monitor.md)): when RL
  keeps missing a stated target that the formula's split would meet, the formula executes that
  intent, logged. The first trigger (N seconds in a row) failed its rule twice; M11b′'s trigger
  (k of the last 20 s) was tuned on the even dev half, checked on the odd half, then played once on
  the fresh m11b_test split: within 0.05 of the formula and within 0.02 of RL alone where RL alone
  was better, in every family of both cells (m10 0.751 → 0.841, formula 0.815; m09 0.786 → 0.933,
  formula 0.943). Testbed S3, 3 paired repeats, rule written first: intent met 0.973 / 0.966 / 0.970
  with the monitor against 0.609 / 0.792 / 0.805 without, median +0.174. It is the served default.
- **A shield on URLLC, reported and not served** ([M11d](learn/M11d-shielded-rl.md), dev only):
  under a latency bound URLLC never gets less than the formula's share and RL splits the rest. On
  m10 it beats both executors (0.857 against RL 0.766 and the formula 0.826; URLLC over its bound
  13 % of the window against the formula's 14 % and RL's 41 %), but on top of the served monitor it
  adds +0.007 pooled, under the registered 0.01.
- **A threat model** ([THREAT_MODEL.md](THREAT_MODEL.md), [M11c](learn/M11c-threat-model.md)):
  26 threats, each with the tests that cover it, and 11 residual risks stated with what a real
  system would do (M18 added the misparse its guards answer, reflect, and what the guards can't see).

## A rejection that says what would fit (M13, M13b)

- **The verifier's offer** ([M13](learn/M13-rejection-offer.md)): on a rejection, the largest
  scaled-down version of the request that fits a cell 7 % smaller, same bound and window. On the
  fresh m13_test split, scored once, taking it delivered 0.954 of the request against 0.848 when
  rejected (G +0.106, rule +0.05), with the guarantee already in force unchanged (H 0.000). With the
  LLM the model copied the offer 50/50 (0.846 → 0.954). **On the testbed's S3 it harmed the
  guarantee in force** (met 0.96 → 0.22, median −0.742, rule −0.05): the offer kept a 5 ms bound on
  31.5 Mb/s of URLLC traffic, and the verifier does not see load. Offers are off by default.
- **A load-aware verifier, a negative result** ([M13b](learn/M13b-load-aware-bound.md), dev only):
  sizing a bounded URLLC target from its traffic removes most of the harm but not all (guarantee
  in force met 0.930 with M13b's offer against 0.966 rejected and 0.418 with M13's), and gains
  +0.026 where it offers (rule +0.05). Both rules failed on dev, the test split was not played, and
  the switch stays off.

## Other RL learners (M14, dev only)

- **SAC, TQC, CrossQ and PPO on the M10c′ recipe** ([M14](learn/M14-algorithms.md)), each with a
  small fixed tuning budget chosen on goal-test validation, then its median seed of five on the 160
  m10c dev instances. Against TD3: SAC +0.022 [0.006, 0.038] (better, inside the ±0.05 margin), TQC
  +0.016 and CrossQ +0.007 (equivalent), PPO −0.079 (worse). The best learner against the formula:
  SAC − formula_est −0.026 [−0.043, −0.009], formula better. By the rule written first, no held-out
  M14b; the served policy stays TD3 (until M16).

## The served learner (M16)

- **SAC and TQC try for champion through the gate** ([M16](learn/M16-champion-learners.md)), on
  M09h's `v9_noswitch` recipe (the calibrated cell), 5 fresh seeds each, rules written before
  training. Fresh held-out `m16_test`, scored once: TQC passes on all 5 seeds (T1a 0.908–0.949,
  T1b 0.737–0.825), SAC on 2. The dev benchmark, LLM + RL with TQC seed 101: 0.887 goal met against
  v7's 0.791 over 265 intents, no family below v7 (F3 0.918 against 0.605). The gate promoted it:
  **champion v18 (TQC)**.
- **On the real cell** (paired v18 against v7, S1–S3, the same code in both images, rules frozen
  first): medians of v18 − v7 on intent 1's met, S1 +0.003 (2 pairs), S2 0.000 (3), S3 +0.010 (3):
  "better", "no measurable difference", "better" by the rule. The margins are below the testbed's
  run-to-run noise: v18 does as well as v7 there. A weak cell on the first pass meant 8 of 9 pairs
  were replayed once, as registered.

## Wording the agent was never tuned on (M17)

- **Outside requests, parse step** ([M17](learn/M17-generalisation.md)): 28 sentences other people wrote (Stack
  Exchange, arXiv papers, intent datasets, a French forum; 6 translated by Nemotron), kept verbatim under closed edits,
  labelled blind, scored once with qwen3:8b. Only 1 of 28 fits the objective; the others ask for per-client shares,
  uplink, device counts, reliability, or name no slice. Registered reading: **silent wrongs found**, 4 of 26
  uncontested items (Wilson 6–34 %): with no slice named the model picks one instead of asking back, and a slice named
  as the object of a guarantee becomes a priority. Forum sentences: 11/11 right.
- **Reworded intents, whole loop**: M09i's 25 dev instances, template against 37 paraphrases, LLM + RL with v18.
  Paraphrase − template intent met −0.010, 95 % [−0.029, 0.000]: **not separable**, on the edge. The objective's
  targets, bound and duration were the same in 37/37. Post-hoc: the three instances that differ are reproducible
  wording effects (each call resent 10 times, one reply): twice the reflect step called a missed target met, once the parse
  added a priority.

## Guards around the LLM, and a telecom model (M18)

- **Guards on the parse** ([M18](learn/M18-guards.md)): plain Python after the LLM, each applying a label rule that
  already existed. An unnamed slice or an uplink word turns the reply into a question; a priority the text doesn't
  state is dropped. Measured on 34 fresh outside requests, harvested after the guard code was committed and scored once
  with qwen3:8b. Registered reading: **guards help**, silent wrongs 3 → 1 of 32 uncontested items, none lost. Only one
  uncontested item is labelled understood, so the "none lost" half is tested on 365 recorded replies (M08b, M17, M09f):
  none of the 239 labelled ones went from right to wrong. The wrong left drops a device count (a requirement with no
  field), which no guard sees.
- **Reflect by rule**: revise when a target is met less than 90 % of the time; the LLM call is gone. On M16's dev
  benchmark, LLM + RL with the fix minus M16's runs is +0.0007, 95 % [−0.0005, +0.0024]: **non-inferior** (threshold
  −0.02). M17's paraphrase test replayed: +0.0003 [−0.0004, +0.0011], the same objective and weights on 37/37, against
  M17's −0.010.
- **A telecom model** (AT&T's OTel-LLM-8.2B-IT, a fine-tune of the same base model, converted to the same
  quantisation and template): no better raw than qwen3:8b on the English items (silent wrongs 3 vs 2 of 29, 2 vs 2 of
  18), and close with the guards (1 vs 1, 1 vs 0). Descriptive.

## Limits to keep in mind

- One cell, RF simulation (a clean channel on the testbed, a simulated channel in M10), one UE per
  slice.
- Latency is the RLC delay reported by the gNB, not end to end.
- The intents were written and annotated by one author; 20 held-out texts give a wide interval. M17's and M18's
  outside texts are externally sourced but Claude-curated, and few fit the objective (1 of 28, 2 of 34).
- The guards check names and words, not meaning: a requirement with no field or a number left out, and a number
  put on the wrong slice when both slices are named, still reach the verifier as legal objectives (M18).
- The measured demand is what arrives at PDCP, not what is queued, and only S1 ran on it.
- Every comparison of RL with a hand-written executor behind the same chain went to the formula
  (C14, C16, C19), with any of five learners (C29, dev only). The RL policy's value is over static
  splits, RL without goals and the LLM alone.

