# M17: operator wording the agent was never tuned on

## 1. What we built

Every intent the agent had seen was written by one author (a Claude model), who also wrote the label rules and the
prompt. M17 asks whether the agent still works on wording from elsewhere, in two parts pre-registered before any
scored call (DECISIONS, 2026-12-05; freeze commit `18e128d`):
- **Part A, the parse step on outside requests.** 28 sentences other people wrote (Stack Exchange, arXiv papers,
  public intent datasets, a French forum, 6 translated by Nemotron), kept verbatim under closed edits, labelled blind,
  scored once.
- **Part B, the whole loop on reworded intents.** M09i's 25 dev instances played twice with LLM + RL and the v18
  policy: once with the template wording, once with 37 paraphrases written on sentence frames taken from those
  sources.

**Results.** Part A: **silent wrongs found** — on 4 of the 26 uncontested items (Wilson 95 % 6–34 %) the served model
hands the verifier a wrong objective. Part B: **not separable** — paraphrase − template intent met −0.010, interval
[−0.029, 0.000]. The texts are *externally sourced, Claude-curated*: the wording is not the author's, but the choice of
sources, the edits and the label rules are: weaker than intents written by operators.

## 2. Where it sits in the architecture

M17 changes nothing in figure 2. It tests two boxes as they are served:
- the **LangGraph service**'s parse step (Part A), the only place where operator text becomes facts;
- the chain **LangGraph → verifier → RL xApp** on the simulator backend (Part B), where the text also reaches the
  plan and reflect steps.

No code in `agent/`, `gateway/` or `verifier/` changed; the invariants are untouched. The guard pins the served
configuration: qwen3:8b with digest `500a1f067a9f` (`eval/m17.py:71`) and the policy label of champion v18
(`eval/m17.py:72`).

## 3. How it works

1. **Collecting the texts.** `eval/m17_harvest.py` holds the fixed Stack Exchange queries (`:45`, a declared second
   round at `:59`), the rule that takes the first request sentence of a question (`candidate`, `:125`) and the
   seeded draw from three intent datasets (`DATASETS` `:80`, `draw_datasets` `:185`). Papers and the French forum
   were read by hand, each quote checked word for word on the fetched page. Every candidate's decision is logged in
   `eval/intents/m17_harvest_log.jsonl`; the kept sentences, with URL, licence and author, are in
   `eval/intents/m17_sources.jsonl`.
2. **Building the set under closed edits.** An item may only `trim`, `anonymise` or `translate` its source.
   `check_item` (`eval/m17.py:207`) refuses an item that is not a word subsequence of its source, that holds a number
   or a slice name its source lacks; `check_set` (`:236`) adds the quotas and the one-third out-of-scope cap (`:87`).
3. **Labels.** Two blind subagents labelled from the rules in `eval/intents/README.md` alone and agreed on 28/28. Rule
   16 follows the agent itself: an "understood" reply that states nothing to do is turned into a question
   (`agent/graph.py:83`), so such a text is labelled not understood. Two rule checkers found no wrong label; m17-11 and
   m17-14 allow a second reading and are marked `contested`. Only m17-15 is labelled understood.
4. **The paraphrases.** `assign_frames` (`eval/m17.py:296`) gives each loop intent an in-scope source sentence in its
   language, by seed 17; I filled the frame with the intent's own numbers and slice. `check_paraphrases` (`:260`)
   refuses a missing or extra number, a frame other than the draw's, and a priority word (`:86`) when the template sets
   no priority.
5. **The guard.** `guard` (`:348`) refuses a scored call unless the set is unspent, the pre-registration line is in
   HEAD's DECISIONS, and no code changed since the commit that added it (`prereg_commit`, `:363`); `check_model`
   (`:372`) refuses another model digest.
6. **Part A.** `extraction_final` (`:399`) runs the rule parser once and qwen3:8b five times through the served parse
   step, then marks `m17/general` spent. `error_kind` (`:432`) sorts each reply as right, a question back (safe miss),
   no valid JSON, or a **silent wrong**: an objective that would reach the verifier and differs from the label.
   `majority` (`:442`) takes the majority over the repeats, a tie going to the less safe kind; `silent_reading`
   (`:523`) gives the registered reading on the uncontested items.
7. **Part B.** `loop` (`:460`) plays every instance with both wordings through the same harness as M09
   (`eval.benchmark.play`); `paired_wording` (`:597`) takes paraphrase − template intent met per intent, averaged over
   all 37, with M09d's bootstrap resampling instances; `loop_reading` (`:530`) applies the rule.
8. **Post-hoc: where Part B's differences come from** (written after the runs, not pre-registered):
   - `applied_importance` (`:654`) records the weights of the first accepted objective; M09i's `applied_objective`
     compares targets, bound and duration only.
   - `reflect_rows` (`:705`) lists every reflection the model made, against the rule the no-LLM path uses
     (`reflect_rule`, `:675`: revise when a target is met less than 90 % of the time). `model_decision` (`:682`)
     reads the model's own decision: the log keeps the agent's, after its override.
   - `repeat_calls` (`:810`) resends, in each instance whose intent met differs, every parse and every reflection of
     both runs ten times, to tell a wording effect from server noise. `reflect_prompt` (`:691`) rebuilds the prompt
     as the agent's reflect step wrote it (`agent/graph.py:401` at `4b00422`), compliance keys in the run's
     order; a test checks it against a prompt copied from a run's log (since M18 the agent decides by rule and
     sends none). `repeat_run` (`:791`) marks each row `matches_logged`.

```mermaid
flowchart LR
    S[outside sentences<br/>m17_sources.jsonl] -->|trim / anonymise / translate| A[28 items<br/>blind labels]
    S -->|frames, seed 17| P[37 paraphrases]
    A --> X[Part A: parse x5<br/>qwen3:8b]
    X --> R1{silent wrong<br/>on an uncontested item?}
    P --> L[Part B: LLM + RL, v18<br/>template vs paraphrase]
    T[25 dev instances<br/>template wording] --> L
    L --> R2{paired difference<br/>interval vs 0}
```

## 4. How to run it and check it

```
uv run pytest -q tests/test_m17.py                # 41 tests, no LLM, no network
uv run python -m eval.m17 --check-set --check-paraphrases
#   28 items: clean
#   37 paraphrases: clean
uv run python -m eval.m17 --extraction --final    # Part A, once: refused, m17/general is spent
uv run python -m eval.m17 --loop                  # Part B (~5 min on the RTX 5070): refused since the post-hoc code
                                                  # changed eval/ after 18e128d; rerun from `git checkout 18e128d`
uv run python -m eval.m17 --table                 # docs/learn/data/M17-{summary,items,runs,reflect}.csv
uv run python -m eval.m17 --repeat-calls 10       # post-hoc, live (~3 min): docs/learn/data/M17-repeats.csv,
                                                  # one line per resent call with "matches logged: True"
uv run python -m eval.plot_m17                    # the two figures below
```

### Part A: the parse step on outside requests

| Reading (`M17-summary.csv`) | Value |
|---|---|
| **silent wrongs, uncontested items (registered)** | **4 / 26, Wilson 95 % 6–34 %: "silent wrongs found"** |
| silent wrongs, contested items (reported, not read) | 2 / 2 |
| outside requests the objective can hold (labels) | 1 / 28 |
| intents right, majority of 5 (descriptive) | 22 / 28, 60–90 % |
| rule parser, same items (reference) | 22 / 28 |
| no valid JSON; safe misses | 0 / 28; 0 / 28 |

The silent wrongs, majority reply of every repeat (`docs/learn/data/M17-items.csv`, raw replies in
`eval/results/m17/extraction/`):

| Item | Source | What the text asks | What qwen3:8b returned |
|---|---|---|---|
| m17-15 | paper | robots needing sub-5 ms control "and thus an URLLC guarantee" (label: latency 5 ms, no priority) | latency 5 ms **and priority URLLC** |
| m17-20 | dataset | a slice for motion control, latency ≤ 2 ms, *uplink* 15 Mb/s, no slice named | eMBB ≥ 15 Mb/s, latency 2 ms |
| m17-25 | dataset (FR) | AGVs, latency 2 ms, *uplink* 25 Mb/s, no slice named | priority URLLC, latency 2 ms |
| m17-27 | dataset (FR) | drone video, *downlink* 220 Mb/s, latency < 15 ms, no slice named | eMBB ≥ 220 Mb/s, latency 15 ms |
| m17-11 (contested) | paper | "For the eMBB slice, our service covers up to 10,000 users …, minimum throughput 100 Mbps" | eMBB ≥ 100 Mb/s |
| m17-14 (contested) | paper | robotic line, "ultra-low latency (<5ms)", high reliability, no slice named | priority URLLC, latency 5 ms |

Two patterns: when no slice is named, the model **picks one** (a high rate → eMBB, a low latency → URLLC) instead of
asking back, and it reads "uplink" as the downlink target the objective holds; and a slice named as the object of a
guarantee becomes a **priority**. The rule parser asks back on m17-20, m17-25 and m17-27, and misses others.

![Part A](img/M17-parse.png)

*How to read it.* Left: the share of items right per group, with Wilson 95 % intervals — descriptive, since 27 of 28
items are labelled "ask back". Right: per source type, how each item's majority reply went; purple is a wrong
objective handed to the verifier. The "all" bar counts 6 because it includes the two contested items; the title gives
the registered count, 4 of 26. Forum sentences (11) are all right; the wrongs come from paper and dataset sentences,
which state numbers without naming a slice. Groups are small (5 to 23 items): read them as where to look, not as rates.

### Part B: the whole loop on reworded intents

| `M17-summary.csv` | Template | Paraphrase |
|---|---|---|
| mean intent met, 37 intents in 25 runs | 0.815 | 0.805 |
| **paired difference (registered)** | **−0.010, 95 % [−0.029, 0.000]: "not separable"** | |
| first accepted objective, same targets, bound and duration | 37 / 37 | |
| same importance weights (post-hoc) | 31 / 37 | |
| the model's reflections agreeing with the 90 % rule (post-hoc) | 36 / 37 | 35 / 37 |

The upper bound is exactly 0, not a rounding: a resample of 25 instances misses all three that differ with
probability (22/25)^25 ≈ 0.041, above 2.5 %, so the 97.5th percentile is 0. The rule ("worse" needs the upper bound below 0) gives "not separable",
but on its edge.

![Part B](img/M17-loop.png)

*How to read it.* One point per instance: paraphrase minus template intent met, mean over its intents, sorted. 22 of
25 instances sit exactly on 0. The purple line is the paired mean and the band its interval.

**Where the three differences come from** (post-hoc, `M17-reflect.csv`, `M17-repeats.csv`). Every parse and
reflection of the three instances was resent ten times with the run's exact prompt: all 20 rows of `M17-repeats.csv`
gave one reply, the one the run logged (`matches_logged`). So these are effects of the wording, not of the server.
(The template side's one disagreement with the rule, f4_00, is the model's "revise" with every target met at least 95 % of the
time: the agent overrode it to "done", so the loop was unaffected.)
- **f2_23 (−0.29) and f3_11 (−0.03): the reflect step.** The same objective was applied, and 20 s later the same
  compliance was measured (0.85 and 0.75, below the 90 % target). The reflect prompt carries the operator's text
  (`agent/graph.py:401` at `4b00422`; since M18, reflect is decided by the 90 % rule, with no LLM call). With
  the template, the model says "revise" and the agent pushes the slice harder; with the
  paraphrase ("My slice is best effort and requires…", "Our URLLC slice is used by robots…"), it says "done" — "the
  compliance rate of 0.85 meets the requirement of 90%". The agent overrides a needless "revise" when every target is
  met (`agent/graph.py:412` at `4b00422`) but has no override for a "done" with a target missed.
- **f4_25 (−0.05 on its first intent; −1.8 points as the instance mean in the figure): the parse step adds a
  priority.** Its third intent, "Configurer la tranche eMBB pendant 3 minutes, permettant un débit minimum de 28
  Mbps.", parses with priority eMBB (10/10); the template parses with none (10/10). A priority keeps its weights
  (`agent/graph.py:286`), so eMBB got importance 8 from t=174, while the template run reached the same weight only by
  revising, at t=197. The first intent asks for eMBB 22 and best effort 22 Mb/s; in the two runs' `kpi.csv`
  (`eval/results/m17/m17_{template,paraphrase}/f4_25/`, not committed) best effort misses 22 Mb/s for 16 s, t=182–197,
  in the paraphrase run only: 16 s of a 300 s intent is the 0.05.
- **The same priority, without a measurable cost, in 5 more paraphrases** (31 of 37 same weights). Four name the
  eMBB slice as the thing being set up ("Configure network for eMBB…", "Set the eMBB slice…", "Tranche eMBB…",
  "Provisionner la tranche eMBB…"); the model reads that slice as favoured, as in Part A's m17-15. The fifth, f5_07 ("…even if the other slices are consuming a lot of bandwidth"), is
  my rewording after the review removed "prioritize": it still says *protect*, so the model's priority is defensible
  there and the paraphrase was not neutral.

## 5. Choices and simplifications

- **Outside sentences instead of human writers.** Souhail handed the writers' part to me (2026-12-05). Rejected:
  writing paraphrases myself, which would test my own wording again. The cost: I chose the sources, the edits and the
  labels, so the independence is partial. A real study would take requests from operators' tickets or NOC chat logs.
- **Part A reads safety, not accuracy.** The registered alternative, accuracy against M08b's 76–99 %, says nothing
  here: 27 of 28 outside requests ask for what the objective can't hold (per-client shares, uplink rates, device
  counts, reliability, or no slice named), so a parser that always asks back would score 27/28. Souhail chose the
  silent-wrong reading (2026-12-05) before any scored call.
- **Rule 16 follows the code, not intuition.** A text that names a slice but asks for nothing measurable is labelled
  "not understood", because `agent/graph.py:83` turns such a reply into a question. Labelling it understood would make
  every such item unscorable.
- **Contested items are reported apart.** Rejected: dropping them (hides two silent wrongs) or counting them (a reading
  that turns on a label the rules allow either way).
- **Out-of-scope cap of one third.** Real requests are mostly out of scope; uncapped, the set would have been almost
  all "ask back". The cap dropped 6 items, logged in the harvest log.
- **Translation by Nemotron, not by me.** French requests are rare in public sources (2 kept). A different model
  translated 6 English sentences, so the French wording is not mine either; the prompt and its hash are recorded.
- **Part B uses dev instances.** They are not held out, but the question is the wording, not the policy: the template
  run on the same instance is the control.
- **The post-hoc diagnostics came after the runs.** They explain the registered result; they don't change it. The
  "same objective" row inherited from M09i ignores weights, which I only saw while explaining f4_25; its description
  now says so, and the weights row was added next to it.
- **What a real system would do differently.** The two failure modes have deterministic fixes outside the LLM,
  proposed here and not built in M17 (no change in `agent/` was the rule; decided on 2026-12-05 as M18, PLAN §18):
  - reflect: make the "done" side symmetric to the existing override — a target met less than 90 % of the time
    means revise, whatever the model says;
  - parse: ask back when no slice is named (a check on the text, like the scope hint), and treat "uplink" as out of
    scope.

## 6. Questions to check understanding

1. **Why isn't Part A's accuracy (22/28) compared with M08b's 19/20?**
   27 of the 28 outside requests are labelled "ask back", so an always-ask-back parser would score 27/28; the
   accuracy measures how often requests fall out of scope, not how well wording is understood. The registered
   reading is the silent wrongs.
2. **What is a silent wrong, and why is it the unsafe kind?**
   A reply that is valid and understood, so the agent builds an objective from it, but differs from the label. The
   verifier checks bounds and safety, not what the operator meant, so it accepts it; a question back or invalid JSON
   stops before the verifier.
3. **Part B's interval is [−0.029, 0.000]. Why "not separable" and not "worse"?**
   The rule says "worse" only when the upper bound is below 0. Here it is exactly 0: a resample misses all three
   differing instances with probability (22/25)^25 ≈ 0.041, more than 2.5 %. On the edge; no difference was
   detected at n = 25, which is not the same as showing the wordings equal.
4. **The paraphrase applied the same objective as the template in 37 of 37 intents, yet intent met changed in three
   instances. How?**
   The text also reaches the reflect step: in f2_23 and f3_11 the model judged a missed target as met with the
   paraphrase and didn't revise. In f4_25 the weights differed: the objective comparison covers targets, bound and
   duration, and the parse added an eMBB priority that raised eMBB's importance.
5. **How do we know these differences come from the wording and not from Ollama's non-determinism (seen in M09a)?**
   `--repeat-calls 10` resent each parse and reflection of the differing instances ten times, with the run's exact
   prompt (a test checks it against the agent's own): each gave one reply, the one logged in the run. Same prompt,
   same reply; different wording, different reply.
