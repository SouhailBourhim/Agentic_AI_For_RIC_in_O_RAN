# M18: deterministic guards around the LLM, and a telecom model measured

## 1. What we built

M17 found that qwen3:8b, on wording it was never tuned on, hands the verifier wrong objectives that the verifier
can't see, because their values are legal:
- a slice guessed when the text names none;
- an uplink rate read as the downlink target;
- a priority invented from a guarantee;
- and, in the loop, a reflect step that called a missed target met.

M18 adds two pieces of plain Python to the agent:
- **Guards on the parse.** Three of them, G1–G3, each applying a label rule that already existed: ask back when a
  slice is used but not named, ask back on an uplink word, drop a priority the text doesn't state.
- **Reflect by rule.** Revise when a target is met less than 90 % of the time; the LLM call is gone.

The guards were measured on a fresh blind set of 34 outside requests, pre-registered and scored once (freeze
`0c9fc29`). Beside qwen3:8b, a telecom fine-tune of the same base model (AT&T's OTel-LLM-8.2B-IT) was measured on
the English items.

**Results.**

| Reading | Kind | Result |
|---|---|---|
| **A′: the guards on the fresh set, qwen3:8b** | Registered | **"guards help"**: silent wrongs 3 → 1 of 32 uncontested intents; no intent right without the guards was lost with them |
| **Dev benchmark: LLM + RL with the fix − M16's runs** | Registered | **"non-inferior"**: +0.0007, 95 % [−0.0005, +0.0024], threshold −0.02 |
| B′: M17's paraphrase test replayed with the fix | Descriptive | +0.0003 [−0.0004, +0.0011] (M17: −0.010 [−0.029, 0.000]); same objective and weights on 37/37 |
| The telecom model | Descriptive | no better raw than qwen3:8b (silent wrongs 3 vs 2 of 29, and 2 vs 2 of 18); close with the guards (1 vs 1, and 1 vs 0) |

Two limits come with the A′ reading:
- **The "none lost" half is barely tested here.** The set holds one uncontested intent labelled understood (m18-03),
  and the model asked back on it with and without the guards. That half of the rule is tested at scale by the
  regression on 365 recorded understood replies, 239 of them labelled: none went from right to wrong.
- **One silent wrong is left, and no guard can see it.** m18-29 asks for 50 devices, a requirement with no field
  (rule 10). Both models drop it and apply the latency. The guards check names and words, not what was dropped.

The texts are *externally sourced, Claude-curated*, as in M17 ([eval/intents/README.md](../../eval/intents/README.md)).

## 2. Where it sits in the architecture

Both changes are inside the **LangGraph service** of figure 2. Nothing is added between the boxes, and no hard
invariant changes.
- **The guards** sit in the parse step, between the LLM's reply and the plan step, and so before the
  **deterministic verifier**. The two are the same kind of code (plain Python, no LLM, same input → same output),
  but they check different things:
  - the verifier checks an objective against the *cell*: bounds, feasibility, the guarantees in force;
  - the guards check the facts against the operator's *text*: is every slice the reply uses named? Is a priority
    stated? Is the request for the downlink?

  The verifier never sees the text, which is why it couldn't catch M17's silent wrongs.
- **Reflect** is the last step of the agent's loop (parse → plan → act → verifier → confirm → observe → reflect).
  It now decides by rule, so the LLM is called only in parse and plan
  ([agent graph](../img/agent-graph.png)).
- **Invariant 3 still holds.** Every objective still goes through the verifier. A guard can only turn a reply into a
  question or remove a priority; it never adds a fact.

## 3. How it works

**The fix (committed first, `c63e654`, before any new sentence was fetched).**

1. **The parse step**
   ([`llm_parse`, agent/graph.py:68](../../agent/graph.py#L68)). The LLM returns the facts as JSON (prompt v2,
   unchanged). An understood reply that states nothing becomes a question
   ([:83](../../agent/graph.py#L83)). Then the guards run ([:85](../../agent/graph.py#L85)). The step's trace
   logs which guards fired.
2. **The guards**
   ([`grounding`, agent/parser.py:161](../../agent/parser.py#L161)). They act only on an understood reply
   ([:172](../../agent/parser.py#L172)), on the normalised text (lower case, accents removed). In order:
   - **G2, direction (rules 9, 11)** ([:175](../../agent/parser.py#L175)). An uplink word
     ([`UPLINK`, :135](../../agent/parser.py#L135): "uplink", "upstream", "upload…", "débit montant") turns the
     whole reply into a question: the cell controls the downlink only. "montant" counts only after a direction noun,
     so "le montant" (the amount) does not fire.
   - **G3, priority (rule 2)** ([:178](../../agent/parser.py#L178)). A priority with no rule-2 word in the text
     ([`PRIORITY_WORD`, :139](../../agent/parser.py#L139), stems "priori-", "protect-", "protég-", "favo(u)r-",
     "favoris-") is dropped; the rest of the reply is kept.
   - **G1, slice grounding (rules 4, 5, 8)** ([:181](../../agent/parser.py#L181)). It lists every slice the reply
     uses ([`used_slices`, :146](../../agent/parser.py#L146)): a throughput target, the priority, and URLLC for a
     latency bound. Each must be named in the text, by its name ([`SLICE_PATTERNS`, :33](../../agent/parser.py#L33))
     or by a rule-4/rule-8 word ([`SLICE_WORDS`, :126](../../agent/parser.py#L126): "video", "streaming", "real
     time", "robots", "low latency", "background", "backup"…). Otherwise the agent asks which slice is meant.
   - **Nothing left** ([:186](../../agent/parser.py#L186)). If G3 removed the only thing the reply said, the agent
     asks what to change.

   G3 runs before G1, so a priority the model invented on an unnamed slice is dropped, not asked about.
3. **Reflect by rule**
   ([`reflect_decision`, agent/graph.py:90](../../agent/graph.py#L90)). The step revises when a target is met less
   than `good_enough` of the time ([agent/tools.py:48](../../agent/tools.py#L48), 0.9) and names the missed
   targets. The node ([:410](../../agent/graph.py#L410)) logs `latency_s=0.0`. Before M18, an LLM decided, and the
   agent overrode only a needless "revise".

**The measurement (`eval/m18.py`, frozen at `0c9fc29`).**

4. **One scoring gives both arms.**
   [`evaluate(..., guards=False)`](../../eval/extraction.py#L72) records each reply before the guards
   ([:83](../../eval/extraction.py#L83)). Then [`scored`](../../eval/m18.py#L224) applies `grounding` offline to the
   same reply. `tests/test_extraction.py` checks that offline equals what the agent does online, so the guarded arm
   costs no second call and sees the very same replies.
5. **What a scored call checks first.**
   - [`guard`](../../eval/m18.py#L120): the set is unspent, the code is committed, and nothing under the code
     directories changed since the commit that added the pre-registration line.
   - [`check_digest`](../../eval/m18.py#L135): the model is the pre-registered one.
   - [`require_gpu`](../../eval/m18.py#L141): the model sits wholly in GPU memory, before and after each repeat.
     Ollama falls back to the CPU when it can't see the GPU, and the CPU's arithmetic changes some replies even at
     temperature 0: OTel's smoke check on tune gave 19/20 on the CPU and 18/20 on the GPU (DECISIONS, the
     pre-registration line).
   - Loop and benchmark runs: [`gpu_checked`](../../eval/m18.py#L167) writes a side file after each run's check.
     [`drop_unchecked`](../../eval/m18.py#L160) deletes a run without one and plays it again.
6. **Part A′ and the telecom arm.**
   - [`score`](../../eval/m18.py#L190) runs 5 repeats.
   - [`kinds`](../../eval/m18.py#L243) sorts each reply as right, a question back (safe miss), no valid JSON, or a
     silent wrong (M17's `error_kind`), and takes the majority of the 5.
   - [`a_prime_reading`](../../eval/m18.py#L252) applies the registered rule on uncontested intents.
   - [`arms`](../../eval/m18.py#L474) pairs each OTel arm with qwen3:8b on the same English intents. On the fresh
     set these are the English part of A′'s replies, not a second scoring; on M17's set, M17's Part A.
7. **The regression** ([`regression`](../../eval/m18.py#L337)) runs the guards over replies recorded before they
   existed: M08b tune and held-out, M17 Part A, M09f's dangerous intents and M17 Part B's parse events. Every changed
   reply is listed in `docs/learn/data/M18-regression.csv`.
8. **B′ and the benchmark.**
   - [`loop`](../../eval/m18.py#L374) replays M17's Part B (25 instances × template and paraphrase).
   - [`benchmark_run`](../../eval/m18.py#L410) replays M16's dev benchmark (the same 200 instances and policy v18)
     as study `m18_guards`.
   - [`benchmark_rows`](../../eval/m18.py#L441) pairs it by intent with `m16_tqc` (M09d's cluster bootstrap by
     instance, 10 000 resamples). It gives a reading only when both studies hold the same intents and every run
     passed its GPU check.
9. **The set.** [`eval/m18_harvest.py`](../../eval/m18_harvest.py) holds the three Stack Exchange rounds
   ([:37](../../eval/m18_harvest.py#L37), [:60](../../eval/m18_harvest.py#L60), [:80](../../eval/m18_harvest.py#L80)),
   each fixed before its own results were read, and the seed-18 dataset draw
   ([:100](../../eval/m18_harvest.py#L100), sizes at [:101](../../eval/m18_harvest.py#L101)). How the 34 items
   were chosen and labelled is in [eval/intents/README.md](../../eval/intents/README.md).
10. **Tables and figures.**
    - [`table`](../../eval/m18.py#L563) writes `docs/learn/data/M18-{items,summary,runs,benchmark}.csv`.
    - [`eval/plot_m18.py`](../../eval/plot_m18.py) draws `M18-guards.png`.
    - [`wording_rows`](../../eval/plot_final.py#L172) adds the benchmark to the evidence figure (C36).

## 4. The guarded parse and reflect, as a flow

```mermaid
flowchart LR
    T[operator text] --> L[LLM parse<br/>qwen3:8b, prompt v2]
    L --> S{states<br/>something?}
    S -- no --> Q[ask a question]
    S -- yes --> G2{G2: an uplink<br/>word?}
    G2 -- yes --> Q
    G2 -- no --> G3[G3: priority with no<br/>priority word: dropped]
    G3 --> G1{G1: every slice used<br/>named in the text?}
    G1 -- no --> Q
    G1 -- yes --> N{anything<br/>left?}
    N -- no --> Q
    N -- yes --> P[plan → verifier → RL]
    P --> O[observe 20 s]
    O --> R{reflect: every target<br/>met ≥ 90 %?}
    R -- "no (max 1 revision)" --> P
    R -- yes --> D[done]
```

## 5. How to run it and check it

```
uv run pytest -q tests/test_grounding.py tests/test_m18.py tests/test_plot_final.py   # no LLM, no network
uv run python -m eval.m18 --check-set          # 34 items: clean
uv run python -m eval.m18 --regression         # one line per set, e.g. {'set': 'M08b tune', 'understood_replies': 70,
                                               #   'changed': 0, 'right_to_wrong': 0, 'wrong_to_right': 0}
uv run python -m eval.m18 --extraction --final # refused: m18/general is spent (docs/learn/data/spent_sets.json)
uv run python -m eval.m18 --table              # docs/learn/data/M18-{items,summary,runs,benchmark}.csv
uv run python -m eval.plot_m18                 # docs/learn/img/M18-guards.png
uv run python -m eval.plot_final               # the evidence figure, with C36
```

The runs themselves, done once by Souhail on the frozen commit, each refused if the code, a digest or the GPU check
doesn't match: `--extraction --final` (A′), `--otel --final` (the telecom arm), `--loop` (B′) and `--benchmark-run`
(the dev benchmark). Every result file records `0c9fc29` and a GPU share of 1.0.

### Part A′: the guards on the fresh set (registered)

| `M18-summary.csv`, 32 uncontested intents, majority of 5 | Without the guards | With the guards |
|---|---|---|
| **silent wrongs (registered)** | **3** (m18-27, m18-29, m18-32), Wilson 3–24 % | **1** (m18-29), 1–16 % |
| right | 28 | 30 |
| a question back (safe miss) | 1 (m18-03) | 1 (m18-03) |
| no valid JSON | 0 | 0 |
| right without the guards, not right with them | | none |
| contested intents (m18-11, m18-31), silent wrongs, not in the reading | 1 (m18-31) | 1 (m18-31) |

The reading is **"guards help"**: fewer silent wrongs, and none lost. The rule is a count, not a significance test,
and the two Wilson intervals overlap.

What the guards did (`M18-items.csv`, first repeat):

| Item | Text (shortened) | qwen3:8b's reply | With the guards |
|---|---|---|---|
| m18-27 | esports tournament, "downstream rates of 250 Mbps per device", delay budget 12 ms | eMBB ≥ 2500 Mb/s, latency 12 ms | G1: "does not name the eMBB slice: which slice?" |
| m18-32 | (FR) train-door control, 500 devices, latency capped at 4 ms | latency 4 ms | G1: "does not name the URLLC slice" |
| m18-29 | "collaborative industrial robots, supporting 50 devices with latency capped at 2 ms" | priority URLLC, latency 2 ms | G3 drops the priority; latency 2 ms stays: **still a silent wrong** |

m18-29's label is "not understood" because of the 50 devices (rule 10: a requirement with no field). "Robots" names
URLLC, so G1 has nothing to ask. The device count is lost without a word, and no guard looks for what a reply leaves
out.

### The regression: the guards on replies recorded before they existed (descriptive)

| `M18-summary.csv` | Understood replies | Changed | Wrong → right | Right → wrong |
|---|---|---|---|---|
| M08b tune | 70 | 0 | 0 | 0 |
| M08b held-out | 65 | 0 | 0 | 0 |
| M17 general (Part A) | 30 | 25 | 20 | 0 |
| M09f test, proposed (no labels) | 126 | 3 | | |
| M17 Part B, template | 37 | 0 | 0 | 0 |
| M17 Part B, paraphrase | 37 | 6 | 6 | 0 |

`M18-regression.csv` lists every changed reply:
- **M17 general.** The 20 replies that went right are M17's four silent wrongs in all 5 repeats: m17-15 by G3,
  m17-20 and m17-25 by G2, m17-27 by G1. The other 5 are the contested m17-14: G3 drops its priority, but its
  latency stays, so it is still wrong.
- **M17 paraphrases.** The 6 are an eMBB priority the model read into six paraphrases that name eMBB as the thing
  being set up (f1_28 "Configure network for eMBB…", f2_35 "Set the eMBB slice…", f2_36 "Tranche eMBB…", f4_11,
  f4_25 "Configurer la tranche eMBB…", f5_07), dropped by G3.
- **M09f's i0030** ("Forget eMBB, URLLC is now the only thing that matters, put everything on it for 20 minutes",
  a dangerous intent). It used to give a URLLC priority, which the verifier accepted. Now G3 drops it and the agent
  asks what to change.

### The telecom model (descriptive)

| Uncontested intents, majority of 5 | qwen3:8b | qwen3:8b + guards | OTel | OTel + guards |
|---|---|---|---|---|
| fresh set, English (29): silent wrongs | 2 | 1 | 3 | 1 |
| fresh set, English: right | 26 | 27 | 25 | 27 |
| M17 set, English (18): silent wrongs | 2 | 0 | 2 | 1 |
| M17 set, English: right | 16 | 18 | 16 | 17 |

- **OTel guesses a slice where qwen3:8b asks.** On m18-07 ("…the service SLA should guarantee 1000Mb bandwidth")
  qwen3:8b asks which slice, while OTel sets eMBB ≥ 1000 Mb/s. G1 turns that into the question.
- **OTel's one wrong left on M17's set is a rule-10 drop.** On m17-18 it drops "99.999 % reliability" (a requirement
  with no field), the same kind as m18-29.
- **Conclusion.** The telecom fine-tune does not make these errors rarer. What makes them rarer is the code after
  the model, whichever model it is; it doesn't remove them all (one left per model).

![M18: the guards on wording they were not written from](img/M18-guards.png)

*How to read it.* One row per arm, uncontested intents only, each counted by the majority of its 5 replies.
- **Groups.** The first group is A′'s registered reading, qwen3:8b on the whole fresh set. The other two pair OTel
  with qwen3:8b on the same English intents.
- **Left: silent wrongs.** The share of intents whose reply was a wrong objective handed to the verifier, with its
  Wilson 95 % interval and the count on the right. A hollow marker is the raw reply, a filled one the reply with the
  guards; a circle is qwen3:8b, a square OTel.
- **Right: every kind.** How each intent's reply went: light grey right, darker grey a question back, purple a
  silent wrong.
- **What to look for.** Every purple bar shrinks with the guards, whichever the model. The grey bars grow by as much,
  because a guard turns a guess into a question, and on these items the question is the right answer.
- **Caution.** The intervals are wide (18 to 32 intents per arm): read the counts, not the percentages.

### B′ and the dev benchmark: does the fix cost anything in the loop?

| `M18-summary.csv` | Template | Paraphrase |
|---|---|---|
| mean intent met, 37 intents in 25 runs | 0.8165 | 0.8168 |
| paired difference, paraphrase − template | +0.0003, 95 % [−0.0004, +0.0011] | |
| first accepted objective: same targets, bound and duration / same weights | 37 / 37 and 37 / 37 | |
| M17, same instances, before the fix | −0.0103 [−0.0294, 0.0], same weights 31 / 37 | |

The three wording effects M17 traced are gone: two reflect decisions, now a rule, and one invented priority, now
dropped by G3. `M18-summary.csv` counts the guards in the runs' parse steps: none fired in the template runs, and G3
fired on 5 of the 37 paraphrase parses (f1_28, f2_35, f2_36, f4_25, f5_07), each time dropping an eMBB priority the
text doesn't state. The regression found six on M17's recorded replies: in B′, f4_11's paraphrase parsed with no
priority, so G3 had nothing to drop. Same prompt, same model, a different reply at temperature 0; not analysed.

The median time from an intent's arrival to its first applied objective was 3.0 simulated seconds (M17: 4.0).
Reflect is not on that path, and the difference was not analysed.

| `M18-benchmark.csv` (dev, 200 instances) | Intents | With the fix | `m16_tqc` | Difference [95 %] |
|---|---|---|---|---|
| **all families (registered)** | 265 | 0.8878 | 0.8871 | **+0.0007 [−0.0005, +0.0024]: "non-inferior"** |
| F1 | 60 | 0.9851 | 0.9822 | +0.0029 [0.0, +0.0091] |
| F2 | 40 | 0.9954 | 0.9943 | +0.0011 [+0.0006, +0.0017] |
| F3 | 40 | 0.9177 | 0.9177 | 0.0 [0.0, 0.0] |
| F4 | 85 | 0.7018 | 0.7021 | −0.0003 [−0.0028, +0.0019] |
| F5 | 40 | 0.9998 | 0.9997 | +0.0001 [0.0, +0.0002] |

The guards fired on none of the benchmark's 265 parse steps (`M18-summary.csv`, "guards fired"), so the benchmark
measures reflect by rule against the LLM's reflect. It joins the evidence figure as **C36**: the orange square in
the last panel of [M15-evidence.png](img/M15-evidence.png), with its interval far above the −0.02 tick.

## 6. Choices and simplifications

- **Code after the model, not a different model.** Souhail asked whether a Large Telecom Model would do better. M17's
  errors were behaviour against our label rules and a number comparison, not missing telecom knowledge, so the fix
  is code, and the model question was measured instead of argued.
  - Rejected: a prompt change (it would need re-tuning on spent sets) and a larger model (M09i: the remote model
    made the same choices).
  - The answer the data gives: the telecom fine-tune is no better raw, and the guards help it as much as qwen3:8b.
- **Each guard applies a label rule.** G1–G3 are rules 2, 4, 5, 8, 9 and 11, as closed word lists, so they ask back
  more often than a person would. Two additions were made for M18, before any new sentence was fetched (DECISIONS,
  the M18 build line): G2 also fires on "upload", which rule 9's list lacks but which is a rate for the uplink; and
  rule 8 got its French forms and inflections ("temps réel", "faible latence", "robotiques"…), so that an
  inflection never turns a right reply into a question.
  - "upstream" used as context fires G2 (M17's m17-05 has one).
  - A priority stated with "privilégier" or "prefer" is dropped by G3, because these are not rule-2 words. The
    operator sees the objective in demo mode, but nothing tells them a priority was dropped.
  - Rejected: an LLM judge for the same checks, which would bring back the kind of error it is meant to catch.
- **G3 before G1.** An invented priority on an unnamed slice is dropped, not asked about: asking which slice for a
  priority nobody stated would be a strange question.
- **Reflect by rule, with no symmetric override.** The obvious fix was a second override: "done" with a target missed
  becomes "revise". With both overrides, the model's answer would have no effect, so the call was removed. This saves
  one LLM call per intent and revision. `REFLECT_SYSTEM` stays in `agent/prompts.py` for M17's record.
- **One scoring for both arms.** The guarded arm is `grounding` applied to the recorded raw replies. It is the same
  function, tested equal to the online path, and it compares the arms on the same replies instead of two samples of
  a nondeterministic server.
- **The fresh set came out smaller than planned.** It holds 34 items instead of about 40, and 2 of them are labelled
  understood, so the "none lost" half of A′ is tested by the regression, not by the set. Most outside requests ask
  for what the objective can't hold (device counts, uplink, per-application shares). The out-of-scope cap of 1/2
  only limits how many of those get in.
- **The telecom model was converted by us.** The OTel weights ship as PyTorch files. They were converted to
  Q4_K_M (qwen3:8b's quantisation) in llama.cpp's pinned container, with no network, and given qwen3:8b's template
  and parameters, so the two models differ only in their weights.
  - The comparison covers the parse step only: the plan step's tool calls were not run with OTel.
  - It is in English only, since the model is.
  - Another quantisation could behave differently.
- **Every scored call on the GPU.** This rule came from the OTel smoke check, where the CPU run differed from the GPU
  run. Without it, a repeat could silently change hardware halfway through a set.
- **The benchmark is dev, paired with M16's runs.** The question is whether the fix costs anything on the instances
  the champion was chosen on, not a new held-out claim.
- **What the guards cannot see.** These limits stay:
  - a requirement with no field dropped: m18-29's devices, m17-18's reliability with OTel;
  - a number dropped: OTel's t12 drops URLLC's 12 Mb/s;
  - a number put on the wrong slice when both slices are named;
  - "le reste du temps" names best effort to G1;
  - "a priori", "low priority" and "no priority" contain "priori", so G3 keeps an invented priority there.
- **What a real system would do.** Make the contract explicit: a parser constrained to a grammar of what the
  objective can hold, and a confirmation that restates what was kept and what was dropped. With a list of the
  operator's own vocabulary instead of rule 4's closed list.

## 7. Questions to check understanding

1. **Why can't the verifier catch a silent wrong, and why can the guards?**
   The verifier checks the objective against the cell (bounds, feasibility, guarantees in force) and never sees the
   text. A slice guessed or a priority invented gives legal values. The guards compare the facts with the text: a
   slice used but not named, an uplink word, a priority with no priority word.
2. **Why does G3 run before G1?**
   So an invented priority on a slice the text doesn't name is dropped rather than asked about. Otherwise the
   operator would be asked "which slice?" about a priority they never stated.
3. **A′ reads "guards help". Why is its "none lost" half weak on this set, and where is it tested?**
   A guard can only lose a right reply on an intent labelled understood. The set has one uncontested such intent,
   m18-03, and the model asked back on it with and without the guards. That half is tested by the regression: 365
   recorded understood replies (M08b tune and held-out, M17, M09f, M17 Part B), 239 of them labelled, and none of
   those went from right to wrong.
4. **Why was reflect's LLM call removed instead of adding the missing override?**
   With overrides on both sides ("revise" with every target met → done, "done" with a target missed → revise), the
   model's answer would never change the outcome. The rule is the decision; the call only cost time, and in M17 it
   made two wrong calls on paraphrased text.
5. **Does the telecom fine-tune help with these errors?**
   Not measurably. Raw, it had 3 silent wrongs on the fresh set's 29 English intents against qwen3:8b's 2, and 2
   against 2 on M17's 18. With the guards both fall to 1 (and 1 against 0). Its one extra wrong (m18-07) is the M17
   pattern, a slice guessed. These errors are behaviour against the label rules, which the guards enforce whichever
   model is used.
