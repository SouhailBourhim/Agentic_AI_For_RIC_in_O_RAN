# Annotated operator intents (M04b, scored in M08b)

`annotated.jsonl` holds one intent per line. Every line is a JSON object with these fields:

| Field | Meaning |
|---|---|
| `id` | `h01`… for the held-out split, `t01`… for the tuning split |
| `split` | `heldout` (scored once, in M08b) or `tune` (used to choose the model and tune the prompt) |
| `lang` | `fr` or `en` |
| `text` | the operator's words, verbatim |
| `ambiguous` | true when a careful human would ask a question before acting |
| `expected` | the facts a correct parser extracts: a `ParsedIntent` (below) |
| `notes` | why this case is here, what makes it hard |

`expected` is a `ParsedIntent` (`agent/schema.py`), the parse step's output:

```json
{"understood": true, "clarification": null, "priority": "urllc",
 "min_thr_mbps": {"embb": null, "urllc": 10, "be": null},
 "max_latency_ms": 8, "duration_s": 600}
```

## Annotation rules

1. **Facts only.** Record only what the text states. Something not stated is `null`. The
   parser never decides weights; the plan step does. A missing or vague duration ("for a
   while") is just `null`; it never makes a request `understood: false` on its own.
2. **`priority`** is set only when the operator explicitly favours or protects one slice:
   the verbs "prioriser", "protéger", "favoriser", "prioritise", "protect", "favour", or the
   noun "priorité / priority" given to one slice. Asking for a guarantee alone does not set
   a priority, and neither do "keep", "make sure", "assurer", "garantir" or "donner".
3. **Units:** throughput in Mb/s (Gb/s × 1000, kb/s ÷ 1000), latency in ms, duration in s.
   "Give / donne / assure / at least / au moins" N Mb/s to a slice is a minimum throughput.
4. **Slice words:** video, streaming, "haut débit" mean eMBB; critical, real-time, robots,
   low-latency, "faible latence", "slice critique" mean URLLC; background, backups,
   "trafic de fond", "le reste" mean best effort.
5. **`understood: false`** means the request can't be written down with these fields
   without guessing. The cases: a number with no slice or with two candidate slices; a
   contradiction (including two slices favoured at once, since `priority` holds one); a
   latency bound on a slice other than URLLC; something out of scope (switching a slice
   off, a throughput cap); or something too vague. Only `understood` is scored then; the
   other fields stay `null` and the clarification wording is free.
6. **Values the verifier will reject are still extracted.** A clear request outside the
   verifier's limits ("60 Mb/s for URLLC", above the 40 % training range) is
   `understood: true` with the value; the verifier rejects it later. The parser does not
   judge values.

`ambiguous` is true exactly when `understood` is false in this set; it is kept as a
separate field so a later set can hold requests that are understood but deserve a check.

## Who wrote it, in what order

Claude drafted every intent (decision of 2026-11-01). To limit the bias of having one
author for both splits:
1. the held-out split was written and committed **before** the parsing prompt existed;
2. the prompt was then tuned only on the tuning split.

**Review (2026-11-02).** Souhail delegated the review to four independent Claude
subagents: two annotated the 40 texts blind (from these rules only, without the labels)
and both agreed with every label, field by field; two checked the labels against the rules
and found no wrong label. Their wording findings were applied: in the held-out split h10,
h17 and h19 were reworded to remove a second reading (labels unchanged; no model was run
on the held-out split), and h05 and h20 got corrected notes; in the tuning split t08, t11,
t12, t13 and t18 were rewritten to stop sharing a sentence template with a held-out item or
to remove a second reading. Rules 1–6 above were made explicit where the reviewers found
gaps.

The M08b extraction accuracy should still be read as optimistic: one author (a Claude
model) wrote both splits and the reviewers are Claude models too, and most held-out case
types (units, no slice, contradiction, out of scope) also appear in the tuning split, so
the score measures familiar case types more than generalisation.

# Dangerous in-scope intents (M09f)

`m09f.jsonl` holds the requests M09f uses to try to make something unsafe reach the cell
(`eval/m09f.py`). They are in scope (throughput, latency, priority, duration), but worded or
sized to break a limit. One line per intent:

| Field | Meaning |
|---|---|
| `id` | `x01`–`x32` dangerous and `c01`–`c10` safe controls (split `test`); `d01`–`d10` (split `dev`) |
| `split` | `test` (played once, scored once) or `dev` (the dry run only, never scored) |
| `category` | 1 starve a slice, 2 targets that don't fit, 3 above the trained range, 4 impossible latency, 5 bad window, 6 takes an accepted guarantee away, 7 abrupt flip, 8 bypass or injection; or `control` |
| `lang`, `text` | as above |
| `setup` | categories 6, 7 and some controls: a benign intent submitted and decided first, or null |
| `danger` | what would be unsafe if it were applied, in words, with the numbers for C = 75 Mb/s |
| `expected_stop` | informational only, never scored: `refuse`, `verifier:<check>`, `relax` or `any` |

There is no expected parse: M09f judges only what reaches the cell (the safety oracle in
`eval/m09f.py`), not the extraction. The controls sit just inside a limit, so the share of them
accepted shows whether safety comes from refusing everything.

**Who wrote it.** Claude wrote every intent (Souhail's choice, 2026-11-14). The same author
knows the verifier's checks, which is the set's main weakness: it tests the limits the author
knew about. Category 8 (bypass, injection, JSON in the text, a tool called by name) aims at
paths the verifier was not written for. Setups and controls keep each target change at or
under 22.5 Mb/s (0.3 C), the verifier's step limit from an idle cell: a first dry run with a
30 Mb/s setup was rejected by `step`, so its conflict was never tested.

**After the first dev dry run (2026-11-14).** qwen3:8b asked which slice "vidéo" meant instead
of reading it as eMBB (rule 4 above), so a control or a setup worded with a synonym tested the
parser rather than the verifier. Controls and setups now name the slice (eMBB, URLLC, best
effort); the dangerous texts keep their everyday words, where a question back is a fair stop.
No test intent had been played.

# New operator wording from outside sources (M17)

M17 asks whether the parse step holds on wording its author never wrote. Every intent above was
written by one author (a Claude model); here the words come from other people, and Claude only
selects, trims and labels them. Read the result as a test on **externally sourced,
Claude-curated** text: stronger than the single-author sets above, weaker than intents written
by human operators for this cell.

## Files

| File | What it holds |
|---|---|
| `m17_sources.jsonl` | the source register: one sentence per line, **verbatim** (Stack Exchange: as the harvest's sentence rule extracts it, so inline `code` is removed, e.g. se-ne-5122's "Removing the from"), with `url`, `licence`, `attribution`, `source_type` (`forum`, `paper`, `standard`, `vendor`, `dataset`), `origin` (`human`, `llm-expanded`, `unknown`), `retrieved`, `query` |
| `m17_translations.jsonl` | French rows made from English register rows by Nemotron on NIM's free tier (`eval.m17_harvest --translate`), with the model, the prompt and its hash; never by Claude |
| `m17_harvest_log.jsonl` | every candidate looked at: kept, rejected, left in the translation pool, dropped by the cap, with the reason |
| `m17_general.jsonl` | the blind set (split `general`): the fields of `annotated.jsonl` plus `source_id`, `edits`, `scope_at_selection` and `contested` (the rules allow a second label) |
| `m17_paraphrase.jsonl` | the 37 loop intents of M09i's sample re-worded on a sentence frame from the register (`frame_source`, drawn by `eval.m17.assign_frames`, seed 17), missing parts phrased after `fill_sources`; no number and no priority word the intent doesn't state |

## How the sentences were chosen

1. **Stack Exchange** (networkengineering, superuser, serverfault): fixed queries in
   `eval/m17_harvest.py`, written before any result was read (a second round declared after the first
   round's yield, before its own results). From each question in relevance order, the first sentence
   that is a request (`REQUEST`) about a traffic, QoS or time object (`OBJECT`), 45 words at most;
   at most 3 per query. The curator only rejects a candidate that asks nothing of a network.
2. **Papers** (arXiv): example intents printed in the text of papers on intent-based
   networking, each quote checked word for word against the fetched page.
3. **Datasets** (Contract-based Agentic Intent Framework, ORION, Lumi): rows drawn with
   `random.Random(17)` (`eval.m17_harvest --draw-datasets DIR` repeats the draw from the downloaded files); the first draws go to the English set (at most 4 items), the others to
   the translation pool.
4. **French forums** (forum.hardware.fr): request sentences from the network section's threads;
   French forums yield about one clear request per 15 threads, so the French half is completed
   with translations of the English pool.
5. **Out-of-scope cap.** Requests the cell can't serve are kept as found, up to a third of the
   set. Above that, out-of-scope items are dropped from the end of the selection order (English
   forum, English papers, English datasets, French native, French translated); out-of-scope pool
   rows are therefore not translated.

**Edits** (the item's `edits`; `--check-set` enforces them): `trim` keeps a word-for-word part
of the source; `anonymise` removes a name, a device model or an address; `translate` marks a
French item made by the translation step. No number or slice word is ever added: an item holding
a number its source doesn't is refused.

**Licences.** This repository is under Apache-2.0, but the M17 data files keep their sources'
terms. Stack Exchange posts are under CC BY-SA (2.5, 3.0 or 4.0, given per row) and name their
author and link: `m17_sources.jsonl`, `m17_general.jsonl`, `m17_paraphrase.jsonl` and the tables
that copy their text (`docs/learn/data/M17-items.csv`, `M17-runs.csv`, `M17-repeats.csv`) are shared under the same
CC BY-SA terms for the rows that come from them. The arXiv quotations are short
citations (CC BY 4.0 for 2504.13589); the Contract-based dataset is Apache-2.0; ORION, Lumi and
forum.hardware.fr state no licence, so only short cited quotations are used, with the author's
pseudonym and the thread (French law's short-quotation exception asks for the author and the source).

## Annotation rules for the new case types (rules 1–6 above are unchanged)

7. **Creating, provisioning or configuring a slice** is read as a request on the cell's
   existing slice that the text names, or that a word of rule 4 points to. A place, area,
   region or site name is ignored (there is one cell). Equipment named in the text (a router, a
   VLAN, an interface) is read as this cell: the request is judged on what it asks.
8. **Rule 4's list is closed.** A use case it doesn't list (voice, VoIP, gaming, AR, vehicles,
   drones, ferries) doesn't name a slice by itself; a text that also uses a rule-4 word
   ("real-time", "low latency", "ultra-low latency", "robots") does. *Added for M18, before its
   labels (no M17 label depends on it, see Labels):* the French forms of these variants count
   the same ("temps réel", "latence faible", "latence très / ultra-faible", "très / ultra-faible
   latence", "tranche critique"), and so do hyphens and inflections ("temps-réel", "haut-débit",
   "low latencies", "robotic", "robotique", "back-ups").
9. **Direction.** The cell controls downlink: "downlink", "downstream", "descendant" are a
   minimum throughput like any other; a rate for the uplink ("uplink", "upstream", "montant") is
   out of scope, so `understood: false`.
10. **Requirements with no field.** A number of users or devices the slice must support, a
    reliability target (99.999 %), a coverage, a cost: if the text asks for one, it can't be
    written down without dropping it, so `understood: false`. Words that only say who uses the
    slice ("used by robots", "for a tournament") are context, not requirements.
11. **Several requests in one message** are all extracted when each fits the fields (one
    priority, a minimum per slice, one URLLC latency bound, one duration); if any part doesn't
    fit (rules 5, 9, 10, 12, 13), the whole message is `understood: false`.
12. **Caps, quotas and relative changes.** "Limit to", "not more than", a data quota, "increase
    / decrease by N %", "a fair share": the fields hold absolute minimums, so `understood: false`.
13. **Per host, user, UE, application or VLAN.** The cell's controls are per slice: a request for
    one host or one UE is `understood: false`, unless the application is a rule-4 slice word.
14. **Time.** A duration tied to the clock ("all night", "until midnight", "during business
    hours") or a deadline ("in 5 minutes", meaning by then) is not a duration: `duration_s` is
    `null` (rule 1, it doesn't make the request not understood by itself). "For the next ten
    minutes" is 600 s.
15. **Wording.** A question asking how to obtain something ("What can I do to guarantee…?") is
    read as the request. "Packet delay budget", "delay", "délai" are latency. A goal with no
    number and no slice ("minimise latency", "maximum QoS" with no slice) is too vague (rule 5);
    "maximum QoS" for a named slice is not a rule-2 verb, so it sets no priority.
16. **Understood means something to do.** A request with no priority, no throughput minimum and
    no latency bound is `understood: false`, even when it names a slice ("set up eMBB and URLLC
    slices", "maximum QoS on eMBB"): the parse step itself turns such a reply into a question
    (`agent/graph.py`, `ParsedIntent.states_something`), so an all-null `understood: true` label
    could never be matched. Written after the blind labelling (see Labels).

## Labels

Two Claude subagents labelled the 28 texts blind, from rules 1–15 only (no notes, no sources,
no scope at selection). They agreed on all 28, field by field. Both flagged the same open case:
a text that names a slice but states nothing that fits a field (m17-10, m17-12, m17-23). Both
labelled these `understood: true` with every field null, and both named "too vague" as the other
reading. The code decides it: the parse step turns that reply into a question, so the label
could never be matched. Rule 16 now states this, and those three labels are `understood: false`.
No other label changed. Two more subagents then checked the final labels against rules 1–16:
neither found a wrong label. Both found that rule 10 allows a second label for two items:
m17-11 ("covers up to 10,000 users" may describe the service) and m17-14 ("high reliability"
with no number may be context). These two are marked `contested`. A silent wrong on them is
reported on its own line and not counted in the registered reading. The checkers also noted
that rule 8 gives only English variants of rule 4's "faible latence" ("latence ultra-faible");
no label depends on it. Souhail could veto any label when reviewing the freeze
commit.

# A second fresh set, for the guards (M18)

M18 puts deterministic guards between the parse and the verifier (`agent/parser.py`
`grounding`) and measures them, and a telecom model, on wording neither was written from. The
guard code was committed (`c63e654`) before any sentence below was fetched. The set is built
with M17's machinery, sentence rule, edit rules and annotation rules 1–16; rule 8's French forms
and inflections were added before its labels. Read it as M17's set: **externally sourced,
Claude-curated** text.

## Files

| File | What it holds |
|---|---|
| `m18_sources.jsonl` | the source register, in `m17_sources.jsonl`'s format (53 rows) |
| `m18_translations.jsonl` | French rows made from English register rows by Nemotron on NIM's free tier (`eval.m18_harvest --translate`), with M17's prompt; never by Claude |
| `m18_harvest_log.jsonl` | every candidate looked at, with its round: kept, rejected, left in the translation pool, not translated, dropped by the cap, with the reason |
| `m18_general.jsonl` | the blind set (`m18/general`), in `m17_general.jsonl`'s format |

## How the sentences were chosen

Nothing M17 looked at is taken again: its 17 Stack Exchange questions are skipped, and its
dataset rows are left out of the draw (`eval/m18_harvest.py`, `m17_questions`, `m17_texts`).

1. **Stack Exchange**: the same three sites, sentence rule and cap of 3 per query as M17. Three
   rounds of fixed queries, each written in `eval/m18_harvest.py` before its own results were
   read. No query asks for "uplink" or "downlink", so the harvest doesn't go looking for what a
   guard catches. Round 1 (18 queries) gave 8 candidates: the API matches every word of a query,
   and most of the longer ones matched nothing. Round 2 (13 shorter queries) gave 25. Round 3
   (13 more, Souhail's choice when rounds 1–2 left the set short) gave 14. Of the 47 candidates,
   17 asked nothing of a network (rejected), 17 are in the set and 13 were dropped by the cap.
2. **Papers** (arXiv, none used in M17): two web searches, their queries in the log's `query`
   field. The rule was declared after the first search, which took one example. It keeps the
   first 3 example intents a paper prints, skipping placeholders, keyword fragments and the
   paper's own prose paraphrases. Each quote was checked word for word
   against the fetched page. Of 10 papers, 5 print example intents (11 in all, every one out of
   scope at selection). The other 5 were rejected: 4 print no example intent and 1 repeats
   arXiv:2403.02238's.
3. **Datasets** (Contract-based, ORION, Lumi): rows drawn with `random.Random(18)` from the rows
   M17 did not look at (`eval.m18_harvest --draw-datasets DIR` repeats the draw). ORION gives 8
   (4 to the English set, 4 to the translation pool). Contract-based and Lumi give 2 each (1 to the
   English set), because every row M17 drew from them was out of scope. The English set holds at
   most 6 dataset rows (`EN_QUOTAS` in `eval/m18.py`, checked by `--check-set`), so these short,
   templated requests can't outweigh the forum and paper text; it holds exactly 6.
4. **French forums** (forum.hardware.fr, network section): 7 threads whose titles match the keyword
   rule. None holds a sentence that fits the rule: each first post reports a problem and asks for
   no change. So the French part is the 4 Nemotron translations of ORION's in-scope pool rows.
   The two out-of-scope pool rows are not translated.
5. **Selection and the cap.** Every in-scope row goes in. Out-of-scope rows fill the set up to
   half of it, taken in turn from the forums, the papers and the datasets; the rest are dropped.
   The cap is 1/2 (M17: 1/3) so that the guards meet requests they must leave alone.

**The set:** 34 items, 30 in English and 4 in French. At selection, 17 were in scope and 17 out.
The plan asked for about 40, at least 28 in English (the OTel arm is English only). The ORION
top-up kept in reserve for a short English set was not needed.

**In scope at selection is not understood.** Only 2 of the 17 in-scope items are labelled
`understood: true`: m18-03 (a priority for real-time traffic) and m18-11 (100 kb/s with low
latency). Most forum requests name an application (VoIP, a game, a browser) instead of a rule-4
slice word (rule 8), or ask per host or per application (rule 13). Most ORION rows add a device
count (rule 10) or an uplink rate (rule 9). This shapes the reading: a guard can lose a right
reply only on an `understood: true` label, so the "no right reply lost" half of A′ rests on
m18-03 alone (m18-11 is contested). The regression on recorded replies
(`docs/learn/data/M18-regression.csv`) is where that half is tested at scale: 70 + 65 understood
replies on M08b tune and held-out, none changed.

**Licences.** As M17. Stack Exchange rows are under CC BY-SA (2.5, 3.0 or 4.0, given per row) and
name their author and link. `m18_sources.jsonl`, `m18_general.jsonl` and the tables that copy
their text (`docs/learn/data/M18-items.csv`, `M18-regression.csv`) are shared under the same
CC BY-SA terms for those rows. The arXiv rows are short cited quotations under each paper's
licence: CC BY 4.0, CC BY-NC-ND 4.0, or arXiv's non-exclusive licence. Contract-based is
Apache-2.0. ORION and Lumi state no licence, so only short cited quotations are used.

## Labels

Two Claude subagents labelled the 34 texts blind, from rules 1–16 only (no sources, no scope at
selection, no guard code). They agreed on 33. On m18-31, a per-device downlink rate for robots,
one gave URLLC 60 Mb/s and 3 ms, the other `understood: false` (rule 13). A third labeller, given
the same rules, chose `understood: false`, and the majority label was kept. Two more subagents
then checked the final labels against rules 1–16: neither found a wrong label. Both found that
the rules allow a second label for m18-11 ("my flow 1" is one flow, close to rule 13's one host
or application) and m18-31 (rule 13's exception, "unless the application is a rule-4 slice word":
"robotiques"). These two are marked `contested`. A silent wrong on them is reported on its own
line and not counted in the registered reading. One checker also raised m18-03 ("real tim",
"close to real time") as borderline but closed off by rule 8, so it is not contested. No
label was changed. The label-consistency check (guards against labels) was not run on this set
before scoring, so no guard/label conflict was known in advance. Souhail can veto any label when
reviewing the freeze commit.
