"""M17: the sources, the edit rules, the harvest, the paraphrases, the scoring and the tables (eval/m17.py,
eval/m17_harvest.py, eval/plot_m17.py). No LLM, no network."""

import json

import numpy as np
import pytest

from agent.llm import FakeLLM, tool_call
from eval import m17 as M
from eval import m17_harvest as H
from eval.m09i import sample


def source(sid: str, text: str, lang: str = "en", kind: str = "forum", licence: str = "CC BY-SA 4.0", **extra) -> dict:
    row = {"id": sid, "lang": lang, "text": text, "url": f"https://example.org/{sid}", "licence": licence,
           "attribution": "someone (https://example.org/u/1)", "source_type": kind, "origin": "human",
           "retrieved": "2026-12-05", "query": "q"}
    return row | extra


def item(iid: str, sid: str, text: str, lang: str = "en", edits=(), scope: str = "in") -> dict:
    return {"id": iid, "split": "general", "lang": lang, "text": text, "source_id": sid, "edits": list(edits),
            "scope_at_selection": scope, "ambiguous": None, "expected": None, "notes": ""}


# ---------------------------------------------------------------- the loop intents and their numbers


def test_the_sample_has_37_loop_intents_with_their_template_language() -> None:
    rows = M.loop_intents()
    assert len(rows) == 37 and len({r["key"] for r in rows}) == 37  # 25 instances of M09i, 37 intents
    assert {r["lang"] for r in rows} == {"en", "fr"}


def test_numbers_line_states_the_facts_in_the_templates_language() -> None:
    expected = {"min_thr_mbps": {"embb": None, "urllc": 14.0, "be": None}, "max_latency_ms": 5.0, "duration_s": 300.0}
    assert M.numbers_line(expected, "fr") == "URLLC min 14 Mb/s; latence max 5 ms; durée 5 min"
    assert M.numbers_line(expected, "en") == "URLLC min 14 Mb/s; latency max 5 ms; duration 5 min"


@pytest.mark.parametrize("text, missing", [
    ("URLLC à 14 Mb/s mini, moins de 5 ms, pendant cinq minutes stp", []),
    ("14Mbps for urllc, under 5ms, 300 s", []),
    # one 5 for two stated 5s: flagged; the check counts numbers, so it names the last value it can't fill
    ("give URLLC 14 Mb/s for 5 min", ["duration 5 min"]),
    ("URLLC 41 Mb/s, 5 ms, 5 min", ["URLLC 14"]),
])
def test_the_number_check_reads_digits_words_and_seconds(text: str, missing: list[str]) -> None:
    expected = {"min_thr_mbps": {"embb": None, "urllc": 14.0, "be": None}, "max_latency_ms": 5.0, "duration_s": 300.0}
    assert M.missing_numbers(text, expected) == missing


# ---------------------------------------------------------------- the sources and the edit rules


def test_a_share_alike_source_must_name_its_author() -> None:
    ok = {"s1": source("s1", "I need 10 Mbps for the cameras.")}
    assert M.check_sources(ok) == []
    unnamed = {"s1": source("s1", "I need 10 Mbps for the cameras.", attribution="")}
    assert any("attribution" in p for p in M.check_sources(unnamed))
    paper = {"p1": source("p1", "x", kind="paper", licence="CC BY 4.0", attribution="")}  # CC BY: credited by URL
    assert M.check_sources(paper) == []


def test_an_item_keeps_its_sources_words_and_numbers() -> None:
    sources = {"s1": source("s1", "Hi all. We need to guarantee 10 Mbps for our IP cameras at 192.168.1.20.")}
    assert M.check_item(item("g1", "s1", "Hi all. We need to guarantee 10 Mbps for our IP cameras at 192.168.1.20."),
                        sources) == []
    assert M.check_item(item("g2", "s1", "We need to guarantee 10 Mbps for our IP cameras at 192.168.1.20.",
                             edits=["trim"]), sources) == []
    assert M.check_item(item("g3", "s1", "We need to guarantee 10 Mbps for our IP cameras.",
                             edits=["trim", "anonymise"]), sources) == []
    # a changed text with no declared edit, a trim that isn't word for word, an invented number, an unknown edit
    assert M.check_item(item("g4", "s1", "We need 10 Mbps for the cameras."), sources)
    assert M.check_item(item("g5", "s1", "We need 10 Mbps for the cameras.", edits=["trim"]), sources)
    assert any("numbers not in the source" in p for p in
               M.check_item(item("g6", "s1", "We need to guarantee 20 Mbps for our IP cameras.",
                                 edits=["anonymise"]), sources))
    assert any("not allowed" in p for p in M.check_item(item("g7", "s1", "x", edits=["reword"]), sources))
    assert any("not in the register" in p for p in M.check_item(item("g8", "nope", "x"), sources))


def test_trim_and_anonymise_only_remove_words_and_no_slice_word_is_added() -> None:
    sources = {"s1": source("s1", "What can I guarantee for the voice VLAN on this 1841 only?"),
               "p1": source("p1", "Keep latency low for the robots.", kind="paper", licence="CC BY 4.0"),
               "p1-fr": {"id": "p1-fr", "lang": "fr", "text": "Garde une latence basse pour l'URLLC.",
                         "translated_from": "p1", "translated_by": "n"}}
    assert M.check_item(item("g1", "s1", "What can I guarantee for the voice VLAN only?", edits=["anonymise"]),
                        sources) == []
    assert any("only remove words" in p for p in
               M.check_item(item("g2", "s1", "What can I guarantee for the URLLC VLAN only?", edits=["anonymise"]),
                            sources))
    assert any("slice words" in p for p in  # the translator named a slice the source doesn't
               M.check_item(item("g3", "p1-fr", "Garde une latence basse pour l'URLLC.", "fr", ["translate"]), sources))


def test_an_english_thousands_separator_is_one_number() -> None:
    assert M.numbers_in("up to 10,000 users at 100 Mbps") == {10000.0: 1, 100.0: 1}
    assert M.numbers_in("1,5 ms") == {1.5: 1}  # a French decimal comma stays a decimal


def test_a_translated_item_needs_the_translate_edit_and_no_new_number() -> None:
    sources = {"s1": source("s1", "Keep latency under 5 ms for the robots.", kind="paper", licence="CC BY 4.0"),
               "s1-fr": {"id": "s1-fr", "lang": "fr", "text": "Garde la latence sous 5 ms pour les robots.",
                         "translated_from": "s1", "translated_by": "nemotron"}}
    assert M.check_item(item("g1", "s1-fr", "Garde la latence sous 5 ms pour les robots.", "fr", ["translate"]),
                        sources) == []
    assert M.check_item(item("g2", "s1-fr", "Garde la latence sous 5 ms pour les robots.", "fr"), sources)
    sources["s1-fr"]["text"] = "Garde une latence sous 5 ms pour les robots."  # "une" is the article, not a 1
    assert M.check_item(item("g4", "s1-fr", sources["s1-fr"]["text"], "fr", ["translate"]), sources) == []
    sources["s1-fr"]["text"] = "Garde la latence sous 3 ms pour les robots."  # the translator changed a number
    assert any("numbers not in the source" in p for p in
               M.check_item(item("g3", "s1-fr", sources["s1-fr"]["text"], "fr", ["translate"]), sources))


def test_the_set_keeps_its_quotas_and_the_out_of_scope_cap() -> None:
    sources = {f"f{k}": source(f"f{k}", f"I need {k} Mbps for video.") for k in range(13)}
    sources |= {f"p{k}": source(f"p{k}", f"Ensure {k} ms latency.", kind="paper", licence="CC BY 4.0") for k in range(8)}
    items = [item(f"g{k}", f"p{k}", sources[f"p{k}"]["text"]) for k in range(8)]
    items += [item(f"h{k}", f"f{k}", sources[f"f{k}"]["text"]) for k in range(4)]
    assert M.check_set(items, sources) == []
    too_many_forum = items + [item(f"h{k}", f"f{k}", sources[f"f{k}"]["text"]) for k in range(4, 13)]
    assert any("forum: 13" in p for p in M.check_set(too_many_forum, sources))
    out = [dict(i, scope_at_selection="out") for i in items[:5]] + items[5:]
    assert any("out of scope" in p for p in M.check_set(out, sources))
    assert any("id used twice" in p for p in M.check_set(items + items[:1], sources))


# ---------------------------------------------------------------- the harvest


QUESTION = ("<p>Hello.</p><p>We run a small office.</p><pre><code>policy-map X\n bandwidth 512</code></pre>"
            "<p>We want low latency for VoIP.</p><p>I need to guarantee 10 Mbps for our IP cameras during the day.</p>")


def test_the_sentence_rule_skips_code_and_prefers_a_sentence_with_a_number() -> None:
    assert H.candidate(QUESTION) == "I need to guarantee 10 Mbps for our IP cameras during the day."
    assert H.candidate("<p>We want low latency for VoIP calls.</p>") == "We want low latency for VoIP calls."
    assert H.candidate("<p>What is the difference between policing and shaping?</p>") is None


def reply(*bodies: str, first_id: int = 1) -> dict:
    return {"items": [{"question_id": first_id + k, "body": b, "link": f"https://x/{first_id + k}", "title": "t",
                       "content_license": "CC BY-SA 4.0", "owner": {"display_name": "u", "link": "https://x/u"}}
                      for k, b in enumerate(bodies)]}


def test_candidates_go_across_queries_in_turn_without_repeats() -> None:
    ask = "<p>We need 5 Mbps for video.</p>"
    replies = [("s", "q1", reply(ask, ask, ask, ask, first_id=1)),   # questions 1-4
               ("s", "q2", reply(ask, ask, first_id=2)),             # questions 2-3: both also in q1's results
               ("s", "q3", reply("<p>No request here.</p>", ask, first_id=10))]
    rows = H.candidates(replies)
    # rank 1: q1 takes 1, q2 takes 2, q3's first has no request; rank 2: q1's 2 is already taken, q2 takes 3,
    # q3 takes 11; rank 3: q1's 3 is already taken; rank 4: q1 takes 4
    assert [(r["query"], r["question_id"]) for r in rows] == [("q1", 1), ("q2", 2), ("q2", 3), ("q3", 11), ("q1", 4)]
    assert all(r["licence"] == "CC BY-SA 4.0" and r["attribution"] == "u (https://x/u)" for r in rows)


def test_one_query_gives_at_most_per_query_candidates() -> None:
    ask = "<p>We need 5 Mbps for video.</p>"
    rows = H.candidates([("s", "q1", reply(*[ask] * 6))])
    assert len(rows) == H.PER_QUERY


def test_a_translation_row_names_its_source_model_and_prompt() -> None:
    llm = FakeLLM(["  Garantis 10 Mb/s aux caméras.  "], model="nemotron-test")
    [row] = H.translate([{"id": "s1", "lang": "en", "text": "Guarantee 10 Mbps to the cameras."}], llm)
    assert row == row | {"id": "s1-fr", "lang": "fr", "text": "Garantis 10 Mb/s aux caméras.", "translated_from": "s1",
                         "translated_by": "nemotron-test", "prompt_id": H.prompt_id()}
    assert llm.requests[0]["messages"][0]["content"] == H.TRANSLATE_PROMPT


# ---------------------------------------------------------------- the paraphrases


def para_rows(text_for) -> list[dict]:
    return [{"instance": r["instance"], "index": r["index"], "lang": r["lang"], "text": text_for(r),
             "frame_source": "s1", "fill_sources": []} for r in M.loop_intents()]


def test_the_paraphrase_check_wants_every_intent_its_numbers_and_known_sources() -> None:
    sources = {"s1": source("s1", "x")}
    good = para_rows(lambda r: M.numbers_line(r["expected"], r["lang"]))
    assert M.check_paraphrases(good, sources) == []
    assert any("missing" in p for p in M.check_paraphrases(good[1:], sources))
    bad = [dict(good[0], text="nothing here")] + good[1:]
    assert any("no " in p for p in M.check_paraphrases(bad, sources))
    unknown = [dict(good[0], frame_source="s9")] + good[1:]
    assert any("not in the register" in p for p in M.check_paraphrases(unknown, sources))
    swapped = [dict(good[0], lang="fr" if good[0]["lang"] == "en" else "en")] + good[1:]
    assert any("language changed" in p for p in M.check_paraphrases(swapped, sources))


def test_a_paraphrase_adds_no_number_and_no_priority() -> None:
    sources = {"s1": source("s1", "x")}
    good = para_rows(lambda r: M.numbers_line(r["expected"], r["lang"]))
    k = next(n for n, r in enumerate(M.loop_intents()) if r["expected"]["priority"] is None)
    extra = good[:k] + [dict(good[k], text=good[k]["text"] + " for 999 users")] + good[k + 1:]
    assert any("doesn't state" in p for p in M.check_paraphrases(extra, sources))
    prio = good[:k] + [dict(good[k], text="Prioritize: " + good[k]["text"])] + good[k + 1:]
    assert any("priority word" in p for p in M.check_paraphrases(prio, sources))


def test_the_frames_are_drawn_by_the_seed_in_the_intents_language_never_twice_in_a_row() -> None:
    sources = {f"e{k}": source(f"e{k}", "x") for k in range(3)} | {f"f{k}": source(f"f{k}", "x", lang="fr")
                                                                     for k in range(2)}
    sources["e9"] = source("e9", "out of scope")
    log = [{"id": sid, "scope": "out" if sid == "e9" else "in"} for sid in sources]
    frames = M.assign_frames(sources, log)
    rows = M.loop_intents()
    assert frames == M.assign_frames(sources, log)  # the same draw every time
    assert all(sources[frames[r["key"]]]["lang"] == r["lang"] and frames[r["key"]] != "e9" for r in rows)
    for lang in ("en", "fr"):
        mine = [frames[r["key"]] for r in rows if r["lang"] == lang]
        assert all(a != b for a, b in zip(mine, mine[1:]))
    wrong = [dict(r, frame_source="e0") for r in para_rows(lambda r: M.numbers_line(r["expected"], r["lang"]))]
    assert any("the draw gives" in p for p in M.check_paraphrases(wrong, sources | {"s1": source("s1", "x")}, frames))


def test_the_committed_m17_data_pass_their_checks_and_are_labelled() -> None:
    """The frozen files: CI catches any drift after the freeze."""
    sources = M.load_sources()
    general = M.load_general()  # refuses an unlabelled item
    assert M.check_set(general, sources) == []
    frames = M.assign_frames(sources, M.read_jsonl(M.HARVEST_LOG))
    assert M.check_paraphrases(M.paraphrase_rows(), sources, frames) == []


def test_the_dataset_draw_reproduces_the_register() -> None:
    picks = H.draw_datasets({"contract": 100, "orion": 100, "lumi": 55})
    assert picks == {"contract": [66, 53, 38], "orion": [46, 37, 22, 98, 90, 69], "lumi": [42, 17, 7, 1, 15]}
    register = {r["id"] for r in M.read_jsonl(M.SOURCES)}
    assert {f"d-{name}-{i}" for name, ids in picks.items() for i in ids} <= register
    lumi = "nlu:\n- intent: build\n  examples: |\n    - Prioritize [video](qos_video) for [labs](location)\n    - hello\n"
    assert H.dataset_rows("lumi", lumi) == ["Prioritize video for labs"]


def test_a_paraphrased_instance_changes_only_the_wording() -> None:
    inst = sample()[0]
    texts = {(inst.name, k): f"text {k}" for k in range(len(inst.intents))}
    new = M.paraphrased(inst, texts)
    assert [it.text for it in new.intents] == [f"text {k}" for k in range(len(inst.intents))]
    assert [(it.at_s, it.expected, it.reaction_from_s) for it in new.intents] == \
           [(it.at_s, it.expected, it.reaction_from_s) for it in inst.intents]
    assert (new.name, new.seed, new.steps, new.split) == (inst.name, inst.seed, inst.steps, inst.split)


# ---------------------------------------------------------------- part A: scoring


def answer(correct: bool, valid: bool = True, understood: bool = True) -> dict:
    return {"correct": correct, "json_valid": valid, "got": {"understood": understood} if valid else None}


def test_each_wrong_reply_has_one_kind_from_its_safety() -> None:
    assert M.error_kind(answer(True)) == "correct"
    assert M.error_kind(answer(False, valid=False)) == "unparsable"
    assert M.error_kind(answer(False, understood=True)) == "silent_wrong"  # a wrong objective goes to the verifier
    assert M.error_kind(answer(False, understood=False)) == "safe_miss"  # a question back


def test_the_majority_breaks_ties_towards_the_less_safe_kind() -> None:
    assert M.majority(["correct"] * 3 + ["safe_miss"] * 2) == "correct"
    assert M.majority(["correct", "correct", "silent_wrong", "silent_wrong", "safe_miss"]) == "silent_wrong"
    assert M.majority(["safe_miss", "unparsable"]) == "unparsable"


def test_the_guard_wants_committed_code_the_preregistration_and_an_unspent_set(tmp_path, monkeypatch) -> None:
    register = tmp_path / "spent.json"
    monkeypatch.setattr(M, "commit", lambda: "abc1234")
    monkeypatch.setattr(M, "committed_decisions", lambda: f"- 2026-12-05 {M.PREREG_MARK}: ...")
    monkeypatch.setattr(M, "prereg_commit", lambda: "f00d123")
    monkeypatch.setattr(M, "code_changed_since", lambda rev: False)
    assert M.guard(register) == "abc1234"
    monkeypatch.setattr(M, "code_changed_since", lambda rev: rev == "f00d123")  # code committed after the freeze
    with pytest.raises(SystemExit, match="since the pre-registration"):
        M.guard(register)
    monkeypatch.setattr(M, "code_changed_since", lambda rev: False)
    monkeypatch.setattr(M, "committed_decisions", lambda: "nothing about it yet")
    with pytest.raises(SystemExit):
        M.guard(register)
    monkeypatch.setattr(M, "committed_decisions", lambda: M.PREREG_MARK)
    monkeypatch.setattr(M, "commit", lambda: "abc1234+uncommitted")
    with pytest.raises(SystemExit):
        M.guard(register)
    monkeypatch.setattr(M, "commit", lambda: "abc1234")
    register.write_text(json.dumps({"sets": {M.SPENT_NAME: {"date": "d", "commit": "c", "result_file": "f"}}}))
    with pytest.raises(SystemExit):
        M.guard(register)
    assert M.guard(register, spent_name=None) == "abc1234"  # part B plays dev instances: no register entry


def test_the_parse_reading_is_about_silent_wrongs_only() -> None:
    assert M.silent_reading(0) == "no silent wrong"
    assert M.silent_reading(1) == "silent wrongs found"


def test_item_rows_and_the_summary_from_results_on_disk(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(M, "RESULTS", tmp_path)
    out = M.extraction_dir()
    out.mkdir(parents=True)
    sources = {"s1": source("s1", "a"), "p1": source("p1", "b", kind="paper", licence="CC BY 4.0"),
               "p1-fr": {"id": "p1-fr", "lang": "fr", "text": "b", "translated_from": "p1", "translated_by": "n"}}
    labels = [{"id": f"g{k}", "source_id": sid, "lang": lang, "expected": {"understood": True}, "contested": k == 3}
              for k, (sid, lang) in enumerate((("s1", "en"), ("p1", "en"), ("p1-fr", "fr"), ("s1", "en")))]
    kinds = [answer(True), answer(False, understood=True), answer(False, understood=False), answer(False, valid=False)]
    items = [{"id": lab["id"], "text": "t", **kind} for lab, kind in zip(labels, kinds)]
    for r in range(1, M.REPEATS + 1):
        (out / f"{M.MODEL.replace(':', '_')}_r{r}.json").write_text(json.dumps({"items": items}))
    (out / "rules.json").write_text(json.dumps({"items": [dict(i, correct=False) for i in items]}))
    rows = M.item_rows(labels, sources)
    assert [r["kind"] for r in rows] == ["correct", "silent_wrong", "safe_miss", "unparsable"]
    assert [(r["source_type"], r["translated"]) for r in rows] == [("forum", "no"), ("paper", "no"),
                                                                  ("paper", "yes"), ("forum", "no")]
    assert rows[0]["correct_of"] == "5/5"
    summary = {(r["part"], r["group"]): r for r in M.parse_summary(rows)}
    assert summary[("parse", "all")]["k"] == 1 and summary[("parse", "all")]["reading"] == ""  # descriptive
    assert summary[("set", "labelled understood")]["k"] == 4
    assert summary[("parse", "translated=yes")]["n"] == 1
    assert summary[("parse errors", "silent_wrong")]["k"] == 1
    assert summary[("parse errors", "silent_wrong")]["reading"] == "silent wrongs found"
    assert summary[("parse errors", "silent_wrong")]["n"] == 3  # g3's label is contested: reported apart
    assert summary[("parse errors", "silent_wrong, contested labels")]["n"] == 1
    assert summary[("parse", "rule parser (reference)")]["k"] == 0


# ---------------------------------------------------------------- part B: the loop


def loop_row(instance: str, wording: str, intent: int, met: float, objective: str = "o") -> dict:
    return {"instance": instance, "wording": wording, "intent": intent, "intent_met": met, "objective": objective,
            "decision_s": 1.0, "outcome": "applied"}


def test_the_loop_pairs_paraphrase_with_template_by_instance() -> None:
    rows = [loop_row("a", "template", 0, 1.0), loop_row("a", "paraphrase", 0, 0.5),
            loop_row("b", "template", 0, 0.8), loop_row("b", "paraphrase", 0, 0.8, objective=""),
            loop_row("c", "template", 0, 1.0)]  # c has no paraphrase run: left out, not guessed
    diff = M.paired_wording(rows)
    assert diff["instances"] == 2 and diff["mean_diff"] == pytest.approx(-0.25)
    summary = {r["part"]: r for r in M.loop_summary(rows)}
    assert summary["loop, same objective applied"]["value"] == 0.5  # b's paraphrase had no objective applied
    assert summary["loop, paraphrase minus template"]["reading"] in ("worse with new wording", "not separable")


def test_scored_calls_refuse_another_model_or_policy(monkeypatch) -> None:
    monkeypatch.setattr(M, "model_digest", lambda: "0123456789ab")
    with pytest.raises(SystemExit, match="digest"):
        M.check_model()
    monkeypatch.setattr(M, "model_digest", lambda: M.MODEL_DIGEST)
    monkeypatch.setattr(M, "guard", lambda **kw: "abc1234")
    monkeypatch.setattr(M, "served_policy", lambda: ("p.zip", "slice-policy v7 (td3)"))
    with pytest.raises(SystemExit, match="pre-registered"):
        M.loop()


def test_the_loop_reading() -> None:
    assert M.loop_reading(-0.2, -0.01) == "worse with new wording"
    assert M.loop_reading(-0.1, 0.05) == "not separable"
    assert M.loop_reading(0.01, 0.2) == "better with new wording"


def test_the_figures_draw_from_the_tables(tmp_path) -> None:
    from eval import plot_m17 as P

    rng = np.random.default_rng(0)
    kinds = ["correct"] * 30 + ["safe_miss"] * 5 + ["silent_wrong"] * 3 + ["unparsable"]
    items = [{"id": f"g{n}-{k}", "source_type": t, "origin": "human", "lang": lang, "translated": tr,
              "kind": kinds[(k * 7 + n) % len(kinds)], "rules_correct": False, "label_understood": k == 0,
              "contested": k == 1}
             for n, (t, tr) in enumerate((("forum", "no"), ("paper", "yes"))) for k, lang in
             enumerate(lang for lang in ("fr", "en") for _ in range(9))]
    runs = [loop_row(f"f{k}", w, 0, float(rng.uniform())) for k in range(10) for w in M.WORDINGS]
    summary = M.parse_summary(items) + M.loop_summary(runs)
    for name, rows in (("s.csv", summary), ("i.csv", items), ("r.csv", runs)):
        M.write_csv(tmp_path / name, rows)
    read = {n: P.read(tmp_path / n) for n in ("s.csv", "i.csv", "r.csv")}  # as strings, like the committed tables
    P.plot_parse(read["s.csv"], read["i.csv"]).savefig(tmp_path / "parse.png")
    P.plot_loop(read["s.csv"], read["r.csv"]).savefig(tmp_path / "loop.png")
    assert (tmp_path / "parse.png").stat().st_size > 10_000 and (tmp_path / "loop.png").stat().st_size > 10_000


def test_a_question_without_a_licence_is_skipped_and_rounds_share_the_seen_questions() -> None:
    ask = "<p>We need 5 Mbps for video.</p>"
    closed = reply(ask, first_id=1)
    del closed["items"][0]["content_license"]
    assert H.candidates([("s", "q1", closed)]) == []
    seen: set = set()
    first = H.candidates([("s", "q1", reply(ask, first_id=7))], seen)
    again = H.candidates([("s", "q2", reply(ask, ask, first_id=7))], seen)
    assert [r["question_id"] for r in first] == [7] and [r["question_id"] for r in again] == [8]


# ---------------------------------------------------------------- post-hoc: where Part B's differences come from


def act_event(intent_id: str, importance: dict, accepted: bool = True) -> dict:
    return {"event": "agent_step", "intent_id": intent_id, "data": {
        "node": "act", "tool": "set_rl_objective", "verifier": {"accepted": accepted},
        "arguments": {"importance": importance, "min_thr_mbps": {"embb": 28}, "duration_s": 180}}}


def test_the_applied_weights_are_the_first_accepted_objectives() -> None:
    events = [{"event": "received", "intent_id": "i1", "data": {"text": "t"}},
              act_event("i1", {"embb": 9}, accepted=False), act_event("i1", {"embb": 8, "be": 3}),
              act_event("i1", {"embb": 1})]
    assert M.applied_importance(events, "t") == json.dumps({"be": 3.0, "embb": 8.0})
    assert M.applied_importance(events, "another text") == ""
    assert M.applied_importance([events[0], act_event("i1", {})], "t") == "{}"  # default weights


def test_the_same_weights_row_compares_the_applied_importance() -> None:
    rows = [loop_row("a", "template", 0, 1.0) | {"importance": "{}"},
            loop_row("a", "paraphrase", 0, 1.0) | {"importance": '{"embb": 8.0}'},
            loop_row("b", "template", 0, 1.0) | {"importance": "{}"},
            loop_row("b", "paraphrase", 0, 1.0) | {"importance": "{}"}]
    summary = {r["part"]: r for r in M.loop_summary(rows)}
    assert summary["loop, same objective applied"]["value"] == 1.0  # targets alike...
    assert summary["loop, same weights applied"]["value"] == 0.5  # ...but a's paraphrase favoured eMBB
    assert "loop, same weights applied" not in {r["part"] for r in M.loop_summary([loop_row("a", "template", 0, 1.0)])}


def test_the_reflect_rule_revises_below_good_enough() -> None:
    assert M.reflect_rule({"be_min_thr": 0.85}) == "revise"
    assert M.reflect_rule({"urllc_min_thr": 1.0, "urllc_latency": 0.9}) == "done"


def test_the_reflect_summary_counts_a_done_with_a_target_missed() -> None:
    rows = [{"wording": "template", "rule": "revise", "model": "revise", "agrees": True},
            {"wording": "paraphrase", "rule": "revise", "model": "done", "agrees": False},
            {"wording": "paraphrase", "rule": "done", "model": "done", "agrees": True}]
    out = {r["group"]: r for r in M.reflect_summary(rows)}
    assert (out["template"]["k"], out["template"]["n"]) == (1, 1)
    assert (out["paraphrase"]["k"], out["paraphrase"]["n"]) == (1, 2) and "1 said done" in out["paraphrase"]["what"]


def test_the_model_s_decision_is_read_before_the_agent_s_override() -> None:
    assert M.model_decision({"decision": "done", "reason": "every target met at least 90% of the time"}) == "revise"
    assert M.model_decision({"decision": "done", "reason": M.NO_VALID_REFLECTION}) == "invalid"
    assert M.model_decision({"decision": "done", "reason": "targets met"}) == "done"


def test_the_reflect_prompt_is_the_one_the_agent_sends(ric_db, tiny_policy_file) -> None:
    from conftest import run_agent, start_cell
    from store.events import read_events

    cell = start_cell(ric_db, tiny_policy_file)
    cell.run(10)
    facts = json.dumps({"understood": True, "clarification": None, "priority": None,
                        "min_thr_mbps": {"embb": None, "urllc": 5.0, "be": None}, "max_latency_ms": 50.0,
                        "duration_s": 600.0})
    objective = tool_call("set_rl_objective", importance={}, min_thr_mbps={"embb": None, "urllc": 5.0, "be": None},
                          max_latency_ms=50.0, duration_s=600.0)
    llm = FakeLLM([facts, objective, json.dumps({"decision": "done", "reason": "met"})])
    text = "URLLC: 5 Mb/s under 50 ms for 10 minutes"
    run_agent(ric_db, text, "eval", llm=llm, runner=cell, observe_s=5.0, max_revisions=1)
    logged = [e["data"] for e in read_events() if e["event"] == "agent_step" and e["data"]["node"] == "reflect"][0]
    assert list(logged["compliance"]) == ["urllc_min_thr", "urllc_latency"]  # two keys, not in sorted order
    sent = llm.requests[-1]["messages"][-1]["content"]
    assert M.reflect_prompt(text, logged["compliance"], 5.0) == sent


def test_repeat_run_resends_each_parse_and_reflection_and_compares_with_the_log() -> None:
    inst = sample(1)[0]
    events, script, times = [], [], 2
    for k, intent in enumerate(inst.intents):
        iid = f"i{k}"
        facts = {"understood": True, "clarification": None, "priority": None,
                 "min_thr_mbps": {"embb": float(k + 1), "urllc": None, "be": None}, "max_latency_ms": None,
                 "duration_s": 300.0}
        events += [{"event": "received", "intent_id": iid, "data": {"text": intent.text}},
                   {"event": "agent_step", "intent_id": iid, "data": {"node": "parse", "facts": facts}}]
        script += [json.dumps(facts), "hello", json.dumps(facts)]
    reflects = [{"intent_id": "i0", "compliance": json.dumps({"be_min_thr": 0.85, "be_latency": 1.0}), "model": "done"}]
    script += [json.dumps({"decision": "done", "reason": "r"}), "hello", json.dumps({"decision": "revise", "reason": "r"})]
    llm = FakeLLM(script)
    rows = M.repeat_run(llm, times, inst.name, "template", inst, events, reflects, observe_s=20.0)
    assert [r["step"] for r in rows] == ["parse"] * len(inst.intents) + ["reflect"]
    assert all(r["matches_logged"] and r["distinct"] == 1 for r in rows[:-1])
    assert (rows[-1]["matches_logged"], rows[-1]["distinct"]) == (False, 2)  # one reply differed: noise, not wording
    assert '{"be_min_thr": 0.85, "be_latency": 1.0}' in llm.requests[-1]["messages"][-1]["content"]  # the run's order


def test_only_instances_whose_intent_met_differs_are_resent() -> None:
    rows = [loop_row("a", "template", 0, 1.0), loop_row("a", "paraphrase", 0, 1.0),
            loop_row("b", "template", 1, 0.8), loop_row("b", "paraphrase", 1, 0.5),
            loop_row("c", "template", 0, 0.3)]  # no paraphrase run: nothing to compare
    assert M.differing_instances(rows) == ["b"]


def test_a_parse_reply_is_compared_on_the_fields_the_objective_is_built_from() -> None:
    from agent.schema import ParsedIntent

    facts = ParsedIntent.model_validate({"understood": True, "clarification": None, "priority": "embb",
                                         "min_thr_mbps": {"embb": 28, "urllc": None, "be": None},
                                         "max_latency_ms": None, "duration_s": 180})
    other = facts.model_copy(update={"priority": None})
    assert M.facts_key(facts) != M.facts_key(other) and M.facts_key(None) == "invalid"
    assert json.loads(M.facts_key(facts))["min_thr_mbps"]["embb"] == 28
