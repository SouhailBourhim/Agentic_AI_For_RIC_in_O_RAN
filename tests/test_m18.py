"""M18: the fresh set's harvest (eval/m18_harvest.py, on eval/m17_harvest.py's machinery) and the scoring around the
guards (eval/m18.py). No LLM, no network: Ollama, git and the scored replies are faked."""

import json
import random
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.schema import ParsedIntent
from eval import m17
from eval import m17_harvest as M17H
from eval import m18 as E
from eval import m18_harvest as H
from eval import plot_m18
from eval.benchmark import work_of
from eval.extraction import score_one
from eval.generator import FAMILIES
from eval.m17 import read_jsonl


def ask(n: int) -> dict:
    return {"question_id": n, "body": "<p>We need 5 Mbps for video.</p>", "link": f"https://x/{n}", "title": "t",
            "content_license": "CC BY-SA 4.0", "owner": {"display_name": "u", "link": "https://x/u"}}


# ---------------------------------------------------------------- nothing M17 used comes back


def test_m17s_questions_are_read_from_its_committed_log() -> None:
    log = [{"id": "se-ne-5158", "source": "stackexchange"}, {"id": "se-su-879643", "source": "stackexchange"},
           {"id": "se-se-806821", "source": "stackexchange"}, {"id": "p01", "source": "arxiv"}]
    assert H.m17_questions(log) == {("networkengineering", 5158), ("superuser", 879643), ("serverfault", 806821)}


def test_every_stack_exchange_question_m17_looked_at_is_known() -> None:
    log = read_jsonl(H.M17_LOG)
    assert len(H.m17_questions(log)) == sum(r.get("source") == "stackexchange" for r in log) == 17


M18_QUERIES = [q for queries in H.ROUNDS for q in queries]


def test_m18s_queries_are_new_and_on_m17s_sites() -> None:
    m17 = {q for queries in M17H.ROUNDS for q in queries}
    assert not m17 & set(M18_QUERIES)
    assert len(set(M18_QUERIES)) == len(M18_QUERIES)
    assert {site for site, _ in M18_QUERIES} == set(H.SITE_IDS)


def test_no_query_goes_looking_for_what_a_guard_catches() -> None:
    assert not [q for _, q in M18_QUERIES if any(w in q for w in ("uplink", "downlink", "upload", "upstream"))]


def test_the_harvest_skips_the_questions_it_is_given_and_writes_under_its_root(tmp_path) -> None:
    for query, first in (("q1", 1), ("q2", 10)):
        reply = {"items": [ask(first), ask(first + 1)]}
        M17H.raw_path("s", query, tmp_path).write_text(json.dumps(reply))  # on disk: no network
    rows = M17H.harvest(((("s", "q1"), ("s", "q2")),), tmp_path, seen={("s", 1), ("s", 11)})
    # rank 1: q1's question 1 was seen, q2 takes 10; rank 2: q1 takes 2, q2's 11 was seen
    assert [(r["query"], r["question_id"]) for r in rows] == [("q2", 10), ("q1", 2)]
    assert [json.loads(line)["question_id"] for line in (tmp_path / "candidates.jsonl").read_text().splitlines()] == [10, 2]


# ---------------------------------------------------------------- the datasets' draw


def test_m17s_draw_is_unchanged_by_the_new_parameters() -> None:
    sizes = {"contract": 80, "orion": 100, "lumi": 50}
    rng = random.Random(M17H.DATASET_SEED)
    before = {name: rng.sample(range(sizes[name]), M17H.DATASETS[name][2]) for name in M17H.DATASETS}  # M17's code
    assert M17H.draw_datasets(sizes) == before


def test_m18s_draw_leaves_out_every_row_m17_looked_at_and_is_repeatable() -> None:
    rows = {name: [f"{name} row {i}" for i in range(n)] for name, n in (("contract", 6), ("orion", 30), ("lumi", 5))}
    seen = {"contract row 0", "contract row 1", "contract row 2", "orion row 7", "lumi row 4", "lumi row 3", "lumi row 2"}
    picks = H.draw(rows, seen)
    assert picks == H.draw(rows, seen)
    assert {n: len(p) for n, p in picks.items()} == {n: H.DRAW[n][0] for n in H.DRAW}
    assert not {rows[n][i] for n, p in picks.items() for i in p} & seen


def test_m17s_texts_match_whatever_the_spacing() -> None:
    assert H.m17_texts([{"text": "Limit  rack servers\nto 5 gbps"}]) == {"Limit rack servers to 5 gbps"}


# ---------------------------------------------------------------- the frozen set


def test_the_committed_set_passes_its_checks_with_two_contested_labels() -> None:
    assert E.check_set(E.load_general(labelled=False), E.load_sources()) == []
    items = E.load_general()
    assert sum(i["lang"] == "en" for i in items) >= E.EN_MIN
    assert {i["id"] for i in items if i["contested"]} == {"m18-11", "m18-31"}  # both checkers found a second label


def test_too_few_english_items_is_a_problem_for_the_otel_arm() -> None:
    french = [i for i in E.load_general(labelled=False) if i["lang"] == "fr"]
    assert any("English items" in p for p in E.check_set(french, E.load_sources()))


def test_the_otel_arm_scores_the_english_intents_and_qwen_the_whole_fresh_set() -> None:
    assert len(E.rows_for("m18/general")) == len(E.load_general())
    assert {r["id"] for r in E.rows_for("m18/general/otel")} == {r["id"] for r in E.load_general() if r["lang"] == "en"}
    assert {r["id"] for r in E.rows_for("m17/general/otel")} == {r["id"] for r in m17.load_general() if r["lang"] == "en"}


# ---------------------------------------------------------------- before any scored call


def test_the_guard_wants_the_preregistration_committed_and_no_code_change_since(monkeypatch) -> None:
    asked = []
    monkeypatch.setattr(E, "refuse_if_spent", asked.append)
    monkeypatch.setattr(E, "commit", lambda: "abc1234")
    monkeypatch.setattr(E, "guard_final", lambda revision: None)
    monkeypatch.setattr(E, "prereg_commit", lambda: "f00d123")
    monkeypatch.setattr(m17, "code_changed_since", lambda revision: False)
    monkeypatch.setattr(m17, "committed_decisions", lambda: "nothing about it yet")
    with pytest.raises(SystemExit, match="commit the"):
        E.guard("m18/general")
    monkeypatch.setattr(m17, "committed_decisions", lambda: f"- 2026-12-08 {E.PREREG_MARK}: ...")
    monkeypatch.setattr(m17, "code_changed_since", lambda revision: revision == "f00d123")  # code changed after it
    with pytest.raises(SystemExit, match="changed since the pre-registration"):
        E.guard("m18/general")
    monkeypatch.setattr(m17, "code_changed_since", lambda revision: False)
    assert E.guard("m18/general") == "abc1234"
    assert E.guard(None) == "abc1234"  # loop runs: no spent name, the same checks otherwise
    assert asked == ["m18/general"] * 3


def test_a_model_with_another_digest_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(m17, "model_digest", lambda model: "0123456789ab")
    with pytest.raises(SystemExit, match="pre-registered"):
        E.check_digest(E.OTEL)
    monkeypatch.setattr(m17, "model_digest", lambda model: E.DIGESTS[model])
    E.check_digest(E.OTEL)
    E.check_digest(E.MODEL)


def test_a_model_not_wholly_in_gpu_memory_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(E, "gpu_share", lambda model: 0.62)
    with pytest.raises(SystemExit, match="62% in GPU memory"):
        E.require_gpu(E.MODEL)
    monkeypatch.setattr(E, "gpu_share", lambda model: 1.0)
    assert E.require_gpu(E.MODEL) == 1.0


def test_ready_unloads_every_other_model_then_loads_this_one_on_the_gpu(monkeypatch) -> None:
    calls = []

    def fake_ollama(path: str, body: dict | None = None) -> dict:
        calls.append((path, body))
        return {"models": [{"name": E.MODEL}, {"name": E.OTEL}]} if path == "/api/ps" else {}

    class Client:
        def __init__(self, model: str) -> None:
            self.model = model

        def chat(self, messages: list[dict]) -> None:
            calls.append(("chat", self.model))

    monkeypatch.setattr(E, "ollama", fake_ollama)
    monkeypatch.setattr(E, "OllamaClient", Client)
    monkeypatch.setattr(E, "require_gpu", lambda model: calls.append(("gpu", model)))
    E.ready(E.OTEL)
    assert calls == [("/api/ps", None), ("/api/generate", {"model": E.MODEL, "keep_alive": 0}), ("chat", E.OTEL),
                     ("gpu", E.OTEL)]


def test_a_repeat_that_ends_off_the_gpu_is_not_saved_and_a_cut_run_resumes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(E, "RESULTS", tmp_path)
    monkeypatch.setattr(E, "guard", lambda name: "abc1234")
    monkeypatch.setattr(E, "check_digest", lambda model: None)
    monkeypatch.setattr(E, "rows_for", lambda name: [{"id": "x", "text": "t"}])
    monkeypatch.setattr(E, "ready", lambda model: None)
    monkeypatch.setattr(m17, "model_digest", lambda model: E.DIGESTS[model])
    monkeypatch.setattr(m17, "code_changed_since", lambda revision: False)

    class Usage:
        def snapshot(self) -> dict:
            return {"calls": 1}

    class Client:
        def __init__(self, model: str) -> None:
            self.usage = Usage()

    played, spent, checks = [], [], []

    def fake_evaluate(parser, split, rows, llm=None, guards=True) -> dict:
        played.append(guards)
        return {"items": [], "correct": 0, "n": 1, "latency_median_s": 1.0}

    def gpu(model: str) -> float:
        checks.append(model)
        if len(checks) == 2:
            raise SystemExit("off the GPU")
        return 1.0

    monkeypatch.setattr(E, "OllamaClient", Client)
    monkeypatch.setattr(E, "evaluate", fake_evaluate)
    monkeypatch.setattr(E, "require_gpu", gpu)
    monkeypatch.setattr(E, "mark_spent", lambda name, out, note: spent.append(name))
    out = E.extraction_dir(E.SCORED["m17/general/otel"][1])
    with pytest.raises(SystemExit, match="off the GPU"):
        E.score("m17/general/otel")
    assert [p.name for p in out.glob("*.json")] == ["otel-llm_8b-q4km_r1.json"] and spent == []
    E.score("m17/general/otel")  # resumes: r1 is kept, r2 to r5 are played
    assert sorted(p.name for p in out.glob("*.json")) == [f"otel-llm_8b-q4km_r{r}.json" for r in range(1, 6)]
    assert played == [False] * 6  # raw replies only; 1 + 1 cut + 4
    assert spent == ["m17/general/otel"]
    saved = json.loads((out / "otel-llm_8b-q4km_r1.json").read_text())
    assert (saved["revision"], saved["model_digest"], saved["gpu_share"]) == ("abc1234", E.DIGESTS[E.OTEL], 1.0)


def test_a_scored_set_needs_final(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["m18", "--extraction"])
    with pytest.raises(SystemExit, match="add --final"):
        E.main()


# ---------------------------------------------------------------- the guarded arm, offline

SLICES = ("embb", "urllc", "be")


def facts(understood: bool = True, priority: str | None = None, latency: float | None = None, **thr: float) -> dict:
    return {"understood": understood, "clarification": None if understood else "which slice?", "priority": priority,
            "min_thr_mbps": {s: thr.get(s) for s in SLICES}, "max_latency_ms": latency, "duration_s": None}


def recorded(iid: str, text: str, reply: dict | None, expected: dict) -> dict:
    """One item as eval/extraction.py writes it: the raw reply, scored against its label."""
    got = None if reply is None else ParsedIntent.model_validate(reply)
    return {"id": iid, "text": text, **score_one(expected, got), "got": reply}


NOT_UNDERSTOOD = dict(facts(False), clarification=None)
CASES = [  # id, text, raw reply, label
    ("a", "Give 10 Mb/s please", facts(embb=10), NOT_UNDERSTOOD),  # a slice guessed
    ("b", "Give the video slice 10 Mb/s", facts(embb=10), facts(embb=10)),  # right, untouched
    ("c", "Keep 5 Mb/s for video", facts(priority="embb", embb=5), facts(embb=5)),  # a priority made from "keep"
    ("d", "Give video 10 Mb/s", None, facts(embb=10)),  # no valid JSON
    ("e", "Give video 10 Mb/s on the uplink", facts(embb=10), NOT_UNDERSTOOD),  # an uplink rate
]


def test_the_guarded_arm_is_grounding_applied_to_the_recorded_reply() -> None:
    items = [recorded(iid, text, reply, label) for iid, text, reply, label in CASES]
    labels = {iid: {"expected": label} for iid, _, _, label in CASES}
    assert E.kinds([items, items], labels, guarded=False) == {
        "a": ["silent_wrong"] * 2, "b": ["correct"] * 2, "c": ["silent_wrong"] * 2, "d": ["unparsable"] * 2,
        "e": ["silent_wrong"] * 2}
    assert E.kinds([items], labels, guarded=True) == {
        "a": ["correct"], "b": ["correct"], "c": ["correct"], "d": ["unparsable"], "e": ["correct"]}
    assert [E.scored(i, labels[i["id"]]["expected"], guarded=True)["guards"] for i in items] == [
        ["G1"], [], ["G3"], [], ["G2"]]
    stale = [dict(items[1], correct=False)]  # a verdict written at scoring time is not trusted: both arms re-score
    assert E.kinds([stale], labels, guarded=False) == {"b": ["correct"]}


def test_the_registered_reading_wants_fewer_silent_wrongs_and_no_right_reply_lost() -> None:
    raw = {"a": "silent_wrong", "b": "correct", "c": "silent_wrong", "d": "correct"}
    helped = dict(raw, a="correct")
    reading = E.a_prime_reading(raw, helped, set())
    assert (reading["n"], reading["raw_silent_wrongs"], reading["guarded_silent_wrongs"]) == (4, 2, 1)
    assert (reading["lost"], reading["reading"]) == ([], "guards help")
    lost = dict(helped, d="safe_miss")  # a right reply turned into a question
    assert (E.a_prime_reading(raw, lost, set())["lost"], E.a_prime_reading(raw, lost, set())["reading"]) == (
        ["d"], "not shown")
    assert E.a_prime_reading(raw, raw, set())["reading"] == "not shown"  # no fewer silent wrongs
    apart = E.a_prime_reading(raw, lost, {"d"})  # d's label is contested: out of the registered reading
    assert (apart["n"], apart["reading"]) == (3, "guards help")


def summary_item(group: str, model: str, iid: str, raw: str, guarded: str, contested: bool = False,
                 repeats: int = E.REPEATS) -> dict:
    return {"set": group, "model": model, "id": iid, "raw_kind": raw, "guarded_kind": guarded, "contested": contested,
            "raw_kinds": " ".join([raw] * repeats)}


def test_the_summary_holds_the_registered_row_for_qwen_on_the_fresh_set_only() -> None:
    items = [summary_item("m18/general", E.MODEL, "a", "silent_wrong", "correct"),
             summary_item("m18/general", E.MODEL, "b", "correct", "correct"),
             summary_item("m18/general", E.MODEL, "c", "silent_wrong", "silent_wrong", contested=True),
             summary_item("m17/general, English", E.OTEL, "d", "silent_wrong", "correct")]
    summary = E.summary_rows(items)
    registered = [r for r in summary if r["part"] == "A′ (registered)"]
    assert len(registered) == 1
    assert (registered[0]["value"], registered[0]["k"], registered[0]["n"], registered[0]["reading"]) == (
        0, 1, 2, "guards help")
    rows = {(r["part"], r["group"]): r for r in summary}
    mine = f"m18/general, {E.MODEL}"
    assert (rows[(mine, "raw: silent_wrong")]["k"], rows[(mine, "raw: silent_wrong")]["n"]) == (1, 2)  # c left out
    assert (rows[(mine, "raw: silent_wrong, contested labels")]["k"],  # c on its own line, in each arm
            rows[(mine, "guarded: silent_wrong, contested labels")]["n"]) == (1, 1)
    assert {r["part"] for r in summary} == {mine, f"m17/general, English, {E.OTEL}", "A′ (registered)"}


def test_a_cut_part_a_prime_gives_no_registered_reading() -> None:
    items = [summary_item("m18/general", E.MODEL, "a", "silent_wrong", "correct", repeats=3),
             summary_item("m18/general", E.MODEL, "b", "correct", "correct", repeats=3)]
    registered = next(r for r in E.summary_rows(items) if r["part"] == "A′ (registered)")
    assert registered["reading"] == "" and "only 3 of 5 repeats" in registered["what"]


# ---------------------------------------------------------------- the regression and the loop runs


def test_the_regression_reads_parse_steps_with_the_text_received() -> None:
    events = [
        {"event": "received", "intent_id": "i1", "data": {"text": "Give 10 Mb/s please"}},
        {"event": "agent_step", "intent_id": "i1", "data": {"node": "parse", "facts": facts(embb=10)}},
        {"event": "agent_step", "intent_id": "i1", "data": {"node": "plan", "facts": facts(embb=10)}},  # not a parse
        {"event": "received", "intent_id": "i2", "data": {"text": "Give the video slice 10 Mb/s"}},
        {"event": "agent_step", "intent_id": "i2", "data": {"node": "parse", "facts": facts(embb=10)}},
        {"event": "agent_step", "intent_id": "i2", "data": {"node": "parse", "facts": facts(False)}},  # a question
    ]
    rows, seen = E.event_changes("g", "r1", events, None)
    assert seen == 2  # understood parse steps only
    assert [(r["id"], r["guards"], r["change"]) for r in rows] == [("i1", "G1", "")]  # no label: no verdict
    rows, _ = E.event_changes("g", "r1", events, {"Give 10 Mb/s please": NOT_UNDERSTOOD})
    assert rows[0]["change"] == "wrong -> right"


def test_the_regression_totals_join_the_summary() -> None:
    total = {"set": "M08b tune", "understood_replies": 90, "changed": 2, "right_to_wrong": 0, "wrong_to_right": 1}
    row = E.regression_rows([total])[0]
    assert (row["group"], row["value"], row["n"], row["right_to_wrong"], row["wrong_to_right"]) == (
        "M08b tune", 2, 90, 0, 1)


def test_the_benchmark_reading_is_the_lower_bound_of_the_paired_difference(monkeypatch) -> None:
    base = {(f"i{k}", j): (FAMILIES[k % 2], 0.8 + 0.02 * j) for k in range(6) for j in range(3)}

    def shifted(by: float) -> dict:
        return {key: (family, met + by) for key, (family, met) in base.items()}

    monkeypatch.setattr(E, "unchecked_runs", lambda study: [])
    for new, reading in ((shifted(0.0), "non-inferior"), (shifted(-0.1), "not shown")):
        monkeypatch.setattr(E, "proposed_met", lambda study, new=new: new if study == E.BENCH_STUDY else base)
        rows = E.benchmark_rows()
        assert rows[0]["group"] == "all families" and rows[0]["reading"] == reading
        assert [r["group"] for r in rows[1:]] == list(FAMILIES[:2]) and {r["reading"] for r in rows[1:]} == {""}
        assert (rows[0]["intents"], rows[0]["instances"]) == (18, 6)
    cut = {key: value for key, value in shifted(0.0).items() if key[0] != "i5"}  # a run not played yet
    monkeypatch.setattr(E, "proposed_met", lambda study: cut if study == E.BENCH_STUDY else base)
    assert (E.benchmark_rows()[0]["complete"], E.benchmark_rows()[0]["reading"]) == (False, "")
    monkeypatch.setattr(E, "proposed_met", lambda study: shifted(0.0) if study == E.BENCH_STUDY else base)
    monkeypatch.setattr(E, "unchecked_runs", lambda study: [Path("a run cut before its GPU check")])
    assert E.benchmark_rows()[0]["reading"] == ""
    monkeypatch.setattr(E, "proposed_met", lambda study: {})
    assert E.benchmark_rows() == []


def test_b_prime_is_set_beside_m17s_difference_read_from_its_table(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(E, "LOOP", tmp_path)  # no B′ run yet
    beside = [r for r in E.loop_rows() if r["part"] == "B′ beside M17"]
    assert len(beside) == 1 and beside[0]["value"] != ""


def test_extraction_changes_list_what_a_guard_changed_and_count_understood_replies(tmp_path) -> None:
    labels = {"z1": facts(embb=10), "z2": NOT_UNDERSTOOD, "z3": facts(embb=10), "z4": facts(embb=10)}
    items = [recorded("z1", "Give 10 Mb/s please", facts(embb=10), labels["z1"]),  # right, but names no slice
             recorded("z2", "Give 10 Mb/s please", facts(False), labels["z2"]),  # a question: not counted
             recorded("z3", "Give video 10 Mb/s", None, labels["z3"]),  # no valid JSON: not counted
             recorded("z4", "Give the video slice 10 Mb/s", facts(embb=10), labels["z4"])]  # untouched
    path = tmp_path / "qwen3_8b_r1.json"
    path.write_text(json.dumps({"items": items}))
    rows, seen = E.extraction_changes("g", [path], labels)
    assert seen == 2
    assert [(r["id"], r["run"], r["guards"], r["change"], r["raw_correct"], r["guarded_correct"]) for r in rows] == [
        ("z1", "qwen3_8b_r1", "G1", "right -> wrong", True, False)]


def test_the_regression_refuses_to_run_without_the_recorded_runs(tmp_path) -> None:
    with pytest.raises(SystemExit, match="needs the recorded runs"):
        E.recorded_files(tmp_path, "qwen3_8b_r*.json")


def test_every_intent_m17s_part_b_played_has_its_stated_facts() -> None:
    expected, texts = E.loop_expectations(), m17.load_paraphrases()
    for inst in E.sample():
        for played in (inst, m17.paraphrased(inst, texts)):
            assert all("understood" in expected[intent.text] for intent in played.intents)


def test_item_rows_pair_each_arm_with_its_labels_and_keep_m17s_english_items(tmp_path, monkeypatch) -> None:
    def label(iid: str, lang: str, expected: dict) -> dict:
        return {"id": iid, "lang": lang, "expected": expected, "contested": False}

    m18_rows = [label("x1", "en", NOT_UNDERSTOOD), label("x2", "fr", facts(embb=10))]
    m17_rows = [label("y1", "en", facts(embb=10)), label("y2", "fr", facts(embb=10))]
    x1 = recorded("x1", "Give 10 Mb/s please", facts(embb=10), NOT_UNDERSTOOD)  # a guessed slice, caught by G1
    x2 = recorded("x2", "Give the video slice 10 Mb/s", facts(embb=10), facts(embb=10))
    y = [recorded(i, "Give the video slice 10 Mb/s", facts(embb=10), facts(embb=10)) for i in ("y1", "y2")]
    monkeypatch.setattr(E, "RESULTS", tmp_path / "m18")
    monkeypatch.setattr(E, "M17_REPLIES", tmp_path / "m17")
    monkeypatch.setattr(E, "load_general", lambda labelled=True: m18_rows)
    monkeypatch.setattr(m17, "load_general", lambda: m17_rows)
    for folder, model, items in ((E.extraction_dir("m18_general"), E.MODEL, [x1, x2]),
                                 (E.extraction_dir("m18_general_otel"), E.OTEL, [x1]),
                                 (E.M17_REPLIES, E.MODEL, y)):  # M17's Part A: both languages, OTel's arm not run
        folder.mkdir(parents=True)
        for r in range(1, E.REPEATS + 1):
            (folder / f"{E.tag(model)}_r{r}.json").write_text(json.dumps({"items": items}))
    rows = E.item_rows()
    assert [(r["set"], r["model"], r["id"]) for r in rows] == [
        ("m18/general", E.MODEL, "x1"), ("m18/general", E.MODEL, "x2"),
        ("m18/general, English", E.MODEL, "x1"), ("m18/general, English", E.OTEL, "x1"),  # OTel paired with qwen3:8b
        ("m17/general, English", E.MODEL, "y1")]
    assert rows[2] == dict(rows[0], set="m18/general, English")  # the same reply, not a second scoring
    assert (rows[0]["raw_kind"], rows[0]["guarded_kind"], rows[0]["guards_first"]) == ("silent_wrong", "correct", "G1")
    assert rows[0]["raw_kinds"].split() == ["silent_wrong"] * E.REPEATS
    assert (rows[1]["raw_kind"], rows[1]["guarded_kind"], rows[1]["guards_first"]) == ("correct", "correct", "")


# ---------------------------------------------------------------- loop and benchmark runs: GPU checked after each run


class FakeClient:
    def __init__(self, model: str | None = None) -> None:
        self.model = model
        self.usage = SimpleNamespace(snapshot=lambda: {"calls": 0})


def fake_play(plays: list) -> Callable:
    """Like eval/benchmark.py's play: a folder that holds a run.json is kept as it is, without playing; otherwise
    writes the run.json a real run would leave and records what was played, with which policy."""
    def play(instance, controller, policy, llm, study, root):
        work = work_of(instance, controller, study, root)
        if (work / "run.json").exists():
            return work
        work.mkdir(parents=True, exist_ok=True)
        (work / "run.json").write_text("{}")
        plays.append((instance.name, study, str(policy)))
        return work
    return play


def gpu_failing_at(k: int) -> Callable:
    checks = []

    def gpu(model: str) -> float:
        checks.append(model)
        if len(checks) == k:
            raise SystemExit("off the GPU")
        return 1.0
    return gpu


def test_a_loop_run_that_ends_off_the_gpu_is_removed_and_played_again(tmp_path, monkeypatch) -> None:
    insts, plays = [SimpleNamespace(name="f1_00", seed=1), SimpleNamespace(name="f2_00", seed=2)], []
    monkeypatch.setattr(E, "LOOP", tmp_path)
    monkeypatch.setattr(E, "guard", lambda spent_name: "abc1234")
    monkeypatch.setattr(E, "check_digest", lambda model: None)
    monkeypatch.setattr(E, "served_policy", lambda: (Path("p.zip"), m17.POLICY_LABEL))
    monkeypatch.setattr(E, "ready", lambda model: None)
    monkeypatch.setattr(E, "OllamaClient", FakeClient)
    monkeypatch.setattr(E, "sample", lambda: insts)
    monkeypatch.setattr(E, "play", fake_play(plays))
    monkeypatch.setattr(m17, "load_paraphrases", lambda: {})
    monkeypatch.setattr(m17, "paraphrased", lambda inst, texts: inst)
    monkeypatch.setattr(m17, "code_changed_since", lambda revision: False)
    monkeypatch.setattr(E, "require_gpu", gpu_failing_at(3))  # f2_00's template run ends off the GPU

    def side(inst, wording: str) -> Path:
        return m17.side_file(inst, wording, tmp_path, "m18")

    with pytest.raises(SystemExit, match="off the GPU"):
        E.loop()
    assert [side(i, w).exists() for i in insts for w in m17.WORDINGS] == [True, True, False, False]
    assert not side(insts[1], "template").parent.exists()  # removed, not kept for the next start
    cut = side(insts[1], "paraphrase").parent  # a run cut before its check: run.json, no side file
    cut.mkdir(parents=True)
    (cut / "run.json").write_text("{}")
    plays.clear()
    monkeypatch.setattr(E, "require_gpu", lambda model: 1.0)
    E.loop()
    assert plays == [("f2_00", "m18_template", "p.zip"), ("f2_00", "m18_paraphrase", "p.zip")]  # both played again
    assert all(side(i, w).exists() for i in insts for w in m17.WORDINGS)


def test_a_benchmark_run_that_ends_off_the_gpu_is_removed_and_played_again(tmp_path, monkeypatch) -> None:
    insts, plays = [SimpleNamespace(name=f"f1_0{k}", seed=k) for k in range(3)], []
    (tmp_path / E.BASE_STUDY).mkdir()
    (tmp_path / E.BASE_STUDY / "policy.json").write_text(json.dumps({"policy": str(E.BENCH_POLICY)}))
    monkeypatch.setattr(E, "BENCH_RESULTS", tmp_path)
    monkeypatch.setattr(E, "guard", lambda spent_name: "abc1234")
    monkeypatch.setattr(E, "check_digest", lambda model: None)
    monkeypatch.setattr(E, "ready", lambda model: None)
    monkeypatch.setattr(E, "OllamaClient", FakeClient)
    monkeypatch.setattr(E, "dropped", lambda: {"f1_02"})  # left out by M09b's parse check
    monkeypatch.setattr(E, "dev_instances", lambda families, limit: insts)
    monkeypatch.setattr(E, "play", fake_play(plays))
    monkeypatch.setattr(E, "require_gpu", gpu_failing_at(2))  # f1_01 ends off the GPU

    def work(inst) -> Path:
        return work_of(inst, "proposed", E.BENCH_STUDY, tmp_path)

    with pytest.raises(SystemExit, match="off the GPU"):
        E.benchmark_run()
    assert (work(insts[0]) / E.SIDE).exists() and not work(insts[1]).exists()
    assert E.unchecked_runs() == []
    plays.clear()
    monkeypatch.setattr(E, "require_gpu", lambda model: 1.0)
    E.benchmark_run()
    assert plays == [("f1_01", E.BENCH_STUDY, str(E.BENCH_POLICY))]  # f1_00 kept, f1_02 never played
    (work(insts[0]) / E.SIDE).unlink()  # as if f1_00 had been cut before its check
    assert E.unchecked_runs() == [work(insts[0])]
    plays.clear()
    E.benchmark_run()
    assert plays == [("f1_00", E.BENCH_STUDY, str(E.BENCH_POLICY))]  # removed and played again, not kept
    assert (work(insts[0]) / E.SIDE).exists() and E.unchecked_runs() == []
    (tmp_path / E.BASE_STUDY / "policy.json").write_text(json.dumps({"policy": "models/other.zip"}))
    with pytest.raises(SystemExit, match="would not compare"):
        E.benchmark_run()



def test_fired_rows_count_the_parse_steps_where_a_guard_fired(tmp_path, monkeypatch) -> None:
    def write(folder: Path, guards: list[list[str]]) -> None:
        folder.mkdir(parents=True)
        events = [{"event": "agent_step", "data": {"node": "parse", "guards": g}} for g in guards]
        events.append({"event": "agent_step", "data": {"node": "reflect", "latency_s": 0.0}})  # not a parse step
        (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")

    monkeypatch.setattr(E, "BENCH_RESULTS", tmp_path / "bench")
    monkeypatch.setattr(E, "LOOP", tmp_path / "loop")
    write(tmp_path / "bench" / E.BENCH_STUDY / "f1_00" / "proposed" / "seed1", [[], []])
    write(tmp_path / "loop" / "m18_paraphrase" / "f1_00" / "proposed" / "seed1", [["G3"], [], ["G2"], ["G3"]])
    rows = E.fired_rows()  # no template runs on disk: no row for them
    assert [(r["part"], r["group"], r["value"], r["n"]) for r in rows] == [
        ("benchmark, guards fired (descriptive)", E.BENCH_STUDY, 0, 2),
        ("B′ loop, guards fired (descriptive)", "paraphrase", 3, 4)]
    assert rows[0]["what"].endswith("none") and rows[1]["what"].endswith("G2 1, G3 2")

# ---------------------------------------------------------------- the figure


def summary_for_figure(arms: list[tuple[str, str]]) -> list[dict]:
    """M18-summary.csv's kind rows for the given (set, model) arms, as eval.m18 --table writes them (CSV strings)."""
    counts = {"raw": {"silent_wrong": 3, "unparsable": 0, "safe_miss": 1, "correct": 28},
              "guarded": {"silent_wrong": 1, "unparsable": 0, "safe_miss": 1, "correct": 30}}
    rows = [{"part": f"{group}, {model}", "group": f"{arm}: {kind}", "value": str(k / 32), "low_95": "0.0",
             "high_95": "0.2", "k": str(k), "n": "32"}
            for group, model in arms for arm in ("raw", "guarded") for kind, k in counts[arm].items()]
    return rows + [{"part": "A′ (registered)", "group": "", "value": "1", "k": "3", "n": "32", "reading": "guards help"}]


def test_the_figure_draws_the_registered_arm_first_and_skips_arms_not_run(tmp_path) -> None:
    summary = summary_for_figure([("m17/general, English", E.OTEL), ("m18/general", E.MODEL)])
    rows = plot_m18.arm_rows(summary)
    assert [r["label"] for r in rows] == ["qwen3:8b raw", "qwen3:8b + guards", "OTel-LLM raw", "OTel-LLM + guards"]
    assert [r["heading"] for r in rows][::2] == [plot_m18.GROUPS[0][1], plot_m18.GROUPS[2][1]]
    assert plot_m18.positions(rows) == [0.0, 1.0, 2.9, 3.9]  # a gap before the second group, for its heading
    out = tmp_path / "guards.png"
    fig = plot_m18.plot(summary)
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "no valid JSON" not in legend and "wrong objective (silent)" in legend  # only kinds that occur
    fig.savefig(out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
