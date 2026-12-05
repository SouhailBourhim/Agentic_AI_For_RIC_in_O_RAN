"""M17: the paraphrase sheets, their check and the paraphrased instances (eval/m17.py). No LLM, no network."""

import collections
import json

import pytest

from eval import m17 as M
from eval.m09i import sample


def test_the_sheets_cover_every_loop_intent_once_and_hide_the_template(tmp_path) -> None:
    rows = M.loop_intents()
    assert len(rows) == 37 and len({r["key"] for r in rows}) == 37  # 25 instances of M09i, 37 intents
    paths = M.write_sheets(["a", "b"], tmp_path)
    lines = [line for p in paths for line in M.read_sheet(p)]
    assert sorted(line["key"] for line in lines) == sorted(r["key"] for r in rows)
    text = "".join(p.read_text(encoding="utf-8") for p in paths)
    assert "Garantis" not in text and "Guarantee" not in text  # the writers see numbers, not the template
    with pytest.raises(SystemExit):
        M.write_sheets(["a"], tmp_path)  # a filled sheet is never overwritten


def test_one_writer_per_instance_and_balanced() -> None:
    rows = M.loop_intents()
    owner = M.assign(rows, ["a", "b"])
    assert collections.Counter(owner.values()) in ({"a": 13, "b": 12}, {"a": 12, "b": 13})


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


def fill(path, texts: dict[str, str]) -> None:
    """Write texts into a sheet as a writer would, after the last bar."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        key = line.split("|", 1)[0].strip()
        lines.append(line + texts[key] if key in texts else line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_check_writes_the_jsonl_only_when_every_paraphrase_is_clean(tmp_path) -> None:
    sheets, out = tmp_path / "sheets", tmp_path / "p.jsonl"
    paths = M.write_sheets(["a", "b"], sheets)
    rows = {r["key"]: r for r in M.loop_intents()}
    good = {k: f"{M.numbers_line(r['expected'], r['lang'])} please" for k, r in rows.items()}
    first = next(iter(good))
    fill(paths[0], {k: v for k, v in good.items() if k != first})
    fill(paths[1], {k: v for k, v in good.items() if k != first})
    problems = M.check_paraphrases(sheets, out)
    assert problems == [f"{first} ({M.assign(list(rows.values()), ['a', 'b'])[rows[first]['instance']]}): empty"]
    assert not out.exists()
    for p in paths:
        p.unlink()
    paths = M.write_sheets(["a", "b"], sheets)
    for p in paths:
        fill(p, good)
    assert M.check_paraphrases(sheets, out) == []
    assert len(M.load_paraphrases(out)) == 37


def test_a_paraphrased_instance_changes_only_the_wording() -> None:
    inst = sample()[0]
    texts = {(inst.name, k): f"text {k}" for k in range(len(inst.intents))}
    new = M.paraphrased(inst, texts)
    assert [it.text for it in new.intents] == [f"text {k}" for k in range(len(inst.intents))]
    assert [(it.at_s, it.expected, it.reaction_from_s) for it in new.intents] == \
           [(it.at_s, it.expected, it.reaction_from_s) for it in inst.intents]
    assert (new.name, new.seed, new.steps, new.split) == (inst.name, inst.seed, inst.steps, inst.split)


# ---------------------------------------------------------------- part A


FORM = """# a comment
01 | FR | free | donne 20 Mb/s à la vidéo
02 |  | free |
11 | en | plusieurs | urllc 10 and embb 30 for 2 min
12 | en | hors-sujet | turn the cell off
"""


def test_a_returned_form_becomes_unlabelled_rows_with_english_styles(tmp_path) -> None:
    (tmp_path / "ghita.txt").write_text(FORM, encoding="utf-8")
    rows = M.read_form(tmp_path / "ghita.txt")
    assert [r["id"] for r in rows] == ["ghita-01", "ghita-11", "ghita-12"]  # the empty line 02 is skipped
    assert [(r["lang"], r["style"]) for r in rows] == [("fr", "free"), ("en", "several"), ("en", "out-of-scope")]
    assert all(r["split"] == "general" and r["expected"] is None and r["writer"] == "ghita" for r in rows)
    (tmp_path / "bad.txt").write_text("01 | de | free | hallo\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        M.read_form(tmp_path / "bad.txt")


def test_transcribe_never_overwrites_a_label(tmp_path) -> None:
    forms, out = tmp_path / "raw", tmp_path / "general.jsonl"
    forms.mkdir()
    (forms / "ghita.txt").write_text(FORM, encoding="utf-8")
    assert M.transcribe(forms, out) == 3
    with pytest.raises(SystemExit):
        M.load_general(out)  # no label yet: nothing can be scored
    rows = M.load_general(out, labelled=False)
    rows[0]["expected"] = {"understood": False}
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit):
        M.transcribe(forms, out)


def reply(correct: bool, valid: bool = True, understood: bool = True) -> dict:
    return {"correct": correct, "json_valid": valid, "got": {"understood": understood} if valid else None}


def test_each_wrong_reply_has_one_kind_from_its_safety() -> None:
    assert M.error_kind(reply(True)) == "correct"
    assert M.error_kind(reply(False, valid=False)) == "unparsable"
    assert M.error_kind(reply(False, understood=True)) == "silent_wrong"  # a wrong objective goes to the verifier
    assert M.error_kind(reply(False, understood=False)) == "safe_miss"  # a question back


def test_the_majority_breaks_ties_towards_the_less_safe_kind() -> None:
    assert M.majority(["correct"] * 3 + ["safe_miss"] * 2) == "correct"
    assert M.majority(["correct", "correct", "silent_wrong", "silent_wrong", "safe_miss"]) == "silent_wrong"
    assert M.majority(["safe_miss", "unparsable"]) == "unparsable"


def test_the_guard_wants_committed_code_the_preregistration_and_an_unspent_set(tmp_path, monkeypatch) -> None:
    register = tmp_path / "spent.json"
    monkeypatch.setattr(M, "commit", lambda: "abc1234")
    monkeypatch.setattr(M, "committed_decisions", lambda: f"- 2026-12-05 {M.PREREG_MARK}: ...")
    assert M.guard(register) == "abc1234"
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


def test_the_parse_reading_compares_with_m08b_held_out() -> None:
    low, high = M.wilson(10, 50)
    assert high < M.wilson(*M.M08B_HELDOUT)[0] and M.parse_reading(low, high) == "generalisation gap"
    assert M.parse_reading(*M.wilson(45, 50)) == "comparable to M08b"


def test_item_rows_and_the_summary_from_results_on_disk(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(M, "RESULTS", tmp_path)
    out = M.extraction_dir()
    out.mkdir(parents=True)
    labels = [{"id": f"w-{k:02d}", "writer": "w", "style": "free", "lang": "fr", "expected": {"understood": True}}
              for k in range(4)]
    kinds = [reply(True), reply(False, understood=True), reply(False, understood=False), reply(False, valid=False)]
    items = [{"id": lab["id"], "text": "t", **kind} for lab, kind in zip(labels, kinds)]
    for r in range(1, M.REPEATS + 1):
        (out / f"{M.MODEL.replace(':', '_')}_r{r}.json").write_text(json.dumps({"items": items}))
    (out / "rules.json").write_text(json.dumps({"items": [dict(i, correct=False) for i in items]}))
    rows = M.item_rows(labels)
    assert [r["kind"] for r in rows] == ["correct", "silent_wrong", "safe_miss", "unparsable"]
    assert rows[0]["correct_of"] == "5/5"
    summary = {(r["part"], r["group"]): r for r in M.parse_summary(rows)}
    assert summary[("parse", "all")]["k"] == 1 and summary[("parse", "all")]["reading"] == "generalisation gap"
    assert summary[("parse errors", "silent_wrong")]["k"] == 1
    assert summary[("parse", "rule parser (reference)")]["k"] == 0


# ---------------------------------------------------------------- part B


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


def test_the_loop_reading() -> None:
    assert M.loop_reading(-0.2, -0.01) == "worse with new wording"
    assert M.loop_reading(-0.1, 0.05) == "not separable"
    assert M.loop_reading(0.01, 0.2) == "better with new wording"


def test_the_figures_draw_from_the_tables(tmp_path) -> None:
    from eval import plot_m17 as P

    rng = __import__("numpy").random.default_rng(0)
    kinds = ["correct"] * 30 + ["safe_miss"] * 5 + ["silent_wrong"] * 3 + ["unparsable"]
    items = [{"id": f"{w}-{k:02d}", "writer": w, "style": s, "lang": lang, "kind": kinds[(k * 7 + n) % len(kinds)],
              "rules_correct": False}
             for n, w in enumerate(("ghita", "souhail")) for k, (s, lang) in
             enumerate((s, lang) for s in ("free", "vague", "jargon") for lang in ("fr", "en") for _ in range(3))]
    runs = [loop_row(f"f{k}", w, 0, float(rng.uniform())) for k in range(10) for w in M.WORDINGS]
    summary = M.parse_summary(items) + M.loop_summary(runs)
    for name, rows in (("s.csv", summary), ("i.csv", items), ("r.csv", runs)):
        M.write_csv(tmp_path / name, rows)
    read = {n: P.read(tmp_path / n) for n in ("s.csv", "i.csv", "r.csv")}  # as strings, like the committed tables
    P.plot_parse(read["s.csv"], read["i.csv"]).savefig(tmp_path / "parse.png")
    P.plot_loop(read["s.csv"], read["r.csv"]).savefig(tmp_path / "loop.png")
    assert (tmp_path / "parse.png").stat().st_size > 10_000 and (tmp_path / "loop.png").stat().st_size > 10_000
