"""M18: the deterministic guards on the LLM's parse (agent/parser.py grounding).

Two kinds of test:
- the guards fix what M17 found (its four uncontested silent wrongs, f4_25's invented priority);
- they leave alone every reply that is right: each `understood` label of the earlier sets, and
  every generator intent with its stated facts. A guard that broke a right reply would turn a
  correct parse into a question.
"""

import csv
from pathlib import Path

import pytest

from agent.graph import llm_parse
from agent.llm import FakeLLM
from agent.parser import grounding
from agent.schema import NOTHING_TO_DO, ParsedIntent
from eval.extraction import load_intents, score_one
from eval.generator import dev_instances, m10c_test_instances, m11b_test_instances, m13_instances, test_instances
from eval.m17 import load_general, load_paraphrases, paraphrased, sample

M17_ITEMS = Path("docs/learn/data/M17-items.csv")


def facts(priority=None, embb=None, urllc=None, be=None, lat=None, dur=None) -> ParsedIntent:
    return ParsedIntent(understood=True, clarification=None, priority=priority,
                        min_thr_mbps={"embb": embb, "urllc": urllc, "be": be}, max_latency_ms=lat, duration_s=dur)


def as_facts(expected) -> ParsedIntent:
    return expected if isinstance(expected, ParsedIntent) else ParsedIntent.model_validate(expected)


# ---------------------------------------------------------------- what M17 found


def m17_silent_wrongs() -> list[dict]:
    return [row for row in csv.DictReader(M17_ITEMS.open()) if row["kind"] == "silent_wrong" and row["contested"] == "False"]


def test_m17_has_four_uncontested_silent_wrongs() -> None:
    assert [row["id"] for row in m17_silent_wrongs()] == ["m17-15", "m17-20", "m17-25", "m17-27"]


@pytest.mark.parametrize("row", m17_silent_wrongs(), ids=lambda row: row["id"])
def test_each_m17_silent_wrong_becomes_right(row) -> None:
    labels = {r["id"]: r["expected"] for r in load_general()}
    guarded, fired = grounding(ParsedIntent.model_validate_json(row["got_first"]), row["text"])
    assert fired and score_one(labels[row["id"]], guarded)["correct"]


def test_which_guard_fixes_which_m17_item() -> None:
    fired = {row["id"]: grounding(ParsedIntent.model_validate_json(row["got_first"]), row["text"])[1]
             for row in m17_silent_wrongs()}
    assert fired == {"m17-15": ["G3"], "m17-20": ["G2"], "m17-25": ["G2"], "m17-27": ["G1"]}


def test_the_contested_m17_silent_wrongs_stay_wrong() -> None:
    """m17-11 ("10,000 users") and m17-14 ("high reliability") ask for something no field holds (rule 10); the
    guards can't see that. m17-14 loses its invented priority but keeps a bound on a named URLLC."""
    labels = {r["id"]: r["expected"] for r in load_general()}
    rows = {row["id"]: row for row in csv.DictReader(M17_ITEMS.open()) if row["contested"] == "True"}
    out = {i: grounding(ParsedIntent.model_validate_json(r["got_first"]), r["text"]) for i, r in rows.items()}
    assert {i: fired for i, (_, fired) in out.items()} == {"m17-11": [], "m17-14": ["G3"]}
    assert not any(score_one(labels[i], guarded)["correct"] for i, (guarded, _) in out.items())


def test_f4_25s_invented_priority_is_dropped() -> None:
    """M17 Part B: on the paraphrase "Configurer la tranche eMBB …", qwen3:8b added priority eMBB (10/10 repeats)."""
    text = "Configurer la tranche eMBB pendant 3 minutes, permettant un débit minimum de 28 Mbps."
    stated = facts(embb=28.0, dur=180.0)
    guarded, fired = grounding(stated.model_copy(update={"priority": "embb"}), text)
    assert guarded == stated and fired == ["G3"]


# ---------------------------------------------------------------- what they must leave alone


def understood_labels() -> list[tuple[str, str, dict]]:
    rows = [*load_intents("tune"), *load_intents("heldout"), *[r for r in load_general() if not r.get("contested")]]
    return [(r["id"], r["text"], r["expected"]) for r in rows if r["expected"]["understood"]]


def test_every_understood_label_passes_unchanged() -> None:
    labels = understood_labels()
    assert len(labels) > 20
    assert [i for i, t, e in labels if grounding(as_facts(e), t) != (as_facts(e), [])] == []


def test_every_generator_intent_passes_unchanged() -> None:
    """The dev benchmark and the test splits: a guard that fired here would change scored loop runs."""
    instances = [*dev_instances(), *test_instances(), *m10c_test_instances(), *m11b_test_instances(), *m13_instances()]
    pairs = [(i.text, as_facts(i.expected)) for inst in instances for i in inst.intents]
    assert len(pairs) > 265
    assert [t for t, f in pairs if grounding(f, t) != (f, [])] == []


def test_every_m17_paraphrase_passes_unchanged() -> None:
    texts = load_paraphrases()
    pairs = [(i.text, as_facts(i.expected)) for inst in sample() for i in paraphrased(inst, texts).intents]
    assert len(pairs) == 37
    assert [t for t, f in pairs if grounding(f, t) != (f, [])] == []


# ---------------------------------------------------------------- each guard


@pytest.mark.parametrize("text", ["20 Mb/s uplink for eMBB", "eMBB uplinks: 20 Mb/s", "eMBB upstream at least 20 Mbps",
                                  "upload of 20 Mbps for the eMBB slice", "un débit montant de 20 Mb/s pour l'eMBB",
                                  "20 Mb/s en voie montante sur l'eMBB"])
def test_g2_asks_back_on_an_uplink_rate(text) -> None:
    guarded, fired = grounding(facts(embb=20.0), text)
    assert fired == ["G2"] and not guarded.understood and "uplink" in guarded.clarification


@pytest.mark.parametrize("text", ["20 Mb/s downlink for eMBB", "eMBB downstream at least 20 Mbps",
                                  "le montant garanti à l'eMBB est de 20 Mb/s", "débit descendant de 20 Mb/s pour l'eMBB"])
def test_g2_leaves_the_downlink_and_an_amount_alone(text) -> None:
    assert grounding(facts(embb=20.0), text) == (facts(embb=20.0), [])


@pytest.mark.parametrize("text", ["Prioritise URLLC with 10 Mb/s", "protéger le slice URLLC avec 10 Mb/s",
                                  "priorité à l'URLLC, 10 Mb/s", "URLLC is protected: 10 Mb/s", "favour URLLC, 10 Mb/s"])
def test_g3_keeps_a_stated_priority(text) -> None:
    stated = facts(priority="urllc", urllc=10.0)
    assert grounding(stated, text) == (stated, [])


def test_g3_drops_a_priority_made_from_a_guarantee_and_keeps_the_rest() -> None:
    text = "Our slice is used by robots that need sub-5 ms motion control and thus an URLLC guarantee."
    assert grounding(facts(priority="urllc", lat=5.0), text) == (facts(lat=5.0), ["G3"])


def test_g3_with_nothing_left_asks_what_to_change() -> None:
    guarded, fired = grounding(facts(priority="urllc"), "Guarantee URLLC.")
    assert fired == ["G3"] and not guarded.understood and guarded.clarification == NOTHING_TO_DO


@pytest.mark.parametrize("text, stated, slice_", [
    ("Guarantee 20 Mb/s for 10 minutes.", facts(embb=20.0), "eMBB"),  # a rate, no slice
    ("latency below 10 ms please", facts(lat=10.0), "URLLC"),  # a bound needs URLLC named
    ("inspections vidéo, 220 Mbps et une latence sous 15 ms", facts(embb=220.0, lat=15.0), "URLLC"),  # m17-27's shape
    ("give 10 Mb/s to gaming", facts(urllc=10.0), "URLLC"),  # rule 8: gaming names no slice
])
def test_g1_asks_which_slice_when_the_text_names_none(text, stated, slice_) -> None:
    guarded, fired = grounding(stated, text)
    assert fired == ["G1"] and not guarded.understood and f"the {slice_} slice" in guarded.clarification


@pytest.mark.parametrize("text, stated", [
    ("video at least 20 Mb/s", facts(embb=20.0)),
    ("streaming: 20 Mbps", facts(embb=20.0)),
    ("robots need latency under 5 ms", facts(lat=5.0)),
    ("real-time control: 10 Mb/s and 5 ms", facts(urllc=10.0, lat=5.0)),
    ("faible latence : 5 ms", facts(lat=5.0)),
    ("latence ultra-faible 2 ms", facts(lat=2.0)),
    ("backups get at least 5 Mb/s", facts(be=5.0)),
    ("le reste au moins 5 Mb/s", facts(be=5.0)),
    # rule 8's French forms, hyphens and inflections (README, added for M18)
    ("contrôle en temps réel : 5 ms", facts(lat=5.0)),
    ("contrôle temps-réel : 5 ms", facts(lat=5.0)),
    ("latence faible : 5 ms", facts(lat=5.0)),
    ("latence très faible : 5 ms", facts(lat=5.0)),
    ("ultra-faible latence : 2 ms", facts(lat=2.0)),
    ("tranche critique : 10 Mb/s", facts(urllc=10.0)),
    ("slice critique : 10 Mb/s", facts(urllc=10.0)),
    ("low latencies, under 5 ms", facts(lat=5.0)),
    ("robotic arms need 5 ms", facts(lat=5.0)),
    ("haut débit : 30 Mb/s", facts(embb=30.0)),
    ("haut-débit : 30 Mb/s", facts(embb=30.0)),
    ("trafic de fond : 5 Mb/s", facts(be=5.0)),
    ("back-ups: 5 Mb/s", facts(be=5.0)),
])
def test_g1_accepts_the_rule_4_words(text, stated) -> None:
    assert grounding(stated, text) == (stated, [])


def test_non_critical_does_not_name_urllc() -> None:
    assert grounding(facts(urllc=5.0), "non-critical traffic: 5 Mb/s")[1] == ["G1"]


def test_g3_runs_before_g1_so_an_invented_priority_on_an_unnamed_slice_is_dropped() -> None:
    assert grounding(facts(priority="embb", urllc=10.0), "URLLC: 10 Mb/s") == (facts(urllc=10.0), ["G3"])


def test_a_question_passes_through() -> None:
    question = ParsedIntent(understood=False, clarification="which slice?", priority=None,
                            min_thr_mbps={"embb": None, "urllc": None, "be": None}, max_latency_ms=None, duration_s=None)
    assert grounding(question, "20 Mb/s uplink") == (question, [])


# ---------------------------------------------------------------- the agent and the scorer agree


@pytest.mark.parametrize("text, reply", [
    ("Guarantee 20 Mb/s for 10 minutes.", facts(embb=20.0, dur=600.0)),
    ("URLLC 10 Mb/s uplink", facts(urllc=10.0)),
    ("URLLC guarantee 10 Mb/s", facts(priority="urllc", urllc=10.0)),
    ("Guarantee 10 Mb/s to URLLC", facts(urllc=10.0)),
])
def test_grounding_offline_equals_the_agents_parse(text, reply) -> None:
    """M18 scores the raw and the guarded arm from one reply: grounding applied afterwards must give what the
    agent's parse step gives on the same reply."""
    raw, _, _, none = llm_parse(FakeLLM([reply.model_dump_json()]), text, guards=False)
    guarded, _, _, fired = llm_parse(FakeLLM([reply.model_dump_json()]), text)
    assert none == [] and raw == reply
    assert grounding(raw, text) == (guarded, fired)
