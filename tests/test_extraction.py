"""M18: the extraction scorer records the reply before or after the guards, as asked.

Part A' scores the raw arm with `guards=False` and gets the guarded arm by applying grounding to
the same recorded replies; both rely on what `evaluate` stores per item.
"""

from agent.llm import FakeLLM
from agent.parser import grounding
from agent.schema import ParsedIntent
from eval.extraction import evaluate

TEXT = "URLLC guarantee 10 Mb/s"
REPLY = ParsedIntent(understood=True, clarification=None, priority="urllc",
                     min_thr_mbps={"embb": None, "urllc": 10.0, "be": None}, max_latency_ms=None, duration_s=None)
ROW = {"id": "x1", "text": TEXT, "expected": {**REPLY.model_dump(), "priority": None}}  # rule 2: no priority word


def scored(guards: bool) -> dict:
    return evaluate("fake", "x", [ROW], llm=FakeLLM([REPLY.model_dump_json()]), guards=guards)


def test_without_guards_the_models_reply_is_recorded() -> None:
    result = scored(guards=False)
    item = result["items"][0]
    assert result["guards"] is False and item["guards"] == [] and item["got"]["priority"] == "urllc"
    assert not item["correct"]  # the invented priority is a silent wrong


def test_with_guards_the_agents_reply_is_recorded() -> None:
    result = scored(guards=True)
    item = result["items"][0]
    assert result["guards"] is True and item["guards"] == ["G3"] and item["got"]["priority"] is None
    assert item["correct"]


def test_grounding_the_raw_record_gives_the_guarded_record() -> None:
    raw, guarded = scored(guards=False)["items"][0], scored(guards=True)["items"][0]
    facts, fired = grounding(ParsedIntent.model_validate(raw["got"]), raw["text"])
    assert facts.model_dump() == guarded["got"] and fired == guarded["guards"]


def test_the_rule_parser_is_never_guarded() -> None:
    result = evaluate("rules", "x", [ROW])
    assert result["guards"] is False and result["items"][0]["guards"] == []
