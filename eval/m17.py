"""M17: does the agent understand operator wording it was never tuned on?

  uv run python -m eval.m17 --sheet --writers souhail ghita     paraphrase sheets, one per writer (part B)
  uv run python -m eval.m17 --check-paraphrases                 read the filled sheets, check the numbers, write the jsonl
  uv run python -m eval.m17 --transcribe                        the returned forms (m17_raw/) into m17_general.jsonl
  uv run python -m eval.m17 --calibrate                         qwen3:8b on the old tune split, once (the harness check)
  uv run python -m eval.m17 --extraction --final                part A: the blind set, scored once (5 repeats)
  uv run python -m eval.m17 --loop                              part B: 25 instances x {template, paraphrase}, LLM + RL
  uv run python -m eval.m17 --table                             the tables, from what is on disk

Every intent the agent was tested on so far was written by one author (a Claude model), who also wrote the
annotation rules and the parse prompt; the closed-loop benchmarks use one sentence template per language
(eval/generator.py `text`). M17 measures the gap with text written by people:
- A: a fresh blind set (eval/intents/m17_general.jsonl), written from eval/intents/m17_brief.md, labelled under
  frozen rules, scored once;
- B: the 37 loop intents of M09i's 25 dev instances, rewritten by the same people with the same numbers
  (eval/intents/m17_paraphrase.jsonl), replayed in the loop and paired with the template wording.
The plan, the reading rules and what is pre-registered are in docs/DECISIONS.md (M17).
Raw results: eval/results/m17/ (git-ignored). Tables: docs/learn/data/M17-*.csv.
"""

import argparse
import collections
import json
import re
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from agent.llm import DEFAULT_MODEL, OllamaClient
from agent.prompts import PARSE_VERSION
from eval.benchmark import outcome_of, play, work_of
from eval.benchmark_models import ollama
from eval.extraction import evaluate, load_intents
from eval.generator import Instance
from eval.interface_metrics import wilson
from eval.m09d import bootstrap_means, interval
from eval.m09i import PER_FAMILY, applied_objective, decision_s, median_or_blank, sample, write_csv
from eval.metrics import load_run, measure_run
from eval.spent import mark_spent, refuse_if_spent
from eval.testbed_control import CODE_DIRS, commit, guard_final
from rl.plot_safe_state import served_policy

INTENTS_DIR = Path("eval/intents")
SHEETS = INTENTS_DIR / "m17_sheets"
PARAPHRASES = INTENTS_DIR / "m17_paraphrase.jsonl"
RAW_FORMS = INTENTS_DIR / "m17_raw"
GENERAL = INTENTS_DIR / "m17_general.jsonl"
RESULTS = Path("eval/results/m17")
DATA = Path("docs/learn/data")
ITEMS_CSV, RUNS_CSV, SUMMARY_CSV = (DATA / f"M17-{n}.csv" for n in ("items", "runs", "summary"))
SLICE_NAMES = {"embb": "eMBB", "urllc": "URLLC", "be": "best effort"}

MODEL = DEFAULT_MODEL  # the served model (qwen3:8b since M04b); its digest is recorded with every result
REPEATS = 5  # as M08b and M09i
SPENT_NAME = "m17/general"
PREREG_MARK = "M17 pre-registration"  # the DECISIONS line that must be in HEAD before a scored call
M08B_HELDOUT = (19, 20)  # M08b's held-out parse score, the reference (docs/learn/M08b-eval-interface.md)
WORDINGS = ("template", "paraphrase")
CONTROLLER = "proposed"  # LLM + RL: the question is the proposed architecture
STYLES = ("free", "plain", "vague", "several", "jargon", "informal", "context", "out-of-scope")
STYLE_FR = {"libre": "free", "simple": "plain", "plusieurs": "several", "familier": "informal",
            "contexte": "context", "hors-sujet": "out-of-scope"}
# An error's kind, from the least safe to correct: a tie between kinds over the repeats goes to the less safe one.
KINDS = ("silent_wrong", "unparsable", "safe_miss", "correct")

# Spelled-out numbers a writer may use for small values (durations of 2-5 minutes, mostly). Only for the check.
WORDS = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8,
         "neuf": 9, "dix": 10, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10}


def language(template_text: str) -> str:
    """The template's language: the generator writes French as "Garantis ...", English as "Guarantee ..."."""
    return "fr" if template_text.startswith("Garantis") else "en"


def loop_intents(instances: list[Instance] | None = None) -> list[dict]:
    """The loop intents of the sample, one row each: where it sits and what it states (not its wording)."""
    rows = []
    for inst in instances if instances is not None else sample():
        for k, it in enumerate(inst.intents):
            rows.append({"key": f"{inst.name}#{k}", "instance": inst.name, "index": k,
                         "lang": language(it.text), "expected": it.expected})
    return rows


def assign(rows: list[dict], writers: list[str]) -> dict[str, str]:
    """Writer per instance, in turn, so every intent of one run has the same writer."""
    names = sorted({r["instance"] for r in rows})
    return {name: writers[n % len(writers)] for n, name in enumerate(names)}


def numbers_line(expected: dict, lang: str) -> str:
    """What one intent states, as plain numbers, without the template's sentence."""
    parts = [f"{SLICE_NAMES[s]} min {v:g} Mb/s" for s, v in expected["min_thr_mbps"].items() if v is not None]
    if expected["max_latency_ms"] is not None:
        parts.append(f"{'latence' if lang == 'fr' else 'latency'} max {expected['max_latency_ms']:g} ms")
    parts.append(f"{'durée' if lang == 'fr' else 'duration'} {expected['duration_s'] / 60:g} min")
    return "; ".join(parts)


SHEET_HEADER = """# M17 - feuille de reformulation / paraphrase sheet ({writer}). Fill m17_form.txt FIRST.
# FR : réécrivez chaque ligne avec vos mots, dans la langue indiquée, avec exactement ces nombres
#      (la durée peut s'écrire « 5 minutes », « 5 min », « 300 s »...). Chaque ligne se lit seule.
#      Ne recopiez pas la forme de la feuille : écrivez comme vous l'enverriez.
# EN : rewrite each line in your own words, in the given language, with exactly these numbers
#      (the duration may read "5 minutes", "5 min", "300 s"...). Each line stands alone.
#      Don't copy the sheet's form: write it as you would send it.
# Write your text after the last "|". Don't change the first three fields.
"""


def write_sheets(writers: list[str], folder: Path = SHEETS) -> list[Path]:
    """One sheet per writer; refuses to overwrite a sheet that exists (it may already be filled)."""
    rows = loop_intents()
    owner = assign(rows, writers)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for writer in writers:
        path = folder / f"{writer}.txt"
        if path.exists():
            raise SystemExit(f"{path} exists; move it away first (it may already be filled)")
        mine = [r for r in rows if owner[r["instance"]] == writer]
        lines = [f"{r['key']} | {r['lang']} | {numbers_line(r['expected'], r['lang'])} | " for r in mine]
        path.write_text(SHEET_HEADER.format(writer=writer) + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def read_sheet(path: Path) -> list[dict]:
    """The filled lines of one sheet: key, language and the writer's text (empty if not filled)."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, lang, _numbers, text = (part.strip() for part in line.split("|", 3))
        instance, index = key.split("#")
        out.append({"key": key, "instance": instance, "index": int(index), "writer": path.stem, "lang": lang,
                    "text": text})
    return out


def numbers_in(text: str) -> collections.Counter:
    """Every number written in the text, with how often, in digits (French comma or dot) or as a small word."""
    found = collections.Counter(float(m.replace(",", ".")) for m in re.findall(r"\d+(?:[.,]\d+)?", text))
    found.update(float(WORDS[w]) for w in re.findall(r"[a-zà-ÿ]+", text.lower()) if w in WORDS)
    return found


def missing_numbers(text: str, expected: dict) -> list[str]:
    """The stated numbers the text doesn't contain. Each stated value needs its own occurrence (a 5 ms bound and
    5 minutes need two 5s). The duration may be in minutes or seconds.
    A helper for the check, not a judge: a wording it can't read goes to a person (and the subagent check)."""
    have = numbers_in(text)

    def take(*values: float) -> bool:
        for v in values:
            if have[v] > 0:
                have[v] -= 1
                return True
        return False

    missing = [f"{SLICE_NAMES[s]} {v:g}" for s, v in expected["min_thr_mbps"].items() if v is not None and not take(v)]
    if expected["max_latency_ms"] is not None and not take(expected["max_latency_ms"]):
        missing.append(f"latency {expected['max_latency_ms']:g}")
    if not take(expected["duration_s"] / 60, expected["duration_s"]):
        missing.append(f"duration {expected['duration_s'] / 60:g} min")
    return missing


def check_paraphrases(folder: Path = SHEETS, out: Path = PARAPHRASES) -> list[str]:
    """Every loop intent paraphrased once, in its language, with its numbers. Writes the jsonl only when clean."""
    want = {r["key"]: r for r in loop_intents()}
    got = [row for path in sorted(folder.glob("*.txt")) for row in read_sheet(path)]
    problems = []
    seen = [r["key"] for r in got]
    problems += [f"{k}: missing from every sheet" for k in want if k not in seen]
    problems += [f"{k}: on more than one line" for k in sorted({k for k in seen if seen.count(k) > 1})]
    problems += [f"{k}: not a loop intent of the sample" for k in seen if k not in want]
    for r in got:
        if r["key"] not in want:
            continue
        if not r["text"]:
            problems.append(f"{r['key']} ({r['writer']}): empty")
        elif r["lang"] != want[r["key"]]["lang"]:
            problems.append(f"{r['key']} ({r['writer']}): language changed to {r['lang']}")
        else:
            problems += [f"{r['key']} ({r['writer']}): no {m} in {r['text']!r}" for m in missing_numbers(r["text"], want[r["key"]]["expected"])]
    if not problems:
        rows = sorted(got, key=lambda r: r["key"])
        out.write_text("".join(json.dumps({k: r[k] for k in ("instance", "index", "writer", "lang", "text")},
                                          ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return problems


def paraphrase_rows(path: Path = PARAPHRASES) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_paraphrases(path: Path = PARAPHRASES) -> dict[tuple[str, int], str]:
    return {(r["instance"], r["index"]): r["text"] for r in paraphrase_rows(path)}


def paraphrased(inst: Instance, texts: dict[tuple[str, int], str]) -> Instance:
    """The same instance with the writers' wording: times, expected facts, traffic and seed unchanged."""
    intents = tuple(replace(it, text=texts[(inst.name, k)]) for k, it in enumerate(inst.intents))
    return replace(inst, intents=intents)


# ---------------------------------------------------------------- part A: the blind set


def read_form(path: Path) -> list[dict]:
    """One returned form (m17_raw/<writer>.txt) as unlabelled rows. Empty lines of the form are skipped."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        number, lang, style, text = (part.strip() for part in line.split("|", 3))
        if not text:
            continue
        lang, style = lang.lower(), STYLE_FR.get(style.lower(), style.lower())
        if lang not in ("fr", "en"):
            raise SystemExit(f"{path} line {number}: language {lang!r}, expected fr or en")
        if style not in STYLES:
            raise SystemExit(f"{path} line {number}: style {style!r}, expected one of {', '.join(STYLES)}")
        rows.append({"id": f"{path.stem}-{int(number):02d}", "split": "general", "writer": path.stem, "style": style,
                     "lang": lang, "text": text, "ambiguous": None, "expected": None, "notes": ""})
    return rows


def transcribe(folder: Path = RAW_FORMS, out: Path = GENERAL) -> int:
    """Every returned form into the set, unlabelled. Refuses once a label exists: labels are never overwritten."""
    if out.exists() and any(r["expected"] is not None for r in load_general(out, labelled=False)):
        raise SystemExit(f"{out} already holds labels; edit it by hand")
    rows = [r for path in sorted(folder.glob("*.txt")) for r in read_form(path)]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def load_general(path: Path = GENERAL, labelled: bool = True) -> list[dict]:
    """The blind set; with `labelled`, refuses unless every intent has its label (the freeze comes first)."""
    rows = load_intents("general", path)
    missing = [r["id"] for r in rows if r["expected"] is None]
    if labelled and missing:
        raise SystemExit(f"{len(missing)} intents have no label yet: {', '.join(missing[:5])}...")
    return rows


def model_digest(model: str = MODEL) -> str:
    """The served model's digest, so the result names the exact weights it came from."""
    return next((m["digest"][:12] for m in ollama("/api/tags")["models"] if m["name"] == model), "unknown")


def committed_decisions() -> str:
    return subprocess.run(["git", "show", "HEAD:docs/DECISIONS.md"], capture_output=True, text=True, check=False).stdout


def guard(register: Path | None = None, spent_name: str | None = SPENT_NAME) -> str:
    """Refuse unless the set is unspent, the code is committed and the pre-registration is in HEAD. Returns the commit.
    DECISIONS itself may hold other uncommitted lines (M15's), so HEAD's copy is read, not the working tree."""
    if spent_name is not None:
        refuse_if_spent(spent_name, register)
    revision = commit()
    guard_final(revision)
    if PREREG_MARK not in committed_decisions():
        raise SystemExit(f"commit the {PREREG_MARK!r} line in docs/DECISIONS.md first: the rules come before the runs")
    return revision


def code_changed_since(revision: str) -> bool:
    """Whether the code under test differs between `revision` and HEAD. A resumed run must meet the same code;
    a docs-only commit in between doesn't matter."""
    return subprocess.run(["git", "diff", "--quiet", revision.split("+")[0], "HEAD", "--", *CODE_DIRS],
                          check=False).returncode != 0


def extraction_dir() -> Path:
    return RESULTS / "extraction"


def scored_result(result: dict, revision: str, llm=None, began: float | None = None) -> dict:
    """The scorer's result, with where it came from."""
    out = dict(result, revision=revision, model_digest=model_digest() if llm is not None else "")
    if llm is not None:
        out["usage"] = llm.usage.snapshot()
        out["wall_s"] = round(time.monotonic() - began, 1)
    return out


def extraction_final(repeats: int = REPEATS) -> None:
    """Part A, once: the rule parser as a reference, then the served model `repeats` times. A run cut short resumes
    with the missing repeats only, on the same commit; the set is marked spent when every repeat is on disk."""
    revision = guard()
    rows = load_general()
    out = extraction_dir()
    out.mkdir(parents=True, exist_ok=True)
    for path in out.glob("*.json"):
        if code_changed_since(json.loads(path.read_text())["revision"]):
            raise SystemExit(f"{path} was scored with other code; a scored set is not rescored")
    if not (out / "rules.json").exists():
        (out / "rules.json").write_text(json.dumps(scored_result(evaluate("rules", "general", rows), revision),
                                                   ensure_ascii=False, indent=1))
    for repeat in range(1, repeats + 1):
        path = out / f"{MODEL.replace(':', '_')}_r{repeat}.json"
        if path.exists():
            continue
        llm, began = OllamaClient(model=MODEL), time.monotonic()
        result = scored_result(evaluate(MODEL, "general", rows, llm=llm), revision, llm, began)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(f"{MODEL} r{repeat}: {result['correct']}/{result['n']}, median {result['latency_median_s']:.1f} s", flush=True)
    mark_spent(SPENT_NAME, out, note=f"prompt {PARSE_VERSION}, {MODEL}, {repeats} repeats")


def calibrate() -> dict:
    """The old tune split, once: the same harness must give what M08b and M09i saw (20/20). Not part of the result."""
    result = evaluate(MODEL, "tune", load_intents("tune"), llm=OllamaClient(model=MODEL))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "calibration_tune.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return result


def error_kind(item: dict) -> str:
    """What one reply did, from the least safe: a wrong objective handed to the verifier (`silent_wrong`), no valid
    JSON (`unparsable`), a question asked on an answerable intent (`safe_miss`), or right."""
    if item["correct"]:
        return "correct"
    if not item["json_valid"]:
        return "unparsable"
    return "silent_wrong" if item["got"]["understood"] else "safe_miss"


def majority(kinds: list[str]) -> str:
    """The item's kind over its repeats: the most frequent, a tie going to the less safe kind."""
    counts = collections.Counter(kinds)
    return max(counts, key=lambda k: (counts[k], -KINDS.index(k)))


# ---------------------------------------------------------------- part B: the paraphrase replay


def wording_study(wording: str) -> str:
    return f"m17_{wording}"


def side_file(inst: Instance, wording: str) -> Path:
    return work_of(inst, CONTROLLER, wording_study(wording), RESULTS) / "m17.json"


def loop(limit: int | None = None) -> None:
    """Every sampled instance, template wording then the writers', with the served policy. Resumable."""
    revision = guard(spent_name=None)  # dev instances: never scored as final, but the rules still come first
    texts = load_paraphrases()
    policy, label = served_policy()
    record = RESULTS / "policy.json"
    RESULTS.mkdir(parents=True, exist_ok=True)
    if record.exists():
        first = json.loads(record.read_text())
        if first["label"] != label:
            raise SystemExit(f"{record} names another policy than the served {label}: both wordings must meet the same one")
        if code_changed_since(first["revision"]):
            raise SystemExit(f"the code changed since the first runs ({first['revision']}): the pairs would not compare")
    else:
        record.write_text(json.dumps({"policy": str(policy), "label": label, "revision": revision}))
    llm = OllamaClient(model=MODEL)
    instances = sample(limit or PER_FAMILY)
    for n, inst in enumerate(instances, 1):
        for wording in WORDINGS:
            played = inst if wording == "template" else paraphrased(inst, texts)
            if side_file(played, wording).exists():
                continue
            before, began = llm.usage.snapshot(), time.monotonic()
            work = play(played, CONTROLLER, policy, llm, study=wording_study(wording), root=RESULTS)
            after = llm.usage.snapshot()
            usage = {k: round(after[k] - before[k], 3) for k in after}
            (work / "m17.json").write_text(json.dumps({"model": MODEL, "policy": label, "revision": revision,
                                                       "usage": usage, "wall_s": round(time.monotonic() - began, 1)}))
            print(f"[{n}/{len(instances)}] {inst.name} {wording}: {usage['calls']} calls", flush=True)


# ---------------------------------------------------------------- the tables


def item_rows(rows: list[dict] | None = None) -> list[dict]:
    """One row per intent of the blind set: its repeats' kinds, the majority, and the rule parser's verdict."""
    out = extraction_dir()
    repeats = [json.loads(p.read_text()) for p in sorted(out.glob(f"{MODEL.replace(':', '_')}_r*.json"))]
    if not repeats:
        return []
    rules = {i["id"]: i for i in json.loads((out / "rules.json").read_text())["items"]}
    labels = {r["id"]: r for r in (rows if rows is not None else load_general())}
    table = []
    for k, item in enumerate(repeats[0]["items"]):
        kinds = [error_kind(rep["items"][k]) for rep in repeats]
        row = labels[item["id"]]
        table.append({"id": item["id"], "writer": row["writer"], "style": row["style"], "lang": row["lang"],
                      "label_understood": row["expected"]["understood"], "correct_of": f"{kinds.count('correct')}/{len(kinds)}",
                      "kind": majority(kinds), "kinds": " ".join(kinds), "rules_correct": rules[item["id"]]["correct"],
                      "got_first": json.dumps(item["got"], ensure_ascii=False), "text": item["text"]})
    return table


def parse_reading(low: float, high: float) -> str:
    """Part A's pre-registered reading, against M08b's held-out interval."""
    ref_low, ref_high = wilson(*M08B_HELDOUT)
    if high < ref_low:
        return "generalisation gap"
    if low > ref_high:
        return "above M08b"
    return "comparable to M08b"


def loop_reading(low: float, high: float) -> str:
    """Part B's pre-registered reading, on the paired difference paraphrase minus template."""
    if high < 0:
        return "worse with new wording"
    if low > 0:
        return "better with new wording"
    return "not separable"


def share_row(part: str, group: str, k: int, n: int, what: str, reading: str = "") -> dict:
    low, high = wilson(k, n)
    return {"part": part, "group": group, "value": round(k / n, 4) if n else "", "low_95": round(low, 4),
            "high_95": round(high, 4), "k": k, "n": n, "what": what, "reading": reading}


def parse_summary(items: list[dict]) -> list[dict]:
    out = []
    right = sum(i["kind"] == "correct" for i in items)
    low, high = wilson(right, len(items))
    out.append(share_row("parse", "all", right, len(items), f"intents right (majority of {REPEATS})",
                         parse_reading(low, high)))
    ref = wilson(*M08B_HELDOUT)
    out.append(share_row("parse", "M08b held-out (reference)", *M08B_HELDOUT, f"interval {ref[0]:.2f}-{ref[1]:.2f}"))
    for key in ("writer", "lang", "style"):
        for value in sorted({i[key] for i in items}):
            mine = [i for i in items if i[key] == value]
            out.append(share_row("parse", f"{key}={value}", sum(i["kind"] == "correct" for i in mine), len(mine),
                                 "intents right, descriptive"))
    for kind in KINDS[:-1]:
        out.append(share_row("parse errors", kind, sum(i["kind"] == kind for i in items), len(items),
                             "intents whose majority reply was of this kind"))
    out.append(share_row("parse", "rule parser (reference)", sum(bool(i["rules_correct"]) for i in items), len(items),
                         "intents right, the regex twin"))
    return out


def run_rows() -> list[dict]:
    """One row per run and intent, both wordings, measured as every simulator run is (eval.metrics)."""
    para = paraphrase_rows() if PARAPHRASES.exists() else []
    texts = {(r["instance"], r["index"]): r["text"] for r in para}
    writers = {(r["instance"], r["index"]): r["writer"] for r in para}
    rows = []
    for inst in sample():
        for wording in WORDINGS:
            played = inst if wording == "template" else paraphrased(inst, texts) if texts else None
            if played is None or not side_file(played, wording).exists():
                continue
            work = side_file(played, wording).parent
            side = json.loads((work / "m17.json").read_text())
            measured, events = measure_run(work, played.scenario()), load_run(work)[1]
            for k, (intent, row) in enumerate(zip(played.intents, measured["intents"], strict=True)):
                rows.append({"instance": inst.name, "family": inst.family, "wording": wording, "intent": k,
                             "writer": writers.get((inst.name, k), "") if wording == "paraphrase" else "",
                             "intent_met": row["intent_met"], "reaction_s": row.get("reaction_s", ""),
                             "decision_s": decision_s(events, intent.text), "objective": applied_objective(events, intent.text),
                             "outcome": outcome_of(events, intent.text), "calls": side["usage"]["calls"],
                             "llm_s": side["usage"]["seconds"], "policy": side["policy"], "text": intent.text})
    return rows


def paired_wording(rows: list[dict], key: str = "intent_met") -> dict:
    """Paraphrase minus template, intent by intent, with M09d's cluster bootstrap by instance."""
    def per_instance(wording: str) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for r in rows:
            if r["wording"] == wording:
                out.setdefault(r["instance"], []).append(float(r[key]))  # intents in the instance's order
        return out

    template, para = per_instance("template"), per_instance("paraphrase")
    groups = [np.array(para[i]) - np.array(template[i]) for i in template if i in para and len(para[i]) == len(template[i])]
    if not groups:
        return {}
    low, high = interval(bootstrap_means(groups), 0.95)
    return {"mean_diff": round(float(np.concatenate(groups).mean()), 4), "low_95": round(low, 4),
            "high_95": round(high, 4), "instances": len(groups)}


def loop_summary(rows: list[dict]) -> list[dict]:
    out = []
    for wording in WORDINGS:
        mine = [r for r in rows if r["wording"] == wording]
        if not mine:
            continue
        outcomes = collections.Counter(r["outcome"] or "none" for r in mine)
        out.append({"part": "loop", "group": wording, "value": round(float(np.mean([r["intent_met"] for r in mine])), 4),
                    "n": len(mine), "what": f"mean intent met, {len(mine)} intents in {len({r['instance'] for r in mine})} runs",
                    "decision_median_s": median_or_blank([r["decision_s"] for r in mine]),
                    "outcomes": " ".join(f"{k}:{v}" for k, v in sorted(outcomes.items()))})
    diff = paired_wording(rows)
    if diff:
        out.append({"part": "loop, paraphrase minus template", "group": "proposed", "value": diff["mean_diff"],
                    "low_95": diff["low_95"], "high_95": diff["high_95"], "n": diff["instances"],
                    "what": f"paired intent met, cluster bootstrap over {diff['instances']} instances",
                    "reading": loop_reading(diff["low_95"], diff["high_95"])})
    chosen = {(r["wording"], r["instance"], r["intent"]): r["objective"] for r in rows}
    pairs = [(o, chosen.get(("paraphrase", i, k), "")) for (w, i, k), o in chosen.items() if w == "template"
             and ("paraphrase", i, k) in chosen]
    if pairs:
        out.append({"part": "loop, same objective applied", "group": "proposed",
                    "value": round(sum(a == b and a != "" for a, b in pairs) / len(pairs), 4), "n": len(pairs),
                    "what": f"{sum(a == b and a != '' for a, b in pairs)} of {len(pairs)} intents: the paraphrase's first "
                            f"accepted objective equals the template's ({sum(b == '' for _, b in pairs)} paraphrases "
                            f"had none applied)"})
    return out


def table() -> list[dict]:
    items = item_rows() if GENERAL.exists() else []
    runs = run_rows()
    summary = (parse_summary(items) if items else []) + loop_summary(runs)
    for path, data in ((ITEMS_CSV, items), (RUNS_CSV, runs), (SUMMARY_CSV, summary)):
        if data:
            write_csv(path, data)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheet", action="store_true", help="write one paraphrase sheet per writer")
    parser.add_argument("--writers", nargs="+", default=["souhail", "ghita"])
    parser.add_argument("--check-paraphrases", action="store_true", help="check the filled sheets, write the jsonl")
    parser.add_argument("--transcribe", action="store_true", help="the returned forms into m17_general.jsonl")
    parser.add_argument("--calibrate", action="store_true", help="the served model on the old tune split, once")
    parser.add_argument("--extraction", action="store_true", help="part A, the blind set (needs --final)")
    parser.add_argument("--final", action="store_true", help="required for part A: it is scored once")
    parser.add_argument("--loop", action="store_true", help="part B, the paraphrase replay")
    parser.add_argument("--limit", type=int, help="--loop: instances per family (default all 5)")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    if args.transcribe:
        print(f"wrote {transcribe()} intents to {GENERAL} (unlabelled)")
    if args.calibrate:
        result = calibrate()
        print(f"{MODEL} on tune: {result['correct']}/{result['n']} (M08b and M09i: 20/20)")
    if args.extraction:
        if not args.final:
            raise SystemExit("the blind set is scored once: add --final")
        extraction_final()
    if args.loop:
        loop(args.limit)
    if args.table:
        for row in table():
            print(row)
    if args.sheet:
        for path in write_sheets(args.writers):
            print(f"wrote {path} ({len(read_sheet(path))} lines)")
    if args.check_paraphrases:
        problems = check_paraphrases()
        print("\n".join(problems) if problems else f"all {len(loop_intents())} paraphrases present; wrote {PARAPHRASES}")
        if problems:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
