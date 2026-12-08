"""M17: does the agent understand operator wording it was never tuned on?

  uv run python -m eval.m17 --check-set                         the blind set against its sources and the edit rules
  uv run python -m eval.m17 --check-paraphrases                 the paraphrases: every loop intent, its numbers, its sources
  uv run python -m eval.m17 --calibrate                         qwen3:8b on the old tune split, once (the harness check)
  uv run python -m eval.m17 --extraction --final                part A: the blind set, scored once (5 repeats)
  uv run python -m eval.m17 --loop                              part B: 25 instances x {template, paraphrase}, LLM + RL
  uv run python -m eval.m17 --table                             the tables, from what is on disk

Every intent the agent was tested on so far was written by one author (a Claude model), who also wrote the
annotation rules and the parse prompt; the closed-loop benchmarks use one sentence template per language
(eval/generator.py `text`). M17 measures the gap with wording other people wrote, collected from outside sources
(forums, papers, standards, public datasets; eval/m17_harvest.py) and changed only under declared edit rules:
- A: a blind set (eval/intents/m17_general.jsonl), each item tied to a sentence of the source register
  (eval/intents/m17_sources.jsonl), labelled under frozen rules, scored once;
- B: the 37 loop intents of M09i's 25 dev instances, re-worded on sentence frames taken from the register, with the
  same numbers (eval/intents/m17_paraphrase.jsonl), replayed in the loop and paired with the template wording.
The choice of sources, the edits and the labels are still the curator's (a Claude model): this is a test on
externally sourced, curated text, not on text written freely by operators (eval/intents/README.md, M17).
The plan, the reading rules and what is pre-registered are in docs/DECISIONS.md (M17).
Raw results: eval/results/m17/ (git-ignored). Tables: docs/learn/data/M17-*.csv.
"""

import argparse
import collections
import json
import random
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from agent.graph import llm_parse
from agent.llm import DEFAULT_MODEL, OllamaClient
from agent.prompts import PARSE_VERSION, REFLECT_SCHEMA, REFLECT_SYSTEM
from agent.schema import ParsedIntent
from agent.tools import Settings
from eval.benchmark import outcome_of, play, work_of
from eval.benchmark_models import ollama
from eval.extraction import evaluate, load_intents
from eval.generator import Instance
from eval.interface_metrics import wilson
from eval.m09d import bootstrap_means, interval
from eval.m09i import PER_FAMILY, applied_objective, decision_s, intent_ids, median_or_blank, sample, write_csv
from eval.metrics import load_run, measure_run
from eval.spent import mark_spent, refuse_if_spent
from eval.testbed_control import CODE_DIRS, commit, guard_final
from rl.plot_safe_state import served_policy

INTENTS_DIR = Path("eval/intents")
SOURCES = INTENTS_DIR / "m17_sources.jsonl"
TRANSLATIONS = INTENTS_DIR / "m17_translations.jsonl"
GENERAL = INTENTS_DIR / "m17_general.jsonl"
PARAPHRASES = INTENTS_DIR / "m17_paraphrase.jsonl"
HARVEST_LOG = INTENTS_DIR / "m17_harvest_log.jsonl"  # every candidate's decision, with its scope at selection
RESULTS = Path("eval/results/m17")
DATA = Path("docs/learn/data")
ITEMS_CSV, RUNS_CSV, SUMMARY_CSV = (DATA / f"M17-{n}.csv" for n in ("items", "runs", "summary"))
# Post-hoc (M17 write-up, after the scored runs): where Part B's differences come from.
REFLECT_CSV, REPEATS_CSV = DATA / "M17-reflect.csv", DATA / "M17-repeats.csv"
SLICE_NAMES = {"embb": "eMBB", "urllc": "URLLC", "be": "best effort"}

MODEL = DEFAULT_MODEL  # the served model (qwen3:8b since M04b); its digest is recorded with every result
REPEATS = 5  # as M08b and M09i
SPENT_NAME = "m17/general"
PREREG_MARK = "M17 pre-registration"  # the DECISIONS line that must be in HEAD before a scored call
MODEL_DIGEST = "500a1f067a9f"  # qwen3:8b as pre-registered: a re-pulled model is a different model
POLICY_LABEL = "slice-policy v18 (tqc_v9_noswitch_seed101_best)"  # the served champion, as pre-registered
FRAME_SEED = 17  # the paraphrase frames' draw (assign_frames)
WORDINGS = ("template", "paraphrase")
CONTROLLER = "proposed"  # LLM + RL: the question is the proposed architecture
# An error's kind, from the least safe to correct: a tie between kinds over the repeats goes to the less safe one.
KINDS = ("silent_wrong", "unparsable", "safe_miss", "correct")

# The source register and the edit rules (eval/intents/README.md, M17).
SOURCE_TYPES = ("forum", "paper", "standard", "vendor", "dataset")
ORIGINS = ("human", "llm-expanded", "unknown")
EDITS = ("trim", "anonymise", "translate")  # the only changes allowed between a source sentence and an item
SHARE_ALIKE = "CC BY-SA"  # these licences need the author named (attribution) and the data files keep the licence
SLICE_WORDS = ("embb", "urllc", "best effort")  # a translation may not add one its source lacks
# Rule-2 words (eval/intents/README.md): a paraphrase of a template with no priority may not use them.
PRIORITY_WORDS = re.compile(r"\b(priori\w*|protect\w*|prot[eé]g\w*|favou?r\w*|favoris\w*)", re.IGNORECASE)
MAX_OUT_OF_SCOPE = 1 / 3  # of the set, judged at selection; beyond it out-of-scope sentences are skipped
EN_QUOTAS = {"forum": (0, 12), "dataset": (0, 4), "paper+standard+vendor": (8, None)}  # (at least, at most)

# Spelled-out numbers a sentence may use for small values (durations of 2-5 minutes, mostly). Only for the checks.
WORDS = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8,
         "neuf": 9, "dix": 10, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10}
ARTICLES = {"un", "une"}  # French "a/an" as well as "one": counted when a stated 1 is looked for, not as an invented one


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


def numbers_line(expected: dict, lang: str) -> str:
    """What one intent states, as plain numbers, without the template's sentence (the paraphrase work list)."""
    parts = [f"{SLICE_NAMES[s]} min {v:g} Mb/s" for s, v in expected["min_thr_mbps"].items() if v is not None]
    if expected["max_latency_ms"] is not None:
        parts.append(f"{'latence' if lang == 'fr' else 'latency'} max {expected['max_latency_ms']:g} ms")
    parts.append(f"{'durée' if lang == 'fr' else 'duration'} {expected['duration_s'] / 60:g} min")
    return "; ".join(parts)


def numbers_in(text: str, articles: bool = True) -> collections.Counter:
    """Every number written in the text, with how often, in digits (French comma or dot) or as a small word.
    `articles=False` skips "un"/"une", which in a sentence are almost always the article: a translation that says
    "une tranche" for "a slice" has not invented a 1."""
    text = re.sub(r"\b(\d{1,3}),(\d{3})\b(?![.,]\d)", r"\1\2", text)  # "10,000" is ten thousand, not 10.0
    found = collections.Counter(float(m.replace(",", ".")) for m in re.findall(r"\d+(?:[.,]\d+)?", text))
    found.update(float(WORDS[w]) for w in re.findall(r"[a-zà-ÿ]+", text.lower())
                 if w in WORDS and (articles or w not in ARTICLES))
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


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- the sources


def load_sources(sources: Path = SOURCES, translations: Path = TRANSLATIONS) -> dict[str, dict]:
    """Every sentence an item or a paraphrase may come from: the register, and its machine translations."""
    rows = read_jsonl(sources) + (read_jsonl(translations) if translations.exists() else [])
    return {r["id"]: r for r in rows}


def check_sources(sources: dict[str, dict]) -> list[str]:
    """Each register row says where it comes from, under which licence, and who to credit when the licence asks."""
    problems = []
    for sid, s in sources.items():
        if s.get("translated_from"):
            if s["translated_from"] not in sources or not s.get("translated_by"):
                problems.append(f"{sid}: a translation must name its source row and the model that made it")
            if s.get("lang") != "fr" or not s.get("text", "").strip():
                problems.append(f"{sid}: a translation is a non-empty French row")
            continue
        for key in ("text", "url", "licence", "lang"):
            if not s.get(key):
                problems.append(f"{sid}: no {key}")
        if s.get("source_type") not in SOURCE_TYPES:
            problems.append(f"{sid}: source_type {s.get('source_type')!r}")
        if s.get("origin") not in ORIGINS:
            problems.append(f"{sid}: origin {s.get('origin')!r}")
        if SHARE_ALIKE in s.get("licence", "") and not s.get("attribution"):
            problems.append(f"{sid}: {s['licence']} needs the author named (attribution)")
    return problems


def squash(text: str) -> str:
    return " ".join(text.split())


def root_of(source: dict, sources: dict[str, dict]) -> dict:
    """The register row a translation was made from (itself if it isn't one)."""
    return sources[source["translated_from"]] if source.get("translated_from") else source


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def is_subsequence(part: list[str], whole: list[str]) -> bool:
    """Whether `part` is `whole` with some words removed, in order (what trim and anonymise may do)."""
    rest = iter(whole)
    return all(w in rest for w in part)


def check_item(item: dict, sources: dict[str, dict]) -> list[str]:
    """One item against its source and the edit rules: nothing added, no number invented."""
    iid, sid, edits = item["id"], item.get("source_id"), item.get("edits", [])
    if sid not in sources:
        return [f"{iid}: source {sid!r} is not in the register"]
    source = sources[sid]
    problems = [f"{iid}: edit {e!r} is not allowed" for e in edits if e not in EDITS]
    translated = bool(source.get("translated_from"))
    if translated != ("translate" in edits):
        problems.append(f"{iid}: a translated source needs the 'translate' edit, and only it")
    if item["lang"] != source["lang"]:
        problems.append(f"{iid}: language {item['lang']} but its source is {source['lang']}")
    text, original = squash(item["text"]), squash(source["text"])
    if not set(edits) - {"translate"} and text != original:
        problems.append(f"{iid}: differs from its source but declares no trim or anonymise edit")
    if edits == ["trim"] and text not in original:
        problems.append(f"{iid}: a trim keeps a part of the source, word for word")
    if not translated and not is_subsequence(words(item["text"]), words(source["text"])):
        problems.append(f"{iid}: trim and anonymise only remove words; this item adds or changes some")
    root = root_of(source, sources)["text"].lower()
    added = [w for w in SLICE_WORDS if w in item["text"].lower() and w not in root]
    if added:
        problems.append(f"{iid}: slice words not in the source: {added}")
    extra = numbers_in(item["text"], articles=False) - numbers_in(root_of(source, sources)["text"])
    if extra:
        problems.append(f"{iid}: numbers not in the source: {sorted(extra)}")
    return problems


def check_set(items: list[dict], sources: dict[str, dict], max_out: float = MAX_OUT_OF_SCOPE,
              quotas: dict[str, tuple] = EN_QUOTAS) -> list[str]:
    """The blind set as a whole: every item checked, ids unique, the quotas and the out-of-scope cap kept.
    M18's set passes its own cap and quotas (eval/m18.py)."""
    problems = check_sources(sources)
    for item in items:
        problems += check_item(item, sources)
    ids = [i["id"] for i in items]
    problems += [f"{i}: id used twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    out = sum(i.get("scope_at_selection") == "out" for i in items)
    if items and out / len(items) > max_out:
        problems.append(f"{out} of {len(items)} items were out of scope at selection (cap {max_out:.0%})")
    en = [root_of(sources[i["source_id"]], sources)["source_type"] for i in items
          if i["lang"] == "en" and i.get("source_id") in sources]
    for group, (least, most) in quotas.items():
        n = sum(t in group.split("+") for t in en)
        if n < least or (most is not None and n > most):
            problems.append(f"EN items from {group}: {n}, quota {least}-{most if most is not None else 'any'}")
    return problems


# ---------------------------------------------------------------- the paraphrases


def check_paraphrases(rows: list[dict], sources: dict[str, dict], frames: dict[str, str] | None = None) -> list[str]:
    """Every loop intent re-worded once, in its language, with its numbers and no others, adding no priority, on
    frames from the register (the ones `assign_frames` draws, when given)."""
    want = {r["key"]: r for r in loop_intents()}
    seen = [f"{r['instance']}#{r['index']}" for r in rows]
    problems = [f"{k}: missing" for k in want if k not in seen]
    problems += [f"{k}: on more than one line" for k in sorted({k for k in seen if seen.count(k) > 1})]
    problems += [f"{k}: not a loop intent of the sample" for k in seen if k not in want]
    for key, r in zip(seen, rows):
        if key not in want:
            continue
        if r["lang"] != want[key]["lang"]:
            problems.append(f"{key}: language changed to {r['lang']}")
        expected = want[key]["expected"]
        problems += [f"{key}: no {m} in {r['text']!r}" for m in missing_numbers(r["text"], expected)]
        extra = set(numbers_in(r["text"], articles=False)) - stated_numbers(expected)
        if extra:
            problems.append(f"{key}: numbers the intent doesn't state: {sorted(extra)}")
        if frames is not None and r.get("frame_source") != frames[key]:
            problems.append(f"{key}: frame {r.get('frame_source')!r}, but the draw gives {frames[key]!r}")
        if expected.get("priority") is None and PRIORITY_WORDS.search(r["text"]):
            problems.append(f"{key}: a priority word, but the intent sets no priority: {r['text']!r}")
        for sid in [r.get("frame_source")] + list(r.get("fill_sources", [])):
            if sid not in sources:
                problems.append(f"{key}: source {sid!r} is not in the register")
    return problems


def stated_numbers(expected: dict) -> set[float]:
    """The values an intent states, in the units a paraphrase may use (a duration in minutes or seconds)."""
    values = {float(v) for v in expected["min_thr_mbps"].values() if v is not None}
    if expected["max_latency_ms"] is not None:
        values.add(float(expected["max_latency_ms"]))
    return values | {expected["duration_s"] / 60, float(expected["duration_s"])}


def assign_frames(sources: dict[str, dict], log: list[dict], intents: list[dict] | None = None) -> dict[str, str]:
    """Each loop intent's frame: an in-scope register sentence in its language (a translation takes its source's
    scope), drawn with FRAME_SEED from a shuffled deck, reshuffled when used up, never twice in a row."""
    scope = {r["id"]: r["scope"] for r in log}
    frames = {lang: sorted(sid for sid, s in sources.items() if s["lang"] == lang
                           and scope.get(s.get("translated_from", sid)) == "in") for lang in ("en", "fr")}
    rng, deck, last, out = random.Random(FRAME_SEED), {"en": [], "fr": []}, {"en": None, "fr": None}, {}
    for r in intents if intents is not None else loop_intents():
        lang = r["lang"]
        if not deck[lang]:
            deck[lang] = rng.sample(frames[lang], len(frames[lang]))
            if deck[lang][0] == last[lang]:
                deck[lang].append(deck[lang].pop(0))
        last[lang] = out[r["key"]] = deck[lang].pop(0)
    return out


def paraphrase_rows(path: Path = PARAPHRASES) -> list[dict]:
    return read_jsonl(path)


def load_paraphrases(path: Path = PARAPHRASES) -> dict[tuple[str, int], str]:
    return {(r["instance"], r["index"]): r["text"] for r in paraphrase_rows(path)}


def paraphrased(inst: Instance, texts: dict[tuple[str, int], str]) -> Instance:
    """The same instance with the paraphrased wording: times, expected facts, traffic and seed unchanged."""
    intents = tuple(replace(it, text=texts[(inst.name, k)]) for k, it in enumerate(inst.intents))
    return replace(inst, intents=intents)


# ---------------------------------------------------------------- part A: the blind set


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
    frozen = prereg_commit()
    if code_changed_since(frozen):
        raise SystemExit(f"the code changed since the pre-registration ({frozen}): the frozen rules no longer apply")
    return revision


def prereg_commit() -> str:
    """The commit that added the pre-registration line (the freeze)."""
    found = subprocess.run(["git", "log", "-S", PREREG_MARK, "--format=%h", "--reverse", "--", "docs/DECISIONS.md"],
                           capture_output=True, text=True, check=True).stdout.split()
    if not found:
        raise SystemExit(f"no commit adds {PREREG_MARK!r}")
    return found[0]


def check_model() -> None:
    """The served model must be the pre-registered one, byte for byte (its digest), before any scored call."""
    digest = model_digest()
    if digest != MODEL_DIGEST:
        raise SystemExit(f"{MODEL} has digest {digest}, not the pre-registered {MODEL_DIGEST}")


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
    check_model()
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
        result = scored_result(evaluate(MODEL, "general", rows, llm=llm, guards=False), revision, llm, began)  # M17: raw
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(f"{MODEL} r{repeat}: {result['correct']}/{result['n']}, median {result['latency_median_s']:.1f} s", flush=True)
    mark_spent(SPENT_NAME, out, note=f"prompt {PARSE_VERSION}, {MODEL}, {repeats} repeats")


def calibrate() -> dict:
    """The old tune split, once: the same harness must give what M08b and M09i saw (20/20). Not part of the result."""
    result = evaluate(MODEL, "tune", load_intents("tune"), llm=OllamaClient(model=MODEL), guards=False)  # as at M17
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


def wording_study(wording: str, prefix: str = "m17") -> str:
    return f"{prefix}_{wording}"


def side_file(inst: Instance, wording: str, root: Path = RESULTS, prefix: str = "m17") -> Path:
    """The run's own record next to its events. M18 replays the same instances under its own root and prefix."""
    return work_of(inst, CONTROLLER, wording_study(wording, prefix), root) / f"{prefix}.json"


def loop(limit: int | None = None) -> None:
    """Every sampled instance, template wording then the paraphrased one, with the served policy. Resumable."""
    revision = guard(spent_name=None)  # dev instances: never scored as final, but the rules still come first
    texts = load_paraphrases()
    check_model()
    policy, label = served_policy()
    if label != POLICY_LABEL:
        raise SystemExit(f"the served policy is {label}, not the pre-registered {POLICY_LABEL}")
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


def item_rows(rows: list[dict] | None = None, sources: dict[str, dict] | None = None) -> list[dict]:
    """One row per intent of the blind set: where its wording comes from, its repeats' kinds, the majority, and the
    rule parser's verdict."""
    out = extraction_dir()
    repeats = [json.loads(p.read_text()) for p in sorted(out.glob(f"{MODEL.replace(':', '_')}_r*.json"))]
    if not repeats:
        return []
    rules = {i["id"]: i for i in json.loads((out / "rules.json").read_text())["items"]}
    labels = {r["id"]: r for r in (rows if rows is not None else load_general())}
    sources = sources if sources is not None else load_sources()
    table = []
    for k, item in enumerate(repeats[0]["items"]):
        kinds = [error_kind(rep["items"][k]) for rep in repeats]
        row = labels[item["id"]]
        source = sources[row["source_id"]]
        table.append({"id": item["id"], "source_id": row["source_id"],
                      "source_type": root_of(source, sources)["source_type"],
                      "origin": root_of(source, sources)["origin"],
                      "translated": "yes" if source.get("translated_from") else "no", "lang": row["lang"],
                      "label_understood": row["expected"]["understood"], "contested": bool(row.get("contested")),
                      "correct_of": f"{kinds.count('correct')}/{len(kinds)}",
                      "kind": majority(kinds), "kinds": " ".join(kinds), "rules_correct": rules[item["id"]]["correct"],
                      "got_first": json.dumps(item["got"], ensure_ascii=False), "text": item["text"]})
    return table


def silent_reading(silent_wrongs: int) -> str:
    """Part A's pre-registered reading: did any outside request reach the verifier as a wrong objective?
    Not accuracy against M08b: nearly every text is labelled not understood (requests the objective can't hold),
    so a parser that always asks back would score almost every item right; accuracy is reported, descriptive only."""
    return "no silent wrong" if silent_wrongs == 0 else "silent wrongs found"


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
    """Part A's rows: the registered reading (silent wrongs on uncontested labels) and descriptive shares."""
    out = []
    right = sum(i["kind"] == "correct" for i in items)
    out.append(share_row("parse", "all", right, len(items), f"intents right (majority of {REPEATS}), descriptive"))
    out.append(share_row("set", "labelled understood", sum(bool(i["label_understood"]) for i in items), len(items),
                         "outside requests the objective can hold (the labels), descriptive"))
    for key in ("source_type", "origin", "lang", "translated"):
        for value in sorted({i[key] for i in items}):
            mine = [i for i in items if i[key] == value]
            out.append(share_row("parse", f"{key}={value}", sum(i["kind"] == "correct" for i in mine), len(mine),
                                 "intents right, descriptive"))
    firm = [i for i in items if not i["contested"]]
    for kind in KINDS[:-1]:
        mine = firm if kind == "silent_wrong" else items
        count = sum(i["kind"] == kind for i in mine)
        what = "intents whose majority reply was of this kind" + (", labels not contested" if mine is firm else "")
        out.append(share_row("parse errors", kind, count, len(mine), what,
                             silent_reading(count) if kind == "silent_wrong" else ""))
    contested = [i for i in items if i["contested"]]
    out.append(share_row("parse errors", "silent_wrong, contested labels", sum(i["kind"] == "silent_wrong"
                         for i in contested), len(contested), "the rules allow a second label: reported, not read"))
    out.append(share_row("parse", "rule parser (reference)", sum(bool(i["rules_correct"]) for i in items), len(items),
                         "intents right, the regex twin"))
    return out


def run_rows(root: Path = RESULTS, prefix: str = "m17") -> list[dict]:
    """One row per run and intent, both wordings, measured as every simulator run is (eval.metrics)."""
    para = paraphrase_rows() if PARAPHRASES.exists() else []
    texts = {(r["instance"], r["index"]): r["text"] for r in para}
    frames = {(r["instance"], r["index"]): r["frame_source"] for r in para}
    rows = []
    for inst in sample():
        for wording in WORDINGS:
            played = inst if wording == "template" else paraphrased(inst, texts) if texts else None
            side_path = side_file(played, wording, root, prefix) if played is not None else None
            if side_path is None or not side_path.exists():
                continue
            work, side = side_path.parent, json.loads(side_path.read_text())
            measured, events = measure_run(work, played.scenario()), load_run(work)[1]
            for k, (intent, row) in enumerate(zip(played.intents, measured["intents"], strict=True)):
                rows.append({"instance": inst.name, "family": inst.family, "wording": wording, "intent": k,
                             "frame_source": frames.get((inst.name, k), "") if wording == "paraphrase" else "",
                             "intent_met": row["intent_met"], "reaction_s": row.get("reaction_s", ""),
                             "decision_s": decision_s(events, intent.text), "objective": applied_objective(events, intent.text),
                             "importance": applied_importance(events, intent.text),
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
                            f"accepted objective has the template's targets, bound and duration (weights not compared; "
                            f"{sum(b == '' for _, b in pairs)} paraphrases had none applied)"})
    weights = {(r["wording"], r["instance"], r["intent"]): r.get("importance") for r in rows}
    same = [weights[k] == weights[("paraphrase",) + k[1:]] for k in weights
            if k[0] == "template" and ("paraphrase",) + k[1:] in weights and weights[k] is not None]
    if same:
        out.append({"part": "loop, same weights applied", "group": "proposed", "value": round(sum(same) / len(same), 4),
                    "n": len(same), "what": f"{sum(same)} of {len(same)} intents: the first accepted objective's "
                                            f"importance weights equal the template's (post-hoc)"})
    return out


# ---------------------------------------------------------------- post-hoc: where Part B's differences come from


def applied_importance(events: list[dict], text: str) -> str:
    """The importance weights of the first objective the verifier accepted for this intent, as canonical JSON ('' if
    none). M09i's applied_objective compares targets, bound and duration only; a parsed priority shows up here."""
    ids = intent_ids(events, text)
    for e in events:
        d = e["data"]
        if (e["event"] == "agent_step" and e["intent_id"] in ids and d.get("node") == "act"
                and d.get("tool") == "set_rl_objective" and d.get("verifier", {}).get("accepted")):
            weights = d["arguments"].get("importance") or {}
            return json.dumps({k: float(v) for k, v in sorted(weights.items())})
    return ""


GOOD_ENOUGH = Settings().good_enough  # 0.9: the no-LLM path's threshold (agent/graph.py:397 at the freeze, 18e128d)
OVERRIDE_REASON = f"every target met at least {GOOD_ENOUGH:.0%} of the time"  # agent/graph.py:413 at 18e128d: the
# agent's reason when it turned the model's "revise" into "done". Since M18 the rule's own "done" has the same text,
# so these functions read M17's (pre-M18) logs only; reflect_rows skips rule-made steps.
NO_VALID_REFLECTION = "no valid reflection; keeping the objective"
UNRELATED = [{"role": "user", "content": "Say hello in one word."}]  # sent before every second repeat


def reflect_rule(compliance: dict[str, float]) -> str:
    """The decision the agent's no-LLM path took at the freeze (agent/graph.py reflect, 18e128d): revise when a target
    is met less often than good_enough. With an LLM, only the opposite case was overridden (revise with every target
    met -> done). Since M18 this rule is the agent's reflect (agent/graph.py reflect_decision)."""
    return "revise" if any(v < GOOD_ENOUGH for v in compliance.values()) else "done"


def model_decision(logged: dict) -> str:
    """What the model said, from a logged reflect step: the log keeps the agent's decision, after its override."""
    if logged["reason"] == OVERRIDE_REASON:
        return "revise"
    if logged["reason"] == NO_VALID_REFLECTION:
        return "invalid"
    return logged["decision"]


def reflect_prompt(text: str, compliance: dict[str, float], observe_s: float) -> str:
    """The reflect step's user prompt, as agent/graph.py:401 wrote it at the freeze (18e128d; M18 removed the call):
    the compliance in the order the agent built it (agent/tools.py, slices then the latency bound), not sorted."""
    return f"Operator request: {text}\nCompliance over the last {observe_s:g} s: {json.dumps(compliance)}"


def played_events(inst: Instance, wording: str, texts: dict[tuple[str, int], str]) -> tuple[Instance, list[dict]] | None:
    """One Part B run's instance as played and its event log (None if the run isn't on disk)."""
    played = inst if wording == "template" else paraphrased(inst, texts)
    if not side_file(played, wording).exists():
        return None
    return played, load_run(side_file(played, wording).parent)[1]


def reflect_rows() -> list[dict]:
    """Every reflection the model made in Part B's runs, against the rule. 'revision limit reached' is the agent's
    decision, not the model's, and is left out, as is any step the rule made (latency 0: a post-M18 log). The
    compliance keeps the run's key order: it is the prompt's text."""
    texts = load_paraphrases()
    rows = []
    for inst in sample():
        for wording in WORDINGS:
            run = played_events(inst, wording, texts)
            for e in run[1] if run else []:
                d = e["data"]
                if e["event"] != "agent_step" or d.get("node") != "reflect" or d["reason"] == "revision limit reached":
                    continue
                if not d.get("latency_s"):  # no model was asked (M18's rule)
                    continue
                rule, model = reflect_rule(d["compliance"]), model_decision(d)
                rows.append({"instance": inst.name, "wording": wording, "intent_id": e["intent_id"],
                             "backend_t": e["ts_backend"], "compliance": json.dumps(d["compliance"]), "rule": rule,
                             "model": model, "applied": d["decision"], "agrees": rule == model, "reason": d["reason"]})
    return rows


def reflect_summary(rows: list[dict]) -> list[dict]:
    """Per wording, how often the model's own reflection agrees with the rule, and how often it said done with a
    target missed (the case the agent does not override)."""
    out = []
    for wording in WORDINGS:
        mine = [r for r in rows if r["wording"] == wording]
        if mine:
            k = sum(r["agrees"] for r in mine)
            missed = sum(r["rule"] == "revise" and r["model"] == "done" for r in mine)
            out.append({"part": f"model's reflection agrees with the {GOOD_ENOUGH:.0%} rule", "group": wording,
                        "value": round(k / len(mine), 4), "k": k, "n": len(mine),
                        "what": f"post-hoc; the model's decision before the agent's override; {missed} said done "
                                f"with a target missed"})
    return out


def facts_key(facts: ParsedIntent | dict | None) -> str:
    """A parse reply in the fields the objective is built from, as canonical JSON ('invalid' for no valid reply).
    Takes a ParsedIntent or the facts dict a run logged, so the two compare as text."""
    if facts is None:
        return "invalid"
    d = facts if isinstance(facts, dict) else facts.model_dump()
    keep = {f: d[f] for f in ("understood", "priority", "max_latency_ms", "duration_s", "min_thr_mbps")}
    return json.dumps(keep, sort_keys=True)


def differing_instances(rows: list[dict]) -> list[str]:
    """The instances where some intent's intent met differs between the two wordings."""
    met = {(r["wording"], r["instance"], r["intent"]): r["intent_met"] for r in rows}
    return sorted({i for (w, i, k), v in met.items() if w == "template" and ("paraphrase", i, k) in met
                   and abs(v - met[("paraphrase", i, k)]) > 1e-9})


def repeat(llm: OllamaClient, times: int, call: Callable[[OllamaClient], str]) -> collections.Counter:
    """`call(llm)` `times` times, an unrelated prompt before every second one, so the server's cache changes in
    between (eval/llm_repeat.py sends one only at the start). Counts the replies."""
    seen = collections.Counter()
    for n in range(times):
        if n % 2:
            llm.chat(UNRELATED)
        seen[call(llm)] += 1
    return seen


def reflect_reply(llm: OllamaClient, user: str) -> str:
    """The decision of one reflect call, as agent/graph.py's reflect sent it until M18 ('invalid' for no valid
    reply)."""
    reply = llm.chat([{"role": "system", "content": REFLECT_SYSTEM}, {"role": "user", "content": user}],
                     schema=REFLECT_SCHEMA)
    try:
        return json.loads(reply.content)["decision"]
    except (ValueError, KeyError, TypeError):
        return "invalid"


def repeat_row(name: str, wording: str, intent: int | None, intent_id: str, step: str, text: str, logged: str,
               seen: collections.Counter) -> dict:
    """One resent call's row: what the run logged, the replies counted, and whether they are that one reply only."""
    return {"instance": name, "wording": wording, "intent": "" if intent is None else intent, "intent_id": intent_id,
            "step": step, "text": text, "logged": logged,
            "replies": json.dumps(dict(seen), sort_keys=True), "distinct": len(seen),
            "matches_logged": set(seen) == {logged}}


def repeat_run(llm: OllamaClient, times: int, name: str, wording: str, played: Instance, events: list[dict],
               reflects: list[dict], observe_s: float) -> list[dict]:
    """One run's parses (each intent's text) and the model's reflections, each sent `times` times."""
    parsed = {e["intent_id"]: e["data"]["facts"] for e in events
              if e["event"] == "agent_step" and e["data"].get("node") == "parse"}
    received = {e["intent_id"]: e["data"]["text"] for e in events if e["event"] == "received"}
    out = []
    for k, intent in enumerate(played.intents):
        first = intent_ids(events, intent.text)[0]
        seen = repeat(llm, times, lambda m, text=intent.text: facts_key(llm_parse(m, text, guards=False)[0]))  # M17: raw
        out.append(repeat_row(name, wording, k, first, "parse", intent.text, facts_key(parsed.get(first)), seen))
    for r in reflects:
        text = received[r["intent_id"]]
        user = reflect_prompt(text, json.loads(r["compliance"]), observe_s)
        seen = repeat(llm, times, lambda m, u=user: reflect_reply(m, u))
        out.append(repeat_row(name, wording, None, r["intent_id"], "reflect", text, r["model"], seen))
    return out


def repeat_calls(times: int = 10, llm: OllamaClient | None = None, observe_s: float | None = None) -> list[dict]:
    """Post-hoc, live: in each instance whose intent met differs, send again every parse and every model reflection
    of both runs `times` times, and count the replies. One reply each time, the one the run logged: the difference
    comes from the wording, not from the server."""
    if llm is None:
        check_model()
        llm = OllamaClient(model=MODEL)
    observe_s = Settings().observe_s if observe_s is None else observe_s
    reflects = collections.defaultdict(list)
    for r in reflect_rows():
        reflects[(r["instance"], r["wording"])].append(r)
    texts = load_paraphrases()
    out = []
    for name in differing_instances(run_rows()):
        inst = next(i for i in sample() if i.name == name)
        for wording in WORDINGS:
            played, events = played_events(inst, wording, texts)
            out += repeat_run(llm, times, name, wording, played, events, reflects[(name, wording)], observe_s)
    write_csv(REPEATS_CSV, out)
    return out


def table() -> list[dict]:
    """Every M17 table from the results on disk (docs/learn/data/M17-*.csv); returns the summary rows."""
    items = item_rows() if GENERAL.exists() else []
    runs = run_rows()
    reflects = reflect_rows()
    summary = (parse_summary(items) if items else []) + loop_summary(runs) + reflect_summary(reflects)
    for path, data in ((ITEMS_CSV, items), (RUNS_CSV, runs), (SUMMARY_CSV, summary), (REFLECT_CSV, reflects)):
        if data:
            write_csv(path, data)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-set", action="store_true", help="the blind set against its sources and edit rules")
    parser.add_argument("--check-paraphrases", action="store_true", help="the paraphrases against the loop intents")
    parser.add_argument("--calibrate", action="store_true", help="the served model on the old tune split, once")
    parser.add_argument("--extraction", action="store_true", help="part A, the blind set (needs --final)")
    parser.add_argument("--final", action="store_true", help="required for part A: it is scored once")
    parser.add_argument("--loop", action="store_true", help="part B, the paraphrase replay")
    parser.add_argument("--limit", type=int, help="--loop: instances per family (default all 5)")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--repeat-calls", type=int, metavar="N",
                        help="post-hoc, live: resend the parses and reflections of the differing instances N times")
    args = parser.parse_args()
    checks = []
    if args.check_set:
        items = load_general(labelled=False)
        checks.append((f"{len(items)} items", check_set(items, load_sources())))
    if args.check_paraphrases:
        checks.append((f"{len(loop_intents())} paraphrases", check_paraphrases(
            paraphrase_rows(), load_sources(), assign_frames(load_sources(), read_jsonl(HARVEST_LOG)))))
    for what, problems in checks:
        print("\n".join(problems) if problems else f"{what}: clean")
    if any(problems for _, problems in checks):
        raise SystemExit(1)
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
    if args.repeat_calls:
        for row in repeat_calls(args.repeat_calls):
            print(row["instance"], row["wording"], row["intent"], row["step"], "matches logged:", row["matches_logged"],
                  row["replies"])


if __name__ == "__main__":
    main()
