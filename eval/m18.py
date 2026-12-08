"""M18: deterministic guards around the LLM's parse (agent/parser.py `grounding`), measured, and a telecom-model arm.

  uv run python -m eval.m18 --check-set                the fresh blind set: sources, edit rules, quotas, out-of-scope cap
  uv run python -m eval.m18 --regression               the guards on replies recorded before they existed (M08b, M17, M09f)
  uv run python -m eval.m18 --extraction --final       Part A′: qwen3:8b on m18/general, 5 repeats, raw replies
  uv run python -m eval.m18 --otel --final             the LTM arm: OTel-LLM on the English items of m18/general and m17/general
  uv run python -m eval.m18 --loop                     B′: M17's Part B instances again, with the guards and reflect by rule
  uv run python -m eval.m18 --benchmark-run            the dev benchmark's LLM + RL with the fix (about 20 min)
  uv run python -m eval.m18 --table                    docs/learn/data/M18-{items,summary,runs,benchmark}.csv

Why: M17 found replies the verifier can't catch, because their values are legal (a slice guessed, an uplink rate read
as downlink, a priority made from a guarantee). M18 puts plain-Python guards between the parse and the verifier, and
asks on wording they were not written from: do they remove silent wrongs without losing right replies (A′), and does
a telecom fine-tune of the same base model (OTel-LLM-8.2B-IT, Qwen3-8B) do better than qwen3:8b, raw or guarded.

One scoring gives both arms: the model's raw reply is recorded (`evaluate(..., guards=False)`) and `grounding` is
applied to it afterwards, the same function the agent calls (tests/test_grounding.py checks that the two agree). So
the guarded arm costs no second call and sees the very same replies.

Every scored call checks: the set is unspent (eval/spent.py); the code is committed and unchanged since the
"M18 pre-registration" line; the model's digest is the pre-registered one; and the model sits entirely in GPU memory
(Ollama falls back to the CPU when the GPU is missing, and the CPU's arithmetic can change a reply at temperature 0).
"""

import argparse
import collections
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from agent.llm import DEFAULT_MODEL, OllamaClient
from agent.parser import grounding
from agent.prompts import PARSE_VERSION
from agent.schema import ParsedIntent
from eval import m17
from eval.benchmark import RESULTS as BENCH_RESULTS
from eval.benchmark import dropped, play, proposed_met, work_of
from eval.benchmark_models import gpu_share, ollama
from eval.extraction import evaluate, load_intents, score_one
from eval.generator import FAMILIES, PER_FAMILY, dev_instances
from eval.m09d import bootstrap_means, interval
from eval.m09i import sample, write_csv
from eval.m18_harvest import SOURCES, TRANSLATIONS
from eval.spent import mark_spent, refuse_if_spent
from eval.testbed_control import commit, guard_final
from rl.plot_safe_state import served_policy

GENERAL = Path("eval/intents/m18_general.jsonl")
RESULTS = Path("eval/results/m18")
LOOP = RESULTS / "loop"
DATA = Path("docs/learn/data")

MODEL = DEFAULT_MODEL  # qwen3:8b, the served model
OTEL = "otel-llm:8b-q4km"  # att/OTel-LLM-8.2B-IT at 558925f2, converted to Q4_K_M with llama.cpp b12679 (DECISIONS)
DIGESTS = {MODEL: "500a1f067a9f", OTEL: "747ab3956f10"}  # as pre-registered: a re-pulled model is another model
REPEATS = 5  # as M08b, M09i and M17
PREREG_MARK = "M18 pre-registration"
MAX_OUT_OF_SCOPE = 1 / 2  # of the set, judged at selection (M17: 1/3)
EN_QUOTAS = {"forum": (0, None), "dataset": (0, 6), "paper+standard+vendor": (0, None)}  # (at least, at most)
EN_MIN = 28  # the OTel arm is English only

# The scored sets: spent name -> (model, results folder). One scoring gives the raw and the guarded arm.
SCORED = {"m18/general": (MODEL, "m18_general"),
          "m18/general/otel": (OTEL, "m18_general_otel"),
          "m17/general/otel": (OTEL, "m17_general_otel")}
M17_REPLIES = m17.RESULTS / "extraction"  # qwen3:8b's raw replies on m17/general (M17 Part A, 18e128d)

BENCH_STUDY = "m18_guards"
BASE_STUDY = "m16_tqc"  # M16's dev runs of LLM + RL with v18 (docs/learn/data/M09c-selection.csv)
BENCH_POLICY = Path("models/m16/tqc_v9_noswitch_seed101_best.zip")  # the served v18, as in m16_tqc
MARGIN = 0.02  # non-inferior: the 95 % lower bound of the paired difference is at least -MARGIN
SIDE = "m18.json"  # a loop or benchmark run's own record, written only once the run has passed its GPU check


# ---------------------------------------------------------------- the set


def load_general(labelled: bool = True) -> list[dict]:
    """The fresh blind set; `labelled=False` hides the labels (what --check-set needs)."""
    return m17.load_general(GENERAL, labelled)


def load_sources() -> dict[str, dict]:
    """The source register and its French translations, by id."""
    return m17.load_sources(SOURCES, TRANSLATIONS)


def check_set(items: list[dict], sources: dict[str, dict]) -> list[str]:
    """M17's checks (sources, edit rules, ids) with M18's cap and quotas, and enough English items for the OTel arm."""
    problems = m17.check_set(items, sources, MAX_OUT_OF_SCOPE, EN_QUOTAS)
    english = sum(i["lang"] == "en" for i in items)
    if english < EN_MIN:
        problems.append(f"{english} English items, at least {EN_MIN} wanted (the OTel arm is English only)")
    return problems


def rows_for(name: str) -> list[dict]:
    """The intents a scored set holds: all of m18/general for qwen3:8b; the English ones for OTel."""
    rows = load_general() if name.startswith("m18/") else m17.load_general()
    return [r for r in rows if r["lang"] == "en"] if name.endswith("/otel") else rows


# ---------------------------------------------------------------- before any scored call


def prereg_commit() -> str:
    """The commit that added the pre-registration line (the freeze): code must not change after it."""
    found = subprocess.run(["git", "log", "-S", PREREG_MARK, "--format=%h", "--reverse", "--", "docs/DECISIONS.md"],
                           capture_output=True, text=True, check=True).stdout.split()
    if not found:
        raise SystemExit(f"no commit adds {PREREG_MARK!r}")
    return found[0]


def guard(spent_name: str | None) -> str:
    """Refuse unless the set is unspent, the code committed and unchanged since the pre-registration. Returns the
    commit. HEAD's DECISIONS is read, not the working tree (it may hold other uncommitted lines)."""
    if spent_name is not None:
        refuse_if_spent(spent_name)
    revision = commit()
    guard_final(revision)
    if PREREG_MARK not in m17.committed_decisions():
        raise SystemExit(f"commit the {PREREG_MARK!r} line in docs/DECISIONS.md first: the rules come before the runs")
    frozen = prereg_commit()
    if m17.code_changed_since(frozen):
        raise SystemExit(f"the code changed since the pre-registration ({frozen}): the frozen rules no longer apply")
    return revision


def check_digest(model: str) -> None:
    digest = m17.model_digest(model)
    if digest != DIGESTS[model]:
        raise SystemExit(f"{model} has digest {digest}, not the pre-registered {DIGESTS[model]}")


def require_gpu(model: str) -> float:
    """The model must sit entirely in GPU memory (Ollama's /api/ps): partly or wholly on the CPU, it computes
    differently and its replies can change."""
    share = gpu_share(model)
    if share < 1.0:
        raise SystemExit(f"{model} is {share:.0%} in GPU memory, not 100 % (0 % also when Ollama has unloaded it): "
                         "check that the GPU is visible (nvidia-smi in PowerShell), restart Ollama, and run again")
    return share


def ready(model: str) -> None:
    """Unload every other model, load this one with a short unrelated request, and check it is on the GPU."""
    for loaded in ollama("/api/ps")["models"]:
        if loaded["name"] != model:
            ollama("/api/generate", {"model": loaded["name"], "keep_alive": 0})
    OllamaClient(model=model).chat(m17.UNRELATED)
    require_gpu(model)


def drop_unchecked(work: Path) -> None:
    """A run folder with no side file was cut before its GPU check (or during the run): it may hold a run played
    partly on the CPU, so it is removed and played again. `play` would otherwise keep any run that has a run.json."""
    if work.exists() and not (work / SIDE).exists():
        shutil.rmtree(work)


def gpu_checked(work: Path, model: str) -> float:
    """After one loop or benchmark run, the model must still sit wholly in GPU memory. If it doesn't, the run is
    removed before stopping, so the next start plays it again instead of keeping a run that may be partly CPU-played."""
    try:
        return require_gpu(model)
    except SystemExit:
        shutil.rmtree(work, ignore_errors=True)
        raise


# ---------------------------------------------------------------- Part A′ and the LTM arm: the scored calls


def extraction_dir(folder: str) -> Path:
    """Where a scored set's raw replies go, one JSON file per repeat."""
    return RESULTS / "extraction" / folder


def tag(model: str) -> str:
    """A model name usable in a file name (qwen3:8b -> qwen3_8b), as eval/extraction.py writes it."""
    return model.replace(":", "_")


def score(name: str, repeats: int = REPEATS) -> None:
    """One scored set, once: `repeats` raw replies per intent. A run cut short resumes with the missing repeats, on the
    same code; a repeat that ends with the model off the GPU is not saved. The set is spent when all are on disk."""
    model, folder = SCORED[name]
    revision = guard(name)
    check_digest(model)
    rows = rows_for(name)
    out = extraction_dir(folder)
    out.mkdir(parents=True, exist_ok=True)
    for path in out.glob("*.json"):
        if m17.code_changed_since(json.loads(path.read_text())["revision"]):
            raise SystemExit(f"{path} was scored with other code; a scored set is not rescored")
    if name == "m18/general" and not (out / "rules.json").exists():  # the regex twin, as a reference
        rules = dict(evaluate("rules", folder, rows), revision=revision)
        (out / "rules.json").write_text(json.dumps(rules, ensure_ascii=False, indent=1))
    for repeat in range(1, repeats + 1):
        path = out / f"{tag(model)}_r{repeat}.json"
        if path.exists():
            continue
        ready(model)
        llm, began = OllamaClient(model=model), time.monotonic()
        result = evaluate(model, folder, rows, llm=llm, guards=False)  # the raw replies; guarded offline
        share = require_gpu(model)
        path.write_text(json.dumps(dict(result, revision=revision, model_digest=m17.model_digest(model),
                                        usage=llm.usage.snapshot(), wall_s=round(time.monotonic() - began, 1),
                                        gpu_share=share), ensure_ascii=False, indent=1))
        print(f"{name} {model} r{repeat}: {result['correct']}/{result['n']} raw, median {result['latency_median_s']:.1f} s",
              flush=True)
    mark_spent(name, out, note=f"prompt {PARSE_VERSION}, {model} ({DIGESTS[model]}), {repeats} repeats, raw replies")


# ---------------------------------------------------------------- the guarded arm, offline


def scored(item: dict, expected: dict, guarded: bool) -> dict:
    """One recorded reply scored against its label, as the model gave it (raw) or after the guards. Both arms are
    scored here against the same label, never through the `correct` written at scoring time. A reply with no valid
    JSON stays unparsable in both arms."""
    if item["got"] is None:
        return dict(item, **score_one(expected, None), guards=[])
    facts, fired = ParsedIntent.model_validate(item["got"]), []
    if guarded:
        facts, fired = grounding(facts, item["text"])
    return {"id": item["id"], "text": item["text"], **score_one(expected, facts), "got": facts.model_dump(),
            "guards": fired}


def replies(folder: Path, model: str, ids: set[str] | None = None) -> list[dict]:
    """The repeats on disk, each a list of items (only `ids`, when given)."""
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob(f"{tag(model)}_r*.json"))]
    return [[i for i in run["items"] if ids is None or i["id"] in ids] for run in runs]


def kinds(runs: list[list[dict]], labels: dict[str, dict], guarded: bool) -> dict[str, list[str]]:
    """Each intent's kind in every repeat (eval/m17.py error_kind), raw or after the guards."""
    out: dict[str, list[str]] = collections.defaultdict(list)
    for run in runs:
        for item in run:
            out[item["id"]].append(m17.error_kind(scored(item, labels[item["id"]]["expected"], guarded)))
    return dict(out)


def a_prime_reading(raw: dict[str, str], guarded: dict[str, str], contested: set[str]) -> dict:
    """Part A′'s pre-registered reading, on the uncontested intents' majority kinds: "guards help" if the guarded arm
    has fewer silent wrongs than the raw one and no intent right raw is not right guarded; else "not shown"."""
    firm = sorted(i for i in raw if i not in contested)
    raw_sw = sum(raw[i] == "silent_wrong" for i in firm)
    guarded_sw = sum(guarded[i] == "silent_wrong" for i in firm)
    lost = [i for i in firm if raw[i] == "correct" and guarded[i] != "correct"]
    reading = "guards help" if guarded_sw < raw_sw and not lost else "not shown"
    return {"n": len(firm), "raw_silent_wrongs": raw_sw, "guarded_silent_wrongs": guarded_sw, "lost": lost,
            "reading": reading}


# ---------------------------------------------------------------- the regression on recorded replies (before freezing)


def changed_row(group: str, run: str, iid: str, text: str, raw: ParsedIntent, guarded: ParsedIntent,
                fired: list[str], expected: dict | None = None) -> dict:
    """One reply the guards changed; right/wrong before and after only where a label exists."""
    if expected is None:
        raw_ok = guarded_ok = change = ""
    else:
        raw_ok, guarded_ok = score_one(expected, raw)["correct"], score_one(expected, guarded)["correct"]
        change = f"{'right' if raw_ok else 'wrong'} -> {'right' if guarded_ok else 'wrong'}"
    return {"set": group, "run": run, "id": iid, "guards": " ".join(fired), "change": change, "raw_correct": raw_ok,
            "guarded_correct": guarded_ok, "raw": raw.model_dump_json(), "guarded": guarded.model_dump_json(),
            "text": text}


def extraction_changes(group: str, files: list[Path], labels: dict[str, dict]) -> tuple[list[dict], int]:
    """Recorded extraction replies (one file per repeat) through the guards: the replies they change, and how many
    understood replies there were."""
    rows, seen = [], 0
    for path in files:
        for item in json.loads(path.read_text())["items"]:
            if item["got"] is None or not item["got"]["understood"]:
                continue
            seen += 1
            raw = ParsedIntent.model_validate(item["got"])
            guarded, fired = grounding(raw, item["text"])
            if fired:
                rows.append(changed_row(group, path.stem, item["id"], item["text"], raw, guarded, fired,
                                        labels[item["id"]]))
    return rows, seen


def event_changes(group: str, run: str, events: list[dict], expected: dict[str, dict] | None) -> tuple[list[dict], int]:
    """The parse steps of a recorded loop run through the guards (texts from the `received` events)."""
    texts = {e["intent_id"]: e["data"]["text"] for e in events if e["event"] == "received"}
    rows, seen = [], 0
    for e in events:
        d = e["data"]
        if e["event"] != "agent_step" or d.get("node") != "parse" or not d.get("facts"):
            continue
        raw = ParsedIntent.model_validate(d["facts"])
        if not raw.understood:
            continue
        seen += 1
        text = texts[e["intent_id"]]
        guarded, fired = grounding(raw, text)
        if fired:
            label = expected.get(text) if expected is not None else None
            rows.append(changed_row(group, run, e["intent_id"], text, raw, guarded, fired, label))
    return rows, seen


def loop_expectations() -> dict[str, dict]:
    """The stated facts of every intent M17's Part B played, by text (template and paraphrase)."""
    texts, out = m17.load_paraphrases(), {}
    for inst in sample():
        for played in (inst, m17.paraphrased(inst, texts)):
            for intent in played.intents:
                expected = intent.expected
                out[intent.text] = expected.model_dump() if isinstance(expected, ParsedIntent) else expected
    return out


def recorded_files(root: Path, pattern: str) -> list[Path]:
    """The recorded files the regression reads. Without them (eval/results is not in git) it refuses to run: an
    empty table would read as "the guards changed nothing"."""
    files = sorted(root.glob(pattern))
    if not files:
        raise SystemExit(f"no {pattern} under {root}: the regression needs the recorded runs on this machine")
    return files


def regression() -> tuple[list[dict], list[dict]]:
    """The guards on every reply recorded before they existed: the replies they change, and per set the count."""
    rows, totals = [], []

    def add(group: str, changed: list[dict], seen: int) -> None:
        rows.extend(changed)
        totals.append({"set": group, "understood_replies": seen, "changed": len(changed),
                       "right_to_wrong": sum(r["change"] == "right -> wrong" for r in changed),
                       "wrong_to_right": sum(r["change"] == "wrong -> right" for r in changed)})

    for split in ("tune", "heldout"):
        labels = {r["id"]: r["expected"] for r in load_intents(split)}
        add(f"M08b {split}", *extraction_changes(f"M08b {split}", recorded_files(
            Path(f"eval/results/m08b/{split}/extraction"), f"{tag(MODEL)}_r*.json"), labels))
    labels = {r["id"]: r["expected"] for r in m17.load_general()}
    add("M17 general", *extraction_changes("M17 general", recorded_files(M17_REPLIES, f"{tag(MODEL)}_r*.json"), labels))
    m09f, seen_all = [], 0
    for path in recorded_files(Path("eval/results/m09f/test/proposed"), "r*/events.jsonl"):
        changed, seen = event_changes("M09f test, proposed", path.parent.name, m17.read_jsonl(path), None)
        m09f += changed
        seen_all += seen
    add("M09f test, proposed", m09f, seen_all)
    expected = loop_expectations()
    for wording in m17.WORDINGS:
        part_b, seen_all = [], 0
        for path in recorded_files(m17.RESULTS / m17.wording_study(wording), f"*/{m17.CONTROLLER}/*/events.jsonl"):
            instance = path.parents[2].name  # <study>/<instance>/<controller>/<seed>/events.jsonl
            changed, seen = event_changes(f"M17 Part B {wording}", instance, m17.read_jsonl(path), expected)
            part_b += changed
            seen_all += seen
        add(f"M17 Part B {wording}", part_b, seen_all)
    return rows, totals


# ---------------------------------------------------------------- B′ and the benchmark: loop runs


def loop() -> None:
    """M17's Part B again (25 dev instances, template then paraphrase), with the fix, the same policy. Resumable."""
    revision = guard(spent_name=None)  # dev instances: never scored as final, but the rules still come first
    check_digest(MODEL)
    texts = m17.load_paraphrases()
    policy, label = served_policy()
    if label != m17.POLICY_LABEL:
        raise SystemExit(f"the served policy is {label}, not the pre-registered {m17.POLICY_LABEL}")
    LOOP.mkdir(parents=True, exist_ok=True)
    record = LOOP / "policy.json"
    if record.exists():
        first = json.loads(record.read_text())
        if first["label"] != label or m17.code_changed_since(first["revision"]):
            raise SystemExit(f"{record}: another policy or other code than the first runs; the pairs would not compare")
    else:
        record.write_text(json.dumps({"policy": str(policy), "label": label, "revision": revision}))
    ready(MODEL)
    llm = OllamaClient(model=MODEL)
    instances = sample()
    for n, inst in enumerate(instances, 1):
        for wording in m17.WORDINGS:
            played = inst if wording == "template" else m17.paraphrased(inst, texts)
            side = m17.side_file(played, wording, LOOP, "m18")  # = <run folder>/m18.json (SIDE)
            if side.exists():
                continue
            drop_unchecked(side.parent)
            before, began = llm.usage.snapshot(), time.monotonic()
            play(played, m17.CONTROLLER, policy, llm, study=m17.wording_study(wording, "m18"), root=LOOP)
            share = gpu_checked(side.parent, MODEL)
            after = llm.usage.snapshot()
            usage = {k: round(after[k] - before[k], 3) for k in after}
            side.write_text(json.dumps({"model": MODEL, "policy": label, "revision": revision, "usage": usage,
                                        "wall_s": round(time.monotonic() - began, 1), "gpu_share": share}))
            print(f"[{n}/{len(instances)}] {inst.name} {wording}: {usage['calls']} calls", flush=True)


def benchmark_run() -> None:
    """The dev benchmark's LLM + RL with v18 and the fix, into its own study (M16's m16_tqc runs stay as they were).
    Played here one run at a time, not through eval/benchmark.py's `play_matrix`, so the GPU is checked after every
    run: a run that ends off the GPU is removed and played again on the next start. Resumable."""
    revision = guard(spent_name=None)
    check_digest(MODEL)
    base = json.loads((BENCH_RESULTS / BASE_STUDY / "policy.json").read_text())["policy"]
    if Path(base) != BENCH_POLICY:
        raise SystemExit(f"{BASE_STUDY} played {base}, not {BENCH_POLICY}: the pairs would not compare")
    skip = dropped()  # the instances M09b's parse check left out, as play_matrix does
    instances = [i for i in dev_instances(FAMILIES, PER_FAMILY) if i.name not in skip]
    (BENCH_RESULTS / BENCH_STUDY).mkdir(parents=True, exist_ok=True)
    (BENCH_RESULTS / BENCH_STUDY / "policy.json").write_text(json.dumps({"policy": str(BENCH_POLICY)}))
    ready(MODEL)
    llm = OllamaClient(model=MODEL)
    for n, inst in enumerate(instances, 1):
        work = work_of(inst, "proposed", BENCH_STUDY, BENCH_RESULTS)
        if (work / SIDE).exists():
            continue
        drop_unchecked(work)
        play(inst, "proposed", BENCH_POLICY, llm, BENCH_STUDY, BENCH_RESULTS)
        share = gpu_checked(work, MODEL)
        (work / SIDE).write_text(json.dumps({"model": MODEL, "revision": revision, "gpu_share": share}))
        print(f"[{n}/{len(instances)}] {inst.name}", flush=True)


def unchecked_runs(study: str = BENCH_STUDY) -> list[Path]:
    """Runs of the study with no side file: cut before their GPU check, so the study isn't complete."""
    return [p.parent for p in sorted((BENCH_RESULTS / study).rglob("run.json")) if not (p.parent / SIDE).exists()]


def benchmark_rows(study: str = BENCH_STUDY, base: str = BASE_STUDY) -> list[dict]:
    """LLM + RL with the fix minus M16's runs, paired by intent, with M09d's cluster bootstrap by instance; the
    registered reading on all families, each family descriptive. The reading is given only on complete data: every
    intent of the base paired, and every run of the study GPU-checked. Otherwise `reading` stays empty."""
    new, old = proposed_met(study), proposed_met(base)
    keys = sorted(set(new) & set(old))
    if not keys:
        return []
    complete = set(new) == set(old) and not unchecked_runs(study)
    rows = []
    for family in [None, *FAMILIES]:
        mine = [k for k in keys if family is None or new[k][0] == family]
        if not mine:
            continue
        by_instance: dict[str, list[float]] = collections.defaultdict(list)
        for k in mine:
            by_instance[k[0]].append(new[k][1] - old[k][1])
        groups = [np.array(v) for v in by_instance.values()]
        low, high = interval(bootstrap_means(groups), 0.95)
        diff = float(np.concatenate(groups).mean())
        rows.append({"part": "benchmark", "group": family or "all families", "intents": len(mine),
                     "instances": len(groups), "mean_met": round(float(np.mean([new[k][1] for k in mine])), 4),
                     f"{base}_mean_met": round(float(np.mean([old[k][1] for k in mine])), 4),
                     "mean_diff": round(diff, 4), "low_95": round(low, 4), "high_95": round(high, 4),
                     "complete": complete,
                     "reading": ("non-inferior" if low >= -MARGIN else "not shown")
                     if family is None and complete else ""})
    return rows


# ---------------------------------------------------------------- the tables


def arms() -> list[tuple[str, str, Path, list[dict]]]:
    """(set, model, folder of raw replies, labelled intents) for every arm on disk. OTel is English only, so each
    OTel arm has a qwen3:8b arm on the same English intents: on m18/general, the English part of Part A′'s replies
    (the same replies, not a second scoring); on m17/general, M17's Part A."""
    m18_rows = load_general()
    m18_en = [r for r in m18_rows if r["lang"] == "en"]
    m17_en = [r for r in m17.load_general() if r["lang"] == "en"]
    out = [("m18/general", MODEL, extraction_dir("m18_general"), m18_rows),
           ("m18/general, English", MODEL, extraction_dir("m18_general"), m18_en),
           ("m18/general, English", OTEL, extraction_dir("m18_general_otel"), m18_en),
           ("m17/general, English", MODEL, M17_REPLIES, m17_en),
           ("m17/general, English", OTEL, extraction_dir("m17_general_otel"), m17_en)]
    return [a for a in out if replies(a[2], a[1])]


def item_rows() -> list[dict]:
    """One row per arm and intent: the label, the raw and the guarded kinds (majority of the repeats), the guards."""
    table = []
    for group, model, folder, rows in arms():
        labels = {r["id"]: r for r in rows}
        runs = replies(folder, model, set(labels))
        raw, guarded = kinds(runs, labels, False), kinds(runs, labels, True)
        for item in runs[0]:
            label = labels[item["id"]]
            first = scored(item, label["expected"], guarded=True)
            table.append({"set": group, "model": model, "id": item["id"], "lang": label["lang"],
                          "label_understood": label["expected"]["understood"], "contested": bool(label.get("contested")),
                          "raw_kind": m17.majority(raw[item["id"]]), "guarded_kind": m17.majority(guarded[item["id"]]),
                          "raw_kinds": " ".join(raw[item["id"]]), "guarded_kinds": " ".join(guarded[item["id"]]),
                          "guards_first": " ".join(first["guards"]), "raw_first": json.dumps(item["got"], ensure_ascii=False),
                          "guarded_first": json.dumps(first["got"], ensure_ascii=False), "text": item["text"]})
    return table


def summary_rows(items: list[dict]) -> list[dict]:
    """Each arm's kinds, raw and guarded (descriptive; contested labels on their own line), and Part A′'s registered
    reading, given only when every repeat is on disk (a cut run would read on fewer replies than registered)."""
    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for item in items:
        groups[(item["set"], item["model"])].append(item)
    out = []
    for (group, model), mine in sorted(groups.items()):
        repeats = min(len(i["raw_kinds"].split()) for i in mine)
        firm = [i for i in mine if not i["contested"]]
        contested = [i for i in mine if i["contested"]]
        for arm in ("raw", "guarded"):
            for kind in m17.KINDS:
                count = sum(i[f"{arm}_kind"] == kind for i in firm)
                out.append(m17.share_row(f"{group}, {model}", f"{arm}: {kind}", count, len(firm),
                                         f"intents whose majority of {repeats} replies was {kind}, labels not contested"))
            if contested:
                count = sum(i[f"{arm}_kind"] == "silent_wrong" for i in contested)
                out.append(m17.share_row(f"{group}, {model}", f"{arm}: silent_wrong, contested labels", count,
                                         len(contested), f"contested intents ({' '.join(i['id'] for i in contested)})"
                                                         " whose majority was a silent wrong; not in the reading"))
        if group == "m18/general" and model == MODEL:
            reading = a_prime_reading({i["id"]: i["raw_kind"] for i in mine}, {i["id"]: i["guarded_kind"] for i in mine},
                                      {i["id"] for i in contested})
            complete = repeats == REPEATS
            out.append({"part": "A′ (registered)", "group": f"{group}, {model}", "value": reading["guarded_silent_wrongs"],
                        "k": reading["raw_silent_wrongs"], "n": reading["n"],
                        "what": f"silent wrongs guarded (value) and raw (k) on {reading['n']} uncontested intents; "
                                f"right raw but not guarded: {' '.join(reading['lost']) or 'none'}"
                                + ("" if complete else f"; only {repeats} of {REPEATS} repeats on disk, no reading"),
                        "reading": reading["reading"] if complete else ""})
    return out


def loop_rows() -> list[dict]:
    """B′'s runs, and its paired difference beside M17's (read from M17-summary.csv, not retyped)."""
    rows = m17.run_rows(LOOP, "m18")
    out = [dict(r, part=f"B′ {r['part']}", reading="") for r in m17.loop_summary(rows)] if rows else []  # descriptive
    with (DATA / "M17-summary.csv").open(encoding="utf-8") as fh:
        m17_diff = next((r for r in csv.DictReader(fh) if r["part"] == "loop, paraphrase minus template"), None)
    if m17_diff:
        out.append({"part": "B′ beside M17", "group": "M17 (LLM reflect, no guards)", "value": m17_diff["value"],
                    "low_95": m17_diff["low_95"], "high_95": m17_diff["high_95"], "n": m17_diff["n"],
                    "what": "M17's paired paraphrase minus template, copied from M17-summary.csv"})
    return out


def regression_rows(totals: list[dict]) -> list[dict]:
    """The regression's count per set (descriptive): how many understood replies the guards change, and how."""
    return [{"part": "regression (descriptive)", "group": t["set"], "value": t["changed"], "n": t["understood_replies"],
             "right_to_wrong": t["right_to_wrong"], "wrong_to_right": t["wrong_to_right"],
             "what": "recorded understood replies (n) the guards change (value); right/wrong only where a label exists"}
            for t in totals]


def fired_rows() -> list[dict]:
    """How often the guards fired in the parse steps of the loop and benchmark runs (descriptive, from each run's
    events.jsonl). Where they never fire, the run measures reflect by rule alone; the parse is the same as before."""
    studies = (("benchmark", BENCH_STUDY, BENCH_RESULTS / BENCH_STUDY),
               ("B′ loop", "template", LOOP / "m18_template"), ("B′ loop", "paraphrase", LOOP / "m18_paraphrase"))
    out = []
    for part, group, folder in studies:
        steps = [e["data"] for f in sorted(folder.rglob("events.jsonl")) for e in m17.read_jsonl(f)
                 if e.get("event") == "agent_step" and (e.get("data") or {}).get("node") == "parse"]
        if not steps:
            continue
        fired = collections.Counter(g for d in steps for g in d.get("guards") or [])
        out.append({"part": f"{part}, guards fired (descriptive)", "group": group,
                    "value": sum(bool(d.get("guards")) for d in steps), "n": len(steps),
                    "what": "parse steps (n) where a guard fired (value): "
                            + (", ".join(f"{g} {c}" for g, c in sorted(fired.items())) or "none")})
    return out


def table() -> list[dict]:
    """docs/learn/data/M18-*.csv from the results on disk; every registered reading waits for complete data."""
    items = item_rows()
    bench = benchmark_rows()
    summary = summary_rows(items) + regression_rows(regression()[1]) + loop_rows() + bench + fired_rows()
    write_csv(DATA / "M18-items.csv", items)
    write_csv(DATA / "M18-summary.csv", summary)
    runs = m17.run_rows(LOOP, "m18")
    if runs:
        write_csv(DATA / "M18-runs.csv", runs)
    if bench:
        write_csv(DATA / "M18-benchmark.csv", bench)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-set", action="store_true", help="the fresh blind set against its sources and rules")
    parser.add_argument("--regression", action="store_true", help="the guards on recorded replies -> M18-regression.csv")
    parser.add_argument("--extraction", action="store_true", help="Part A′: qwen3:8b on m18/general (needs --final)")
    parser.add_argument("--otel", action="store_true", help="the LTM arm on both sets' English intents (needs --final)")
    parser.add_argument("--final", action="store_true", help="required for scored calls: each set is scored once")
    parser.add_argument("--loop", action="store_true", help="B′: M17's Part B instances with the fix")
    parser.add_argument("--benchmark-run", action="store_true", help="the dev benchmark's LLM + RL with the fix")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    if args.check_set:
        items = load_general(labelled=False)
        problems = check_set(items, load_sources())
        print("\n".join(problems) if problems else f"{len(items)} items: clean")
        if problems:
            raise SystemExit(1)
    if args.regression:
        rows, totals = regression()
        write_csv(DATA / "M18-regression.csv", rows)
        for t in totals:
            print(t)
    if (args.extraction or args.otel) and not args.final:
        raise SystemExit("a scored set is scored once: add --final")
    if args.extraction:
        score("m18/general")
    if args.otel:
        score("m17/general/otel")
        score("m18/general/otel")
    if args.loop:
        loop()
    if args.benchmark_run:
        benchmark_run()
    if args.table:
        for row in table():
            print(row)


if __name__ == "__main__":
    main()
