"""M18: collect the outside sentences of the fresh blind set (m18/general), with M17's machinery.

  uv run python -m eval.m18_harvest --stackexchange          M18's fixed queries; questions M17 looked at are skipped
  uv run python -m eval.m18_harvest --draw-datasets DIR      the seed-18 draw; rows M17 drew are left out
  uv run python -m eval.m18_harvest --translate ID [ID ...]  register rows (English) into French, by Nemotron on NIM

Why a fresh set: M17's 28 items are spent (eval/spent.py), and M18's guards (agent/parser.py `grounding`) were written
from M17's errors. Scoring the guards on the sentences they were written from would only show that they fix what they
were written to fix. So the guards were committed first (c63e654), and the queries, the seed and the draw sizes
below were fixed on 2026-12-07, after that commit and before any result was read.

Everything else is M17's (eval/m17_harvest.py): the sentence rule, one candidate per question, at most 3 per query, the
licence check, the translation prompt and model. The sources, the edit rules and the curator's only freedom (rejecting
a candidate that asks nothing of a network, with the reason written down) are described in eval/intents/README.md.
Raw API replies are kept in eval/results/m18/harvest/ (git-ignored): a second run reuses them and spends no quota.
"""

import argparse
import json
from pathlib import Path

from agent.llm import NimClient
from eval import m17_harvest as M17H
from eval.m17 import load_sources, read_jsonl

INTENTS_DIR = Path("eval/intents")
SOURCES = INTENTS_DIR / "m18_sources.jsonl"
TRANSLATIONS = INTENTS_DIR / "m18_translations.jsonl"
HARVEST_LOG = INTENTS_DIR / "m18_harvest_log.jsonl"
HARVEST = Path("eval/results/m18/harvest")
M17_LOG = INTENTS_DIR / "m17_harvest_log.jsonl"  # every sentence M17 looked at, committed
SITE_IDS = {"networkengineering": "ne", "superuser": "su", "serverfault": "se"}  # register ids: se-<site>-<question>

# Fixed on 2026-12-07, before any result was read. The same three sites and the same kinds of request as M17
# (guarantees, minimums, latency, priority, video, real-time, backups), in words M17's queries did not use. No query
# asks for "uplink" or "downlink": the queries must not go looking for what a guard catches.
QUERIES = (
    ("networkengineering", "network slicing"),
    ("networkengineering", "guarantee throughput video"),
    ("networkengineering", "low latency real time traffic"),
    ("networkengineering", "prioritize critical traffic"),
    ("networkengineering", "minimum bandwidth guarantee qos"),
    ("networkengineering", "bandwidth allocation per class"),
    ("networkengineering", "qos policy video conferencing"),
    ("networkengineering", "voice video priority queue bandwidth"),
    ("superuser", "prioritize streaming over downloads"),
    ("superuser", "guarantee bandwidth video call"),
    ("superuser", "reduce latency online gaming"),
    ("superuser", "give priority to one application bandwidth"),
    ("superuser", "bandwidth for video conference"),
    ("serverfault", "guarantee bandwidth backup"),
    ("serverfault", "prioritize real time traffic"),
    ("serverfault", "minimum bandwidth per service"),
    ("serverfault", "reserve bandwidth for video streaming"),
    ("serverfault", "latency sensitive application qos"),
)
# Round 2, fixed on 2026-12-07 after round 1 and before its own results were read: the API matches every word of a
# query, so 8 of round 1's 18 longer queries matched no question, and the round gave 8 candidates, most of them asking
# nothing of a network. Shorter queries, the same sites, rule and per-query cap.
QUERIES_ROUND_2 = (
    ("networkengineering", "qos video"),
    ("networkengineering", "latency guarantee"),
    ("networkengineering", "bandwidth reservation"),
    ("networkengineering", "priority voice"),
    ("networkengineering", "5g qos"),
    ("superuser", "prioritize bandwidth"),
    ("superuser", "qos streaming"),
    ("superuser", "bandwidth guarantee"),
    ("superuser", "latency priority"),
    ("serverfault", "qos bandwidth guarantee"),
    ("serverfault", "prioritize video traffic"),
    ("serverfault", "minimum bandwidth"),
    ("serverfault", "traffic priority latency"),
)
# Round 3, fixed on 2026-12-08 after rounds 1-2 and the papers, before its own results were read (Souhail's choice):
# rounds 1-2 kept 20 candidates, only 6 of them in scope, and the papers' 11 example intents were all out of scope,
# so with the out-of-scope cap at 1/2 the set would hold about 30 items, 23 in English, short of the plan's 40 and 28.
# The same short form as round 2. More ORION rows would top up the English set only if this round left it short of
# 28; it did not (30 English items), so no top-up was drawn.
QUERIES_ROUND_3 = (
    ("networkengineering", "guaranteed throughput"),
    ("networkengineering", "sla latency"),
    ("networkengineering", "video priority"),
    ("networkengineering", "realtime traffic"),
    ("superuser", "streaming bandwidth"),
    ("superuser", "video call priority"),
    ("superuser", "gaming latency"),
    ("superuser", "minimum bandwidth"),
    ("serverfault", "guaranteed bandwidth"),
    ("serverfault", "video streaming qos"),
    ("serverfault", "voip priority"),
    ("serverfault", "backup priority"),
    ("serverfault", "low latency"),
)
ROUNDS = (QUERIES, QUERIES_ROUND_2, QUERIES_ROUND_3)

# The datasets' draw: (rows drawn, of which the first go to the English set). ORION's rows are slice requests with
# numbers; in M17's draw, every Contract-based row was a relative change and every Lumi row a cap or a quota (8 of 8
# out of scope), so these two are drawn small: they would only fill the out-of-scope share.
DATASET_SEED = 18
DRAW = {"contract": (2, 1), "orion": (8, 4), "lumi": (2, 1)}


def m17_questions(log: list[dict]) -> set[tuple[str, int]]:
    """The Stack Exchange questions M17 looked at, as (site, question id): M18 never takes one again."""
    sites = {abbr: site for site, abbr in SITE_IDS.items()}
    out = set()
    for row in log:
        if row.get("source") == "stackexchange":
            _, abbr, question = row["id"].split("-")
            out.add((sites[abbr], int(question)))
    return out


def m17_texts(log: list[dict]) -> set[str]:
    """Every sentence M17 looked at, squashed: a dataset row with one of these texts is not drawn again (matched by
    text, not by index, in case a dataset file changed since M17 read it)."""
    return {" ".join(row["text"].split()) for row in log}


def draw(rows: dict[str, list[str]], seen: set[str]) -> dict[str, list[int]]:
    """M18's seeded draw over each dataset's rows, the ones M17 looked at left out."""
    exclude = {name: {i for i, text in enumerate(texts) if " ".join(text.split()) in seen} for name, texts in rows.items()}
    return M17H.draw_datasets({n: len(r) for n, r in rows.items()}, seed=DATASET_SEED,
                              counts={n: DRAW[n][0] for n in DRAW}, exclude=exclude)


def main() -> None:
    from eval.m09i import NIM_EXTRA  # imported here, as in eval/m17_harvest.py: the harvest's tests don't need M09i

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stackexchange", action="store_true", help="run the fixed queries, write the candidates")
    parser.add_argument("--draw-datasets", metavar="DIR", type=Path, help="the seeded draw, from downloaded files")
    parser.add_argument("--translate", nargs="+", metavar="ID", help="register rows to translate into French")
    args = parser.parse_args()
    log = read_jsonl(M17_LOG)
    if args.stackexchange:
        rows = M17H.harvest(ROUNDS, HARVEST, seen=m17_questions(log))
        print(f"{len(rows)} candidates from {sum(len(q) for q in ROUNDS)} queries -> {HARVEST / 'candidates.jsonl'}")
    if args.draw_datasets:
        rows = {name: M17H.dataset_rows(name, (args.draw_datasets / f).read_text(encoding="utf-8"))
                for name, (f, _, _, _) in M17H.DATASETS.items()}
        for name, picks in draw(rows, m17_texts(log)).items():
            for k, i in enumerate(picks):
                print(f"d-{name}-{i} ({'EN set' if k < DRAW[name][1] else 'pool'}): {rows[name][i]}")
    if args.translate:
        register = load_sources(SOURCES, TRANSLATIONS)
        done = {r["translated_from"] for r in read_jsonl(TRANSLATIONS)} if TRANSLATIONS.exists() else set()
        if any(register[i]["lang"] != "en" or register[i].get("translated_from") for i in args.translate):
            raise SystemExit("only English register rows are translated")
        new = M17H.translate([register[i] for i in args.translate if i not in done], NimClient(extra=NIM_EXTRA))
        with TRANSLATIONS.open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
        for r in new:
            print(f"{r['translated_from']}: {r['text']}")


if __name__ == "__main__":
    main()
