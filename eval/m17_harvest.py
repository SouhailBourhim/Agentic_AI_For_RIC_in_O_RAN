"""M17: collect the outside sentences the blind set and the paraphrases are made from.

  uv run python -m eval.m17_harvest --stackexchange          the fixed queries; one candidate sentence per question
  uv run python -m eval.m17_harvest --translate ID [ID ...]  register rows (English) into French, by a non-Claude model
  uv run python -m eval.m17_harvest --draw-datasets DIR      the seed-17 draw from the three datasets (files in DIR)

Why: every intent so far was written by one author (a Claude model). M17 takes its wording from text other people wrote.
To keep the curator from picking the sentences that suit them, the queries and the sentence rule are fixed here, in
code, before any result is read; the curator then only rejects a candidate that is not a request to a network, with
the reason written down (eval/intents/README.md, M17).

- Stack Exchange: the public API (api.stackexchange.com, no key: 300 requests a day; the web fetch tool is blocked on
  these sites). Posts are under CC BY-SA, so each kept sentence names its author and links the post.
- Translation: the French half has too few native sentences (French forums yield about one request per 15 threads),
  so English register rows not used elsewhere are translated by Nemotron on NIM's free tier (agent.llm.NimClient,
  request ceiling unchanged, EUR 0), not by the curator. Each translation is a row of its own, with the model and the
  prompt, in eval/intents/m17_translations.jsonl.
Raw API replies are kept in eval/results/m17/harvest/ (git-ignored): a second run reuses them and spends no quota.
"""

import argparse
import csv
import gzip
import hashlib
import html
import io
import json
import random
import re
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from agent.llm import NimClient

HARVEST = Path("eval/results/m17/harvest")
CANDIDATES = HARVEST / "candidates.jsonl"
SE_API = "https://api.stackexchange.com/2.3/search/advanced"
PAGE = 10  # questions per query, in the API's relevance order
PER_QUERY = 3  # at most this many candidates from one query, so no single query fills the set

# Fixed on 2026-12-05 before any result was read (one probe of the first query's titles had been run to check that
# the API answers). Sites: the network engineers' site first; superuser and serverfault for home and office networks.
QUERIES = (
    ("networkengineering", "guarantee bandwidth"),
    ("networkengineering", "minimum bandwidth video"),
    ("networkengineering", "prioritize voip latency"),
    ("networkengineering", "qos cameras"),
    ("networkengineering", "reserve bandwidth"),
    ("superuser", "prioritize traffic bandwidth"),
    ("superuser", "guarantee bandwidth streaming"),
    ("superuser", "low latency gaming qos"),
    ("serverfault", "limit backup bandwidth"),
    ("serverfault", "qos priority bandwidth schedule"),
)
# Round 2, fixed on 2026-12-05 after round 1 and before its own results were read: round 1 gave 12 candidates, about half
# of them not requests to a network, short of the English forum quota (up to 12 kept). Same rule, same per-query cap.
QUERIES_ROUND_2 = (
    ("networkengineering", "guarantee minimum bandwidth voice"),
    ("networkengineering", "prioritize video conference traffic"),
    ("networkengineering", "low latency traffic priority queue"),
    ("superuser", "reserve bandwidth for one computer"),
    ("superuser", "router qos prioritize zoom calls"),
    ("serverfault", "guarantee bandwidth for application"),
    ("serverfault", "traffic shaping latency sensitive"),
    ("serverfault", "bandwidth priority during business hours"),
)
ROUNDS = (QUERIES, QUERIES_ROUND_2)

# The sentence rule: a request (someone needs, wants or asks for something) about a traffic, QoS or time object.
REQUEST = re.compile(r"\b(i|we)\s+(need|want|would like|'d like|must|have to|require|wish)\b|"
                     r"\b(guarantee|reserve|prioriti[sz]e|allocate|ensure|dedicate)\b", re.IGNORECASE)
OBJECT = re.compile(r"\b(bandwidth|throughput|mbps|mbit|mb/s|kbps|latency|delay|ping|jitter|priority|qos|video|"
                    r"stream\w*|voip|voice|calls?|cameras?|gaming|games?|backups?)\b", re.IGNORECASE)
MAX_WORDS = 45  # longer sentences are context, not a request an operator would type

# The public intent datasets: file name in --draw-datasets' DIR, where to download it, rows drawn, of which the first
# go to the English set (the EN dataset quota is 4) and the rest to the translation pool. Drawn in this order.
DATASETS = {
    "contract": ("contract_1shot.json", "https://raw.githubusercontent.com/bmw-ece-ntust/Contract-based_Agentic_Intent_"
                 "Framework/master/testcase/INFOCOM_TestCase_1Shot.json", 3, 1),
    "orion": ("orion.csv", "https://raw.githubusercontent.com/Centro-Innova/ORION/main/src/test/intent_dataset.csv", 6, 2),
    "lumi": ("lumi_intents.yml", "https://raw.githubusercontent.com/lumichatbot/chatbot/master/nlu-engine/data/"
             "intents.yml", 5, 1),
}
DATASET_SEED = 17

TRANSLATE_PROMPT = ("Translate this network operator's request into French, the way a French network operator would "
                    "type it. Keep every number and unit exactly as written. Reply with the French text only.")


def raw_path(site: str, query: str, root: Path = HARVEST) -> Path:
    return root / f"{site}__{query.replace(' ', '_')}.json"


def fetch(site: str, query: str, root: Path = HARVEST) -> dict:
    """One query's reply, from disk if it was fetched before (the harvest can be replayed without the network).
    `root`: where the raw replies are kept (M18 keeps its own, eval/m18_harvest.py)."""
    path = raw_path(site, query, root)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    params = urllib.parse.urlencode({"order": "desc", "sort": "relevance", "q": query, "site": site,
                                     "pagesize": PAGE, "filter": "withbody"})
    with urllib.request.urlopen(urllib.request.Request(f"{SE_API}?{params}"), timeout=30) as response:
        data = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
    reply = json.loads(data)
    if "error_message" in reply:
        raise SystemExit(f"{site} {query!r}: {reply['error_message']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reply, ensure_ascii=False, indent=1), encoding="utf-8")
    return reply


def sentences(body_html: str) -> list[str]:
    """A post's prose as sentences: code blocks and quotes dropped (configurations aren't requests), tags stripped."""
    text = re.sub(r"<(pre|code|blockquote)\b.*?</\1>", " ", body_html, flags=re.DOTALL | re.IGNORECASE)
    text = html.unescape(re.sub(r"<[^>]+>", "\n", text))
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [" ".join(p.split()) for p in parts if p.strip()]


def candidate(body_html: str) -> str | None:
    """The question's first sentence that is a request about a traffic, QoS or time object; one with a number first."""
    fit = [s for s in sentences(body_html) if REQUEST.search(s) and OBJECT.search(s) and len(s.split()) <= MAX_WORDS]
    with_number = [s for s in fit if re.search(r"\d", s)]
    return (with_number or fit or [None])[0]


def candidates(replies: list[tuple[str, str, dict]], seen: set | None = None) -> list[dict]:
    """One candidate per question, taken across the queries in turn (each query's first result, then the second...),
    never the same question twice (`seen` carries the questions of earlier rounds), at most PER_QUERY per query.
    A question whose reply names no licence is skipped: the API leaves it out for closed questions, and text under
    an unknown licence is not reused."""
    out, taken = [], {}
    seen = seen if seen is not None else set()
    for rank in range(PAGE):
        for site, query, reply in replies:
            items = reply.get("items", [])
            if rank >= len(items) or taken.get(query, 0) >= PER_QUERY:
                continue
            item = items[rank]
            key = (site, item["question_id"])
            if key in seen:
                continue
            seen.add(key)
            text = candidate(item.get("body", ""))
            if text is None or not item.get("content_license"):
                continue
            taken[query] = taken.get(query, 0) + 1
            owner = item.get("owner", {})
            out.append({"site": site, "query": query, "rank": rank + 1, "question_id": item["question_id"],
                        "text": text, "url": item["link"], "licence": item.get("content_license", ""),
                        "attribution": f"{owner.get('display_name', 'unknown')} ({owner.get('link', '')})",
                        "title": html.unescape(item.get("title", ""))})
    return out


def harvest(rounds: tuple = ROUNDS, root: Path = HARVEST, seen: set | None = None) -> list[dict]:
    """Every round's candidates, written to `root`/candidates.jsonl. `seen`: questions to skip (M18 skips M17's)."""
    rows, seen = [], set(seen or ())
    for number, queries in enumerate(rounds, 1):
        replies = [(site, query, fetch(site, query, root)) for site, query in queries]
        rows += [dict(r, round=number) for r in candidates(replies, seen)]
    (root / "candidates.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf-8")
    return rows


def dataset_rows(name: str, text: str) -> list[str]:
    """A dataset file's intents as plain sentences, in file order. Contract-based: each test case's operator turn.
    ORION: the `intent` column. Lumi: the `build` intent's QoS examples, Rasa entity markup removed."""
    if name == "contract":
        return [case["conversation"][0] for case in json.loads(text)]
    if name == "orion":
        return [row["intent"] for row in csv.DictReader(io.StringIO(text), delimiter=";")]
    build = next(b for b in re.split(r"\n- intent: ", text) if b.startswith("build\n"))
    examples = [line.strip()[2:] for line in build.split("\n") if line.strip().startswith("- ")]
    qos = [e for e in examples if "qos_" in e or "rioritize" in e]
    return [re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", e) for e in qos]


def draw_datasets(sizes: dict[str, int], seed: int = DATASET_SEED, counts: dict[str, int] | None = None,
                  exclude: dict[str, set[int]] | None = None) -> dict[str, list[int]]:
    """Which rows of each dataset are drawn (indices into dataset_rows), one seeded draw for all three, so the
    picks are fixed before any row is read. M18 passes its own seed and counts, and the rows M17 drew as `exclude`."""
    rng = random.Random(seed)
    counts = counts or {name: DATASETS[name][2] for name in DATASETS}
    exclude = exclude or {}
    return {name: rng.sample([i for i in range(sizes[name]) if i not in exclude.get(name, set())], counts[name])
            for name in DATASETS}


def prompt_id() -> str:
    return hashlib.sha256(TRANSLATE_PROMPT.encode()).hexdigest()[:10]


def translate(rows: list[dict], llm) -> list[dict]:
    """French rows made from English register rows, one call each, at temperature 0 (the client's setting)."""
    out = []
    for row in rows:
        reply = llm.chat([{"role": "system", "content": TRANSLATE_PROMPT}, {"role": "user", "content": row["text"]}])
        out.append({"id": f"{row['id']}-fr", "lang": "fr", "text": reply.content.strip(), "translated_from": row["id"],
                    "translated_by": llm.model, "prompt": TRANSLATE_PROMPT, "prompt_id": prompt_id(),
                    "retrieved": date.today().isoformat()})
    return out


def main() -> None:
    # imported here: eval.m17 imports this module's neighbours, and the harvest's tests don't need M09i or M17
    from eval.m09i import NIM_EXTRA
    from eval.m17 import SOURCES, TRANSLATIONS, read_jsonl

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stackexchange", action="store_true", help="run the fixed queries, write the candidates")
    parser.add_argument("--translate", nargs="+", metavar="ID", help="register rows to translate into French")
    parser.add_argument("--draw-datasets", metavar="DIR", type=Path, help="the seeded draw, from downloaded files")
    args = parser.parse_args()
    if args.draw_datasets:
        rows = {name: dataset_rows(name, (args.draw_datasets / f).read_text(encoding="utf-8"))
                for name, (f, _, _, _) in DATASETS.items()}
        for name, picks in draw_datasets({n: len(r) for n, r in rows.items()}).items():
            for k, i in enumerate(picks):
                print(f"d-{name}-{i} ({'EN set' if k < DATASETS[name][3] else 'pool'}): {rows[name][i]}")
    if args.stackexchange:
        rows = harvest()
        print(f"{len(rows)} candidates from {sum(len(q) for q in ROUNDS)} queries -> {CANDIDATES}")
    if args.translate:
        register = {r["id"]: r for r in read_jsonl(SOURCES)}
        done = {r["translated_from"] for r in read_jsonl(TRANSLATIONS)} if TRANSLATIONS.exists() else set()
        todo = [register[i] for i in args.translate if i not in done]
        if any(register[i]["lang"] != "en" for i in args.translate):
            raise SystemExit("only English rows are translated")
        new = translate(todo, NimClient(extra=NIM_EXTRA))  # M09i's switch: no reasoning trace, short replies
        with TRANSLATIONS.open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
        for r in new:
            print(f"{r['translated_from']}: {r['text']}")


if __name__ == "__main__":
    main()
