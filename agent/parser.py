"""Rule-based intent parser: the regex twin of the LLM's parse step (M04a; kept in M04b).

Turns operator text, in French or English, into a ParsedIntent (agent/schema.py): the facts,
nothing decided. Used by the rule-based agent (RIC_AGENT=rules: CI, fallback without Ollama)
and as the baseline of the extraction score (eval/extraction.py).
    "garantir 10 Mb/s au slice URLLC pendant 10 minutes"
    "prioritise eMBB for 30 min"
    "latence URLLC < 5 ms et 20 Mb/s pour le best effort pendant 1 h"

It extracts, it does not judge: an impossible value is passed on, and the verifier rejects it
with a reason. When it cannot find anything it understands, it says so instead of guessing.

Rules, applied to the text in lower case and without accents, split into clauses at
"," (not a decimal comma), ";", " et ", " and ":
- slice names: embb / urllc / "best effort" (or "slice be");
- "X Mb/s" in a clause = minimum throughput for the slice named in that clause (or the only
  slice named in the whole text);
- "latence/latency ... Y ms" = the URLLC latency bound;
- prioriser/prioritise/protect/favour <slice> = the priority slice;
- "pendant/for/durant N min|s|h" = duration (null when not stated).

`grounding` (M18) is the other half of this file: deterministic guards on the LLM's parse, so the
model cannot hand the verifier a slice or a priority the text does not state.
"""

import re
import unicodedata

from agent.schema import NOTHING_TO_DO, ParsedIntent, SliceNumbers, clarify
from verifier.objective import SLICES


SLICE_PATTERNS = {
    "embb": r"\bembb\b|\bhaut debit\b|\bbroadband\b",
    "urllc": r"\burllc\b",
    "be": r"\bbest[ -]?effort\b|\b(?:slice|tranche)\s+be\b|\bbe\s+slice\b",
}
NUMBER = r"(\d+(?:[.,]\d+)?)"
THROUGHPUT = re.compile(NUMBER + r"\s*(?:mb/?s|mbit/?s|mbps)\b")
LATENCY = re.compile(r"\b(?:latence|latency|delai|delay)\b[^0-9]*" + NUMBER + r"\s*ms\b")
PRIORITY = re.compile(
    r"\b(?:prioriti[sz]e[sd]?|prioriser|prioritaire|priorite|priority|proteger|protect|favoriser|favou?r)\b"
)
DURATION = re.compile(r"\b(?:pendant|durant|for)\s+" + NUMBER + r"\s*(h|heures?|hours?|min|minutes?|s|sec|secondes?|seconds?)\b")
CLAUSE_SPLIT = re.compile(r"(?<!\d),|,(?!\d)|;|\bet\b|\band\b")  # not the decimal comma of "15,5"


def normalise(text: str) -> str:
    """Lower case, accents removed ("Latence élevée" -> "latence elevee")."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def number(raw: str) -> float:
    return float(raw.replace(",", "."))


def slices_in(text: str) -> list[str]:
    return [s for s in SLICES if re.search(SLICE_PATTERNS[s], text)]


def duration_s(text: str) -> float | None:
    """The stated duration in seconds, or None when none is stated."""
    match = DURATION.search(text)
    if match is None:
        return None
    value, unit = number(match.group(1)), match.group(2)
    if unit.startswith("h"):
        return value * 3600.0
    if unit.startswith("m"):
        return value * 60.0
    return value


def parse_facts(text: str) -> ParsedIntent:
    """The facts of an intent (agent/schema.py ParsedIntent), by regular expressions.

    The rule-based twin of the LLM's parse step: same output, so the same graph and the same
    scorer (eval/extraction.py) work with both. Priority is set only by an explicit priority
    word; a guarantee alone is a fact, not a priority (the plan step decides the weights).
    """
    norm = normalise(text)
    named = slices_in(norm)
    targets: dict[str, float] = {}
    priority: list[str] = []
    bound: float | None = None

    not_understood = clarify

    for clause in CLAUSE_SPLIT.split(norm):
        here = slices_in(clause)
        slice_ = here[0] if len(here) == 1 else (named[0] if len(named) == 1 else None)
        thr = THROUGHPUT.search(clause)
        if thr is not None:
            if slice_ is None:
                return not_understood(f"which slice should get {thr.group(0)}?")
            targets[slice_] = number(thr.group(1))
        lat = LATENCY.search(clause)
        if lat is not None:
            if slice_ not in (None, "urllc"):
                return not_understood(f"latency bounds exist only for URLLC, not {slice_}: which slice?")
            bound = number(lat.group(1))
        if PRIORITY.search(clause) and slice_ is not None:
            priority.append(slice_)

    if not targets and bound is None and not priority:
        return not_understood("no throughput target, latency bound or priority found: what should change?")
    return ParsedIntent(
        understood=True,
        clarification=None,
        priority=priority[0] if priority else None,
        min_thr_mbps=SliceNumbers(**{s: targets.get(s) for s in SLICES}),
        max_latency_ms=bound,
        duration_s=duration_s(norm),
    )


# ---------------------------------------------------------------- M18: guards on the LLM's parse
# Each guard applies a label rule of eval/intents/README.md, on the normalised text. They only
# turn a reply into a question (G1, G2) or drop a priority (G3): they never add a fact.

# Rule 4's closed list and rule 8's variants, with their French forms, hyphens and inflections (an
# inflection must not turn a right reply into a question): words that name a slice without its
# name. Checked together with SLICE_PATTERNS, the names themselves (unchanged, so the rule
# parser's reference scores stay comparable).
SLICE_WORDS = {
    "embb": r"\bvideos?\b|\bstreaming\b|\bhaut[ -]debit\b",
    "urllc": (r"(?<!non-)(?<!non )\bcritical\b|\b(?:slice|tranche) critique\b|\breal[ -]?time\b|\btemps[ -]reel\b"
              r"|\brobot(?:s|ic|ique|iques)?\b|\b(?:ultra[ -]?)?low[ -]?latenc(?:y|ies)\b"
              r"|\b(?:(?:ultra|tres)[ -]?)?faible latence\b|\blatence (?:(?:ultra|tres)[ -]?)?faible\b"),
    "be": r"\bbackground\b|\bback-?ups?\b|\btrafic de fond\b|\ble reste\b",
}
# Rule 9: the cell controls the downlink. "montant" only as a direction ("débit montant"), not
# "le montant" (the amount). "upload" is not in rule 9's list but is a rate for the uplink.
UPLINK = re.compile(r"\bup-?links?\b|\bupstream\b|\bupload\w*"
                    r"|\b(?:debits?|liens?|liaisons?|voies?|sens|trafics?|flux)\s+montant(?:e|s|es)?\b")
# Rule 2's words, by their stems: broader than PRIORITY above, so that an inflection the parser
# does not list ("protects", "favorise") never makes G3 drop a priority the operator stated.
PRIORITY_WORD = re.compile(r"\b(?:priori\w*|protect\w*|proteg\w*|favou?r\w*|favoris\w*)")

UPLINK_QUESTION = ("La cellule ne contrôle que le sens descendant : un débit montant est hors périmètre. / "
                   "The cell controls the downlink only: an uplink rate is out of scope.")
SLICE_NAMES = {"embb": "eMBB", "urllc": "URLLC", "be": "best effort"}


def used_slices(facts: ParsedIntent) -> list[str]:
    """The slices a parse puts something on: a throughput target, the priority, URLLC for a latency bound."""
    used = [s for s in SLICES if getattr(facts.min_thr_mbps, s) is not None]
    if facts.priority is not None:
        used.append(facts.priority)
    if facts.max_latency_ms is not None:
        used.append("urllc")
    return list(dict.fromkeys(used))  # in order, once each


def names_slice(norm: str, slice_: str) -> bool:
    """Whether the normalised text names the slice: its name, or a word of rule 4 / rule 8."""
    return re.search(SLICE_PATTERNS[slice_], norm) is not None or re.search(SLICE_WORDS[slice_], norm) is not None


def grounding(facts: ParsedIntent, text: str) -> tuple[ParsedIntent, list[str]]:
    """M18's guards on an understood parse: (the facts to use, the guards that changed them).

    M17 found replies the verifier cannot catch, because their values are legal: a slice picked
    when the text names none, an uplink rate read as downlink, a priority made from a guarantee.
    Plain Python, so the same text and reply always give the same result:
    - G2 (rules 9, 11): an uplink word -> ask back; the whole message is out of scope;
    - G3 (rule 2): a priority with no priority word in the text is dropped, the rest kept;
    - G1 (rules 4, 5, 8): every slice the facts use must be named -> otherwise ask which.
    G3 runs before G1, so an invented priority on an unnamed slice is dropped, not asked about.
    """
    if not facts.understood:
        return facts, []
    norm = normalise(text)
    if UPLINK.search(norm):
        return clarify(UPLINK_QUESTION), ["G2"]
    fired = []
    if facts.priority is not None and not PRIORITY_WORD.search(norm):
        facts = facts.model_copy(update={"priority": None})
        fired.append("G3")
    unnamed = [s for s in used_slices(facts) if not names_slice(norm, s)]
    if unnamed:
        name = SLICE_NAMES[unnamed[0]]
        return clarify(f"La demande ne nomme pas le slice {name} : lequel ? / "
                       f"The request does not name the {name} slice: which slice do you mean?"), [*fired, "G1"]
    if not facts.states_something():  # the dropped priority was all there was
        return clarify(NOTHING_TO_DO), fired
    return facts, fired
