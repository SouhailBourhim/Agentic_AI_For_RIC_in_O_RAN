"""The final report's numbers come from the project, not from memory. Every result in the .tex is written
\\resultat{C12}{+0,279} and every code constant \\constante{sim.reward.SHORTFALL_PENALTY}{2}; these checks read them
back. A result's numbers must appear in its claim's row of docs/CLAIMS.md, and a constant must equal the code's value,
so a stale or mistyped number fails CI. The checks also catch a citation missing from references.bib, a figure file
that doesn't exist, and, once the report is marked final, a chapter still to write."""

import importlib
import math
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
MAIN = DOCS / "Rapport_final_RIC_ORAN.tex"
CHAPTERS = DOCS / "report" / "chapitres"
CLAIMS = DOCS / "CLAIMS.md"
BIB = DOCS / "report" / "references.bib"
FIGURE_DIRS = (DOCS / "report" / "figures", DOCS / "report" / "figures" / "external", DOCS / "learn" / "img")

# A signed number as the report prints it (0,537, −0,307, +12) or as CLAIMS.md does (0.537, −0.307). Only a number
# standing alone: not the digits of an identifier such as C12, M17, F3 or qwen3:8b.
NUMBER = re.compile(r"(?<![\w.,])([+\-−]?)(\d+(?:[.,]\d+)?)(?![\w])")
RESULT = re.compile(r"\\resultat\{(C\d+)\}\{([^}]*)\}")
CONSTANT = re.compile(r"\\constante(?:\[([^\]]*)\])?\{([^}]*)\}\{([^}]*)\}")


def report_text() -> str:
    """The main file and every chapter, comments removed (a commented-out number is not printed)."""
    files = [MAIN, *sorted(CHAPTERS.glob("*.tex"))]
    return "\n".join(re.sub(r"(?<!\\)%.*", "", f.read_text(encoding="utf-8")) for f in files)


def numbers(text: str) -> list[tuple[str, str]]:
    """(sign, magnitude) of every number in text, in order: '−' for any minus sign, '.' for the decimal comma."""
    return [("−" if sign in "-−" and sign else sign, mag.replace(",", ".")) for sign, mag in NUMBER.findall(text)]


def claim_rows() -> dict[str, str]:
    """Each claim's table row in CLAIMS.md, by its id (C1 ... C37)."""
    rows = {}
    for line in CLAIMS.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\|\s*(C\d+)\s*\|", line)
        if match:
            rows[match.group(1)] = line
    return rows


def same(printed: tuple[str, str], written: tuple[str, str]) -> bool:
    """A signed number must match with its sign; an unsigned one matches the magnitude whatever its sign."""
    return printed == written if printed[0] else printed[1] == written[1]


def found_in(printed: list[tuple[str, str]], row: list[tuple[str, str]]) -> bool:
    """The printed numbers appear in the row in the same order ("3 à 1 sur 32" needs 3, then 1, then 32)."""
    rest = iter(row)
    return all(any(same(p, w) for w in rest) for p in printed)


def code_value(name: str) -> float:
    """The value of module.NAME[.attr][[index]]: import the longest importable prefix, then getattr the rest. The index
    is a position (MEAN_SINR_DB[0]) or a dict key (HYPERPARAMETERS[gamma])."""
    index: int | str | None = None
    if name.endswith("]"):
        name, index = name[:-1].split("[")
        index = int(index) if index.lstrip("-").isdigit() else index
    parts = name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for attr in parts[cut:]:
            obj = getattr(obj, attr)
        return float(obj[index] if index is not None else obj)
    raise ModuleNotFoundError(name)


def test_every_result_is_in_its_claims_row() -> None:
    rows = claim_rows()
    results = RESULT.findall(report_text())
    assert results, "no \\resultat in the report"
    for claim, value in results:
        assert claim in rows, f"{claim} is not in CLAIMS.md"
        printed, row = numbers(value), numbers(rows[claim])
        assert printed, f"\\resultat{{{claim}}}{{{value}}} prints no number"
        assert found_in(printed, row), f"\\resultat{{{claim}}}{{{value}}}: {printed} not in {claim}'s row, in order"


def test_every_constant_is_the_codes_value() -> None:
    constants = CONSTANT.findall(report_text())
    assert constants, "no \\constante in the report"
    for factor, name, value in constants:
        # 200\,000 or 200~000 as LaTeX prints a thousands separator; the decimal comma; the minus sign.
        digits = value.replace("\\,", "").replace("~", "").replace(" ", "")
        printed = float(digits.replace(",", ".").replace("−", "-"))
        actual = code_value(name) * float(factor or 1)
        assert math.isclose(actual, printed, rel_tol=1e-9, abs_tol=1e-9), f"{name}: code {actual}, report {value}"


def test_every_citation_is_in_the_bibliography() -> None:
    keys = set(re.findall(r"@\w+\{([^,]+),", BIB.read_text(encoding="utf-8")))
    groups = re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}", report_text())
    cited = {k.strip() for group in groups for k in group.split(",")}
    assert cited <= keys, f"cited but not in references.bib: {sorted(cited - keys)}"


def test_every_figure_file_exists() -> None:
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", report_text()):
        # As graphicx does: the name as written, else with each extension pdflatex tries.
        candidates = [d / f"{name}{ext}" for d in FIGURE_DIRS for ext in ("", ".pdf", ".png", ".jpg")]
        assert any(c.is_file() for c in candidates), f"figure {name} not found"


def test_a_final_report_has_every_chapter_written() -> None:
    """While drafting, a missing chapter or annex prints a visible "À rédiger" box; \\finaltrue in the main file
    forbids it."""
    main = MAIN.read_text(encoding="utf-8")
    if not re.search(r"^\\finaltrue", main, flags=re.MULTILINE):
        return
    names = re.findall(r"\\(?:chapitre|annexe)\{([^}]*)\}", main)
    missing = [name for name in names if not (CHAPTERS / f"{name}.tex").is_file()]
    assert not missing, f"chapters still to write: {missing}"
    unfinished = [f.name for f in CHAPTERS.glob("*.tex") if "\\arediger" in f.read_text(encoding="utf-8")]
    assert not unfinished, f"chapters with a box still to write: {unfinished}"


def test_the_annex_quotes_the_prompts_the_agent_sends() -> None:
    """Annex F prints the parse and plan prompts verbatim; a prompt changed in agent/prompts.py must change there too."""
    from agent.prompts import PARSE_SYSTEM, PLAN_SYSTEM

    annex = (CHAPTERS / "annexe-f-analyse.tex").read_text(encoding="utf-8")
    blocks = re.findall(r"\\begin\{Verbatim\}\[[^\]]*\]\n(.*?)\n\\end\{Verbatim\}", annex, flags=re.DOTALL)
    assert blocks == [PARSE_SYSTEM, PLAN_SYSTEM["proposed"]]


def test_a_constant_can_be_a_dict_entry_or_a_position() -> None:
    assert code_value("rl.train.HYPERPARAMETERS[gamma]") == 0.95
    assert code_value("sim.channel.MEAN_SINR_DB[1]") == 20.0


def test_the_number_reader_handles_both_notations() -> None:
    assert numbers("+0,537 et −0,307") == [("+", "0.537"), ("−", "0.307")]
    assert found_in(numbers("0,307"), numbers("−0.307 [−0.340, −0.277]"))
    assert not found_in(numbers("+0,307"), numbers("−0.307"))


def test_identifiers_and_order_do_not_count() -> None:
    row = numbers("| C34 | M18 qwen3:8b F3 | silent wrongs 3 → 1 of 32 |")
    assert row == [("", "3"), ("", "1"), ("", "32")]
    assert found_in(numbers("3 à 1 sur 32"), row)
    assert not found_in(numbers("1 à 3 sur 32"), row)
