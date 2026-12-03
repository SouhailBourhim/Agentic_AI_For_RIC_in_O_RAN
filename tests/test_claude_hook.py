"""The Claude Code hook (.claude/hooks/run_related_tests.py) picks the right tests to run.

If the mapping from an edited file to its tests broke silently, the hook would pass every edit
without testing anything; these checks catch that.
"""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("hook", REPO / ".claude" / "hooks" / "run_related_tests.py")
hook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hook)


def test_module_name() -> None:
    assert hook.module_name(Path("verifier/objective.py")) == "verifier.objective"
    assert hook.module_name(Path("verifier/__init__.py")) == "verifier"


def test_a_module_with_its_own_test_file_runs_only_that_file() -> None:
    assert hook.related_tests(Path("verifier/objective.py")) == [Path("tests/test_objective.py")]


def test_otherwise_a_module_maps_to_the_tests_that_import_it() -> None:
    tests = hook.related_tests(Path("store/events.py"))
    assert tests and all((REPO / t).read_text().count("events") for t in tests)


def test_a_package_init_ignores_imports_of_its_submodules() -> None:
    texts = [(REPO / t).read_text() for t in hook.related_tests(Path("verifier/__init__.py"))]
    assert all("from verifier import " in t or "import verifier" in t for t in texts)
    assert len(texts) < 37  # 37 = every file importing anything under verifier/


def test_an_edited_test_file_runs_itself() -> None:
    assert hook.related_tests(Path("tests/test_docs.py")) == [Path("tests/test_docs.py")]
    assert hook.related_tests(Path("tests/conftest.py")) == []
