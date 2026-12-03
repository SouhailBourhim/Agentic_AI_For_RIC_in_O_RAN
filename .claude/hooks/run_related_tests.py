"""Claude Code hook: after Claude edits a Python file, lint it and run the tests that use it.

Claude Code calls this after every Edit or Write (see .claude/settings.json) and passes the tool
call as JSON on stdin. The full suite takes ~2 minutes, too slow to run after each edit, so we
run only the test files that import the edited module; CI still runs everything on push.

Exit code 0: nothing to report. Exit code 2: something failed; Claude Code shows our stderr to
Claude, which then fixes the problem before going on.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".venv", "var", "graphify-out", "models", "runs", ".claude"}
TIMEOUT_S = 280  # under the hook's 300 s limit in settings.json


def module_name(rel: Path) -> str:
    """verifier/objective.py -> verifier.objective; verifier/__init__.py -> verifier."""
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def related_tests(rel: Path, repo: Path = REPO) -> list[Path]:
    """Test files to run after editing `rel` (a path relative to the repo root).

    In order:
    1. An edited test file is its own related test.
    2. A module with a test file of its own name (verifier/objective.py -> tests/test_objective.py)
       runs only that file: core modules are imported by ~30 test files, which takes minutes.
    3. Otherwise, the test files that import the module, as `verifier.objective` or as
       `from verifier import objective`. For a package's __init__.py, only direct imports of
       the package count (`from verifier import ...`), not imports of its submodules.
    """
    if rel.parts[0] == "tests":
        return [rel] if rel.name.startswith("test_") else []
    own = Path("tests") / f"test_{rel.stem}.py"
    if rel.stem != "__init__" and (repo / own).exists():
        return [own]
    module = module_name(rel)
    if not module:
        return []
    parent, _, last = module.rpartition(".")
    if rel.stem == "__init__":
        patterns = [re.compile(rf"from {re.escape(module)} import |import {re.escape(module)}\b(?!\.)")]
    else:
        patterns = [re.compile(rf"\b{re.escape(module)}\b")]
        if parent:
            patterns.append(re.compile(rf"from {re.escape(parent)} import [^\n]*\b{re.escape(last)}\b"))
    found = []
    for test in sorted((repo / "tests").glob("test_*.py")):
        text = test.read_text()
        if any(p.search(text) for p in patterns):
            found.append(test.relative_to(repo))
    return found


def main() -> int:
    call = json.load(sys.stdin)
    path = Path(call.get("tool_input", {}).get("file_path", ""))
    if path.suffix != ".py" or not path.is_absolute() or not path.exists():
        return 0
    try:
        rel = path.relative_to(REPO)
    except ValueError:
        return 0  # a file outside the repo
    if rel.parts[0] in SKIP_DIRS:
        return 0

    lint = subprocess.run([sys.executable, "-m", "ruff", "check", str(rel)], cwd=REPO,
                          capture_output=True, text=True)
    if lint.returncode != 0:
        print(f"ruff found problems in {rel}:\n{lint.stdout}{lint.stderr}", file=sys.stderr)
        return 2

    tests = related_tests(rel)
    if not tests:
        return 0
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *map(str, tests)]
    try:
        run = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        print(f"related tests for {rel} took over {TIMEOUT_S} s; run them by hand: "
              f"uv run pytest -q {' '.join(map(str, tests))}", file=sys.stderr)
        return 2
    if run.returncode != 0:
        tail = "\n".join(run.stdout.splitlines()[-40:])
        print(f"tests related to {rel} fail ({' '.join(map(str, tests))}):\n{tail}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
