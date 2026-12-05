"""The served champion's weights from the project's v1.0.0 release, for a clean clone (M15).

Trained weights are not in git (CLAUDE.md). A clean clone has no MLflow registry and no policy cache, so
the runner has no champion to serve and the demo falls back to the formula executor. This downloads the
champion (slice-policy v18, TQC, served since M16's promotion; v7 before it) from the GitHub
release, checks its SHA-256 against the value written below, and puts it where rl.runner.load_policy and
the demo already look: var/policy_cache/<file> plus served.json.

  uv run python -m mlops.fetch
  uv run python -m mlops.fetch --url <a mirror of the same file>

It never replaces a policy this machine already serves (served.json exists): training or the registry put
it there, and it may be newer than the release.
"""

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

from mlops.archive import file_sha256
from rl.runner import POLICY_CACHE

FILE = "tqc_v9_noswitch_seed101_best.zip"
RELEASE_URL = f"https://github.com/SouhailBourhim/Agentic_AI_For_RIC_in_O_RAN/releases/download/v1.0.0/{FILE}"
# The SHA-256 of the served champion (var/policy_cache/tqc_v9_noswitch_seed101_best.zip on the machine that
# trained it). Written here, in git, so a file swapped on the release side is refused.
SHA256 = "c836a5f2916bdf1fc48206b236fcec0d23e96807c346e30254c265d9d1c4da2c"
LABEL = "slice-policy v18 (tqc_v9_noswitch_seed101_best) [release v1.0.0]"


def fetch(url: str = RELEASE_URL, sha256: str = SHA256, cache: Path = POLICY_CACHE) -> Path:
    """Download the champion, check its SHA-256, install it in the policy cache; returns the served file.

    The download goes to a temporary name first, so a failed or refused download leaves nothing behind
    that the runner could pick up.
    """
    served = cache / "served.json"
    if served.exists():
        current = json.loads(served.read_text())
        print(f"already served on this machine: {current['label']} ({served}); nothing fetched")
        return cache / current["file"]
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"{FILE}.part"
    target = cache / FILE
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        got = file_sha256(partial)
        if got != sha256:
            raise SystemExit(f"SHA-256 mismatch, nothing installed\n  expected {sha256}\n  got      {got}\n  from {url}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    served.write_text(json.dumps({"label": LABEL, "file": FILE}))
    print(f"installed {target}: {LABEL}, SHA-256 checked; the runner and the demo now serve it")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=RELEASE_URL, help="where to download the file from (default: the release)")
    fetch(parser.parse_args().url)


if __name__ == "__main__":
    main()
