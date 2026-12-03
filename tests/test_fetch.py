"""M15: the champion's weights come from the release only with the SHA-256 written in mlops.fetch, land where
the runner and the demo look, and never replace a policy this machine already serves. No network: a local file
stands in for the release asset (urllib reads file:// URLs the same way)."""

import hashlib
import json
from pathlib import Path

import pytest

from demo.__main__ import executor_args
from mlops import fetch
from mlops.archive import file_sha256


def asset(tmp_path: Path) -> tuple[str, str]:
    """A stand-in release asset: its file:// URL and its SHA-256."""
    path = tmp_path / "asset.zip"
    path.write_bytes(b"stand-in bytes for the champion's zip")
    return path.as_uri(), hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_right_hash_installs_the_file_where_the_runner_and_the_demo_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, digest = asset(tmp_path)
    monkeypatch.chdir(tmp_path)  # the demo reads var/policy_cache relative to the working directory
    cache = Path("var/policy_cache")
    installed = fetch.fetch(url, digest, cache)
    assert installed == cache / fetch.FILE
    assert installed.read_bytes() == b"stand-in bytes for the champion's zip"
    assert json.loads((cache / "served.json").read_text()) == {"label": fetch.LABEL, "file": fetch.FILE}
    arguments, line = executor_args("auto")
    assert arguments == ["--policy-file", str(cache / fetch.FILE), "--model-label", fetch.LABEL]
    assert "RL champion" in line


def test_a_wrong_hash_installs_nothing(tmp_path: Path) -> None:
    url, _ = asset(tmp_path)
    cache = tmp_path / "cache"
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        fetch.fetch(url, "0" * 64, cache)
    assert list(cache.iterdir()) == []  # no zip, no served.json, no partial download


def test_a_policy_already_served_is_left_alone(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "served.json").write_text(json.dumps({"label": "trained on this machine", "file": "mine.zip"}))
    url, digest = asset(tmp_path)
    assert fetch.fetch(url, digest, cache) == cache / "mine.zip"
    assert json.loads((cache / "served.json").read_text())["label"] == "trained on this machine"
    assert not (cache / fetch.FILE).exists()


def test_the_written_hash_is_the_served_champions() -> None:
    """Local only: the weights are not in git, so CI has no champion to hash."""
    champion = Path("var/policy_cache") / fetch.FILE
    if not champion.exists():
        pytest.skip("no local champion (trained weights are not in git)")
    assert file_sha256(champion) == fetch.SHA256
