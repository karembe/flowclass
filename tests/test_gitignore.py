"""Prove that the ignored paths are ignored by the repository .gitignore only."""

import subprocess
from pathlib import Path

import pytest

from flowclass import config

PATHS = ["DATASET.zip", ".hq/x", "CLAUDE.md", ".claude/x", ".uv-cache/x"]


def _check_ignore(repo: Path, path: str) -> str:
    """Return the verbose check-ignore line; git ignores local exclude files and global config by using a bare repo."""
    result = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "-v", "--no-index", path],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"{path} is not ignored: {result.stderr}"
    return result.stdout.strip()


@pytest.mark.parametrize("path", PATHS)
def test_rule_comes_from_repository_gitignore(path):
    """Each path is matched by the .gitignore file at the repository root."""
    line = _check_ignore(config.REPO_ROOT, path)
    assert line.split(":", 1)[0] == ".gitignore", line


def test_rules_hold_in_a_clean_repository(tmp_path):
    """A fresh git repo with only the project .gitignore ignores the same paths."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text((config.REPO_ROOT / ".gitignore").read_text())
    for path in PATHS:
        line = _check_ignore(tmp_path, path)
        assert line.split(":", 1)[0] == ".gitignore", line
