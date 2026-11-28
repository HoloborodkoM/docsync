import shutil
import subprocess

import pytest

from docsync.config import load_config
from docsync.diff import FileVersion, detect, detect_git
from docsync.parsing import matches

BASE = '''def f(a, b):
    """Doc."""
    if a > b:
        x = a
    tmp = a + b
    return max(tmp, x)
'''

def run(old: str, new: str, path: str = "m.py"):
    result = detect([FileVersion(path, path, old.encode(), new.encode())])
    return {c.qualname: c for c in result.changes if c.kind != "module"}, result

@pytest.mark.parametrize("row, old, new, cls, sigma", [
    (1, "def f(a, b)", "def f(a, b, c=1)", "signature", 0),
    (2, "a + b", "a - b", "body", 1),
    (3, "if a > b", "if a >= b", "body", 1),
    (4, "max(", "min(", "body", 1),
    (5, "    tmp = a + b\n", "    tmp = a + b\n    for i in range(3):\n        tmp += i\n", "body", 0),
    (5, "max(tmp, x)", "max(tmp, x, 0)", "body", 0),
    (5, "        x = a\n", "        x = a + 1\n", "body", 0),
    (6, "tmp", "result", "cosmetic", 0),
])
def test_table_2_14(row, old, new, cls, sigma):
    changes, _ = run(BASE, BASE.replace(old, new))
    change = changes["m.f"]
    assert change.event == "changed"
    assert change.change_class == cls
    assert change.sigma == sigma
    if sigma:
        assert change.reasons[0].startswith(f"row {row}")

def test_formatting_only_is_cosmetic_event():
    changes, _ = run(BASE, BASE.replace("a + b", "a+b  # сума").replace('"""Doc."""', '"""Інше."""'))
    change = changes["m.f"]
    assert change.event == "cosmetic" and change.trees_equal and change.sigma == 0

def test_unchanged_entity_is_not_reported():
    other = "\n\ndef g():\n    return 1\n"
    changes, _ = run(BASE + other, BASE.replace("max(", "min(") + other)
    assert set(changes) == {"m.f"}

def test_deleted_if_is_not_condition_change():
    changes, _ = run(BASE, BASE.replace("    if a > b:\n        x = a\n", "    x = a\n"))
    assert changes["m.f"].sigma == 0

def test_rename_is_detected_by_tree():
    changes, _ = run(BASE, BASE.replace("def f(", "def g("))
    change = changes["m.g"]
    assert change.event == "renamed"
    assert change.old.qualname == "m.f"
    assert change.change_class == "signature"
    assert change.similarity == 1.0

def test_delete_and_add():
    changes, _ = run(BASE, "def h(q):\n    return q * 2\n")
    assert changes["m.f"].event == "deleted"
    assert changes["m.h"].event == "added"

def test_move_between_files():
    mover = "\n\ndef mover(x):\n    y = x * 2\n    return y + 1\n"
    result = detect([
        FileVersion("a.py", "a.py", (BASE + mover).encode(), BASE.encode()),
        FileVersion("b.py", "b.py", b"X = 1\n", ("X = 1\n" + mover).encode()),
    ])
    moved = [c for c in result.changes if c.event == "moved"]
    assert len(moved) == 1
    assert (moved[0].old.qualname, moved[0].new.qualname) == ("a.mover", "b.mover")

def test_syntax_error_skips_whole_file():
    _, result = run(BASE, "def f(:\n")
    assert result.changes == [] and len(result.skipped) == 1

def test_class_sign_ignores_method_bodies():
    old = "class A:\n    def m(self):\n        return max(1, 2)\n"
    new = old.replace("max", "min")
    changes, _ = run(old, new)
    assert changes["m.A"].sigma == 0
    assert changes["m.A.m"].sigma == 1

def test_patterns_match_root_files():
    assert matches("scores.py", ["**/*.py"])
    assert matches("pkg/scores.py", ["**/*.py"])
    assert matches(".venv/lib/x.py", [".venv/**"])
    assert not matches("README.md", ["**/*.py"])

@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_commits_and_worktree(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "scores.py").write_text(BASE, encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "v1")
    (tmp_path / "pkg" / "scores.py").write_text(BASE.replace("max(", "min("), encoding="utf-8")
    config = load_config(tmp_path)

    work = detect_git(tmp_path, "HEAD", None, config)
    assert [c.sigma for c in work.changes if c.qualname == "pkg.scores.f"] == [1]

    git("add", ".")
    assert len(detect_git(tmp_path, "HEAD", None, config, staged=True).changes) == 2
    git("commit", "-m", "v2")
    commits = detect_git(tmp_path, "HEAD~1", "HEAD", config)
    assert {c.qualname for c in commits.changes} == {"pkg.scores", "pkg.scores.f"}