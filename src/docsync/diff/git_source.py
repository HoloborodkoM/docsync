from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

from .model import FileVersion

HOOK_VARS = ("GIT_INDEX_FILE", "GIT_DIR", "GIT_WORK_TREE", "GIT_PREFIX")
START_DIR = os.getcwd()

class GitError(RuntimeError):
    pass

def git_env(isolated: bool) -> dict:
    env = dict(os.environ)
    if isolated:
        for name in HOOK_VARS:
            env.pop(name, None)
    elif env.get("GIT_INDEX_FILE") and not os.path.isabs(env["GIT_INDEX_FILE"]):
        env["GIT_INDEX_FILE"] = os.path.join(START_DIR, env["GIT_INDEX_FILE"])
    return env

def git(repo: str | Path, *args: str, isolated: bool = False) -> bytes:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, env=git_env(isolated))
    if proc.returncode != 0:
        raise GitError(proc.stderr.decode("utf-8", errors="replace").strip())
    return proc.stdout

def changed_files(repo: str | Path, base: str, head: str | None = None,
                  staged: bool = False) -> list[tuple[str | None, str | None]]:
    args = ["diff", "--name-status", "-M", "-z"]
    if staged:
        args.append("--cached")
    args.append(base)
    if head:
        args.append(head)
    items = git(repo, *args).decode("utf-8").split("\0")
    result, i = [], 0
    while i < len(items) and items[i]:
        status = items[i][0]
        if status in ("R", "C"):
            old, new = items[i + 1], items[i + 2]
            result.append((old if status == "R" else None, new))

            i += 3
            continue
        path = items[i + 1]
        if status == "A":
            result.append((None, path))
        elif status == "D":
            result.append((path, None))
        else:
            result.append((path, path))
        i += 2
    return result

def read_file(repo: str | Path, path: str, rev: str | None = None,
              staged: bool = False) -> bytes:
    if staged:
        return git(repo, "show", f":{path}")
    if rev is None:
        return (Path(repo) / path).read_bytes()
    return git(repo, "show", f"{rev}:{path}")

def collect_versions(repo: str | Path, base: str, head: str | None = None,
                     staged: bool = False,
                     keep: Callable[[str], bool] = lambda p: True) -> list[FileVersion]:
    versions = []
    for old_path, new_path in changed_files(repo, base, head, staged):
        old_ok = old_path is not None and keep(old_path)
        new_ok = new_path is not None and keep(new_path)
        if not old_ok and not new_ok:
            continue
        versions.append(FileVersion(
            old_path=old_path if old_ok else None,
            new_path=new_path if new_ok else None,

            old_source=read_file(repo, old_path, base) if old_ok else None,
            new_source=read_file(repo, new_path, head, staged) if new_ok else None,
        ))
    return versions