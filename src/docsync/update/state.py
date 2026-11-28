from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..diff import GitError
from ..diff.git_source import git

AUTHORED = "authored"
GENERATED = "generated"
STALE = "stale"
ZERO = "0" * 40
HEADER = re.compile(r"^([0-9a-f]{40}) \d+ \d+(?: \d+)?$")
KEY_MARK = re.compile(r"<!--\s*docsync:key\s+([\w,]+)\s*-->")
REJECTED_MARK = re.compile(r"<!--\s*docsync:rejected\s*([\w,\s]*?)\s*-->")
CHECKED = re.compile(r"^\s*[-*]\s*\[[xX]\]\s.*$", re.M)

def digest(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()

def pair_key(fingerprint: str, fragment_text: str) -> str:
    return digest(f"{fingerprint}|{digest(fragment_text)}")[:16]

def coauthors(config: dict) -> list[str]:
    return [m.lower() for m in config.get("updates", {}).get("coauthors", ["docsync"])]

class History:
    """Fragment state from repository history (2.5.3): generated if every non-empty line was last
    changed by a commit applied from a system proposal (Co-authored-by trailer), otherwise authored."""

    def __init__(self, repo: str | Path, rev: str | None, config: dict):
        self.repo = Path(repo)
        self.rev = rev
        self.markers = coauthors(config)
        self.messages: dict[str, bool] = {}
        self.available = self._full_history()

    def _full_history(self) -> bool:
        try:
            shallow = git(self.repo, "rev-parse", "--is-shallow-repository").decode().strip()
        except (GitError, OSError):
            return False
        return shallow != "true"

    def system_commit(self, sha: str) -> bool:
        if sha not in self.messages:
            try:
                message = git(self.repo, "show", "-s", "--format=%B", sha).decode("utf-8", errors="replace")
            except GitError:
                message = ""
            trailers = [ln.lower() for ln in message.splitlines() if ln.lower().startswith("co-authored-by:")]
            self.messages[sha] = any(m in ln for ln in trailers for m in self.markers)
        return self.messages[sha]

    def line_commits(self, path: str, start: int, end: int) -> list[str] | None:
        args = ["blame", "--porcelain", "-L", f"{start},{end}"]
        if self.rev:
            args.append(self.rev)
        try:
            raw = git(self.repo, *args, "--", path).decode("utf-8", errors="replace")
        except GitError:
            return None
        found, sha = [], None
        for line in raw.splitlines():
            m = HEADER.match(line)
            if m:
                sha = m.group(1)
            elif line.startswith("\t") and sha is not None:
                if line[1:].strip():
                    found.append(sha)
                sha = None
        return found

    def origin(self, path: str, start: int, end: int) -> str:
        if not self.available or start <= 0 or end < start:
            return AUTHORED
        shas = self.line_commits(path, start, end)
        if not shas or ZERO in shas:
            return AUTHORED
        return GENERATED if all(self.system_commit(s) for s in set(shas)) else AUTHORED

class Rejected:
    """Keys of rejected proposals (rule 3 of 2.5.3): hashes of the normalized e_new and of the fragment text."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.keys: set[str] = set()
        if self.path is not None and self.path.is_file():
            self.keys = set(json.loads(self.path.read_text(encoding="utf-8")).get("keys", []))

    @classmethod
    def for_repo(cls, repo: str | Path) -> Rejected:
        return cls(Path(repo).resolve() / ".docsync" / "rejected.json")

    def add(self, keys) -> None:
        self.keys.update(k for k in keys if k)

    def covers(self, keys: list[str]) -> bool:
        return bool(keys) and all(k in self.keys for k in keys)

    def read_comment(self, body: str) -> None:
        for m in REJECTED_MARK.finditer(body or ""):
            self.add(re.split(r"[\s,]+", m.group(1)))
        for line in CHECKED.findall(body or ""):
            for m in KEY_MARK.finditer(line):
                self.add(m.group(1).split(","))

    def marker(self) -> str:
        return f"<!-- docsync:rejected {' '.join(sorted(self.keys))} -->"

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"keys": sorted(self.keys)}, indent=1), encoding="utf-8")