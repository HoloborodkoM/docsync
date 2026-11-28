from __future__ import annotations

import copy
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..config import load_config

@dataclass
class RepoSpec:
    name: str
    url: str
    commit: str
    split: str

@dataclass
class DatasetSpec:
    root: Path
    seed: int
    max_commits: int
    per_commit: int
    exclude: list[str]
    quotas: dict
    repos: list[RepoSpec]

    @property
    def repos_dir(self) -> Path:
        return self.root / "repos"

    @property
    def labels_dir(self) -> Path:
        return self.root / "labels"

    def repo_dir(self, repo: RepoSpec) -> Path:
        return self.repos_dir / repo.name

    def config(self) -> dict:
        config = copy.deepcopy(load_config())
        config["files"]["exclude"] = config["files"]["exclude"] + self.exclude
        return config

def load_spec(path: str | Path) -> DatasetSpec:
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DatasetSpec(root=path.parent, seed=data.get("seed", 42),
                       max_commits=data.get("max_commits", 300),
                       per_commit=data.get("per_commit", 3),
                       exclude=data.get("exclude", []) + [".docsync/**"],
                       quotas=data.get("quotas", {}),
                       repos=[RepoSpec(**r) for r in data["repos"]])

def run_git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout

def fetch(spec: DatasetSpec) -> None:
    spec.repos_dir.mkdir(parents=True, exist_ok=True)
    for repo in spec.repos:
        target = spec.repo_dir(repo)
        if not (target / ".git").exists():
            print(f"clone {repo.url}")
            run_git(spec.repos_dir, "clone", "-q", repo.url, repo.name)
        run_git(target, "checkout", "-q", "--detach", repo.commit)
        head = run_git(target, "rev-parse", "HEAD").strip()
        print(f"{repo.name:<20} {repo.split:<5} {head[:12]}")