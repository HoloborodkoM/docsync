from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from ..diff import detect_git
from ..diff.git_source import GitError, read_file
from ..links import DESCRIBES, README, build_graph
from ..links.markdown import split_sections
from ..links.openapi import parse_spec
from ..parsing import get_adapter
from .spec import DatasetSpec, RepoSpec, run_git

PAIR_EVENTS = ("changed", "renamed", "moved", "cosmetic")
PAIR_KINDS = ("function",)
MAX_LINES = 150

@dataclass
class Pair:
    pair_id: str
    split: str
    repo: str
    commit: str
    parent: str
    entity_old: str
    entity_new: str
    kind: str
    event: str
    change_class: str
    edge_type: str
    fragment_id: str

    fragment_kind: str
    fragment_path: str
    fragment_title: str
    fragment_text: str
    signature_changed: int
    doc_touched: int
    reference: str
    old_code: str
    new_code: str
    order: int = 0

@dataclass
class LinkCandidate:
    link_id: str
    split: str
    repo: str
    commit: str
    fragment_id: str
    fragment_title: str
    fragment_text: str
    entity: str
    entity_kind: str
    entity_code: str
    basis: str
    order: int = 0

@dataclass
class Sources:
    repo: Path
    cache: dict = field(default_factory=dict)

    def read(self, rev: str, path: str) -> bytes | None:

        key = (rev, path)
        if key not in self.cache:
            try:
                self.cache[key] = read_file(self.repo, path, rev)
            except GitError:
                self.cache[key] = None
        return self.cache[key]

    def code(self, rev: str, entity, hide_docstring: bool = True) -> str:
        data = self.read(rev, entity.path)
        if data is None:
            return ""
        code = data[entity.start_byte:entity.end_byte].decode("utf-8", errors="replace")
        if not hide_docstring or not entity.docstring_lines:
            return code
        lines = code.split("\n")
        first = entity.docstring_lines[0] - entity.start_line
        last = entity.docstring_lines[1] - entity.start_line
        indent = lines[first][:len(lines[first]) - len(lines[first].lstrip())]
        return "\n".join(lines[:first] + [indent + '"""(docstring hidden)"""'] + lines[last + 1:])

def _new_fragments(sources: Sources, commit: str, paths: set[str]) -> dict[str, str]:
    texts = {}
    for path in paths:
        data = sources.read(commit, path)
        if data is None:
            continue
        text = data.decode("utf-8", errors="replace")
        frags = parse_spec(text, path) if path.endswith((".yaml", ".yml", ".json")) else split_sections(text, path)
        texts.update({f.id: f.text for f in frags})
    return texts


def _worktree(repo_dir: Path) -> Path:
    wt = repo_dir / ".docsync" / "wt"
    if not (wt / ".git").exists():
        run_git(repo_dir, "worktree", "add", "-q", "--detach", str(wt), "HEAD")
    return wt

def mine_pairs(spec: DatasetSpec, repo: RepoSpec, log=print) -> list[Pair]:
    repo_dir = spec.repo_dir(repo)
    config = spec.config()
    rng = random.Random(f"{spec.seed}:{repo.name}")
    commits = run_git(repo_dir, "rev-list", "--first-parent", "--no-merges",
                      f"--max-count={spec.max_commits}", "HEAD").split()
    wt = _worktree(repo_dir)
    sources = Sources(repo_dir)
    pairs: list[Pair] = []
    for n, commit in enumerate(commits, 1):
        try:
            parent = run_git(repo_dir, "rev-parse", f"{commit}^").strip()
            result = detect_git(repo_dir, parent, commit, config, sigma=False)
        except (RuntimeError, GitError):
            continue
        changes = [c for c in result.changes if c.event in PAIR_EVENTS and c.kind in PAIR_KINDS
                   and c.old.code_text != c.new.code_text
                   and c.old.end_line - c.old.start_line < MAX_LINES
                   and c.new.end_line - c.new.start_line < MAX_LINES]
        if not changes:
            continue
        run_git(wt, "checkout", "-q", "--detach", parent)
        graph, _ = build_graph(wt, config)
        doc_paths = {f.path for f in graph.fragments.values() if f.kind != "docstring"}
        new_texts = _new_fragments(sources, commit, doc_paths)
        found = []

        for change in changes:
            for edge in graph.edges_to(change.old.qualname):
                frag = graph.fragments[edge.fragment]
                if frag.kind == "docstring":
                    new_text = change.new.docstring or ""
                else:
                    new_text = new_texts.get(frag.id, "")
                touched = int(new_text.strip() != frag.text.strip())
                found.append(Pair(
                    pair_id=f"{repo.name}@{commit[:10]}:{change.old.qualname}:{frag.id}",
                    split=repo.split, repo=repo.name, commit=commit, parent=parent,
                    entity_old=change.old.qualname, entity_new=change.new.qualname,
                    kind=change.kind, event=change.event, change_class=change.change_class,
                    edge_type=edge.type, fragment_id=frag.id, fragment_kind=frag.kind,
                    fragment_path=frag.path, fragment_title=frag.title, fragment_text=frag.text,
                    signature_changed=int(change.change_class == "signature"), doc_touched=touched,
                    reference=new_text if touched else "",
                    old_code=sources.code(parent, change.old), new_code=sources.code(commit, change.new)))
        rng.shuffle(found)
        rare = [p for p in found if p.signature_changed or p.doc_touched]
        common = [p for p in found if not (p.signature_changed or p.doc_touched)]
        pairs.extend(rare[:2 * spec.per_commit] + common[:spec.per_commit])
        if n % 25 == 0:
            log(f"  {repo.name}: {n}/{len(commits)} commits, {len(pairs)} pairs")
    log(f"  {repo.name}: {len(commits)} commits, {len(pairs)} pairs")
    return pairs

def mine_links(spec: DatasetSpec, repo: RepoSpec) -> list[LinkCandidate]:
    repo_dir = spec.repo_dir(repo)
    rng = random.Random(f"{spec.seed}:links:{repo.name}")
    commit = run_git(repo_dir, "rev-parse", "HEAD").strip()
    graph, _ = build_graph(repo_dir, spec.config())

    sources = Sources(repo_dir)
    entities = {q: n for q, n in graph.entities.items() if n.kind in ("module", "function", "class")}
    sections = [f for f in graph.fragments.values() if f.kind == README]
    positives = [(e.fragment, e.entity, e.basis) for e in graph.edges if e.type == DESCRIBES]
    linked = {(f, q) for f, q, _ in positives}
    negatives, attempts = [], 0
    while sections and entities and len(negatives) < len(positives) and attempts < 50 * len(positives) + 50:
        attempts += 1
        f = rng.choice(sections).id
        q = rng.choice(sorted(entities))
        if (f, q) not in linked:
            linked.add((f, q))
            negatives.append((f, q, "random pair"))
    full = {}
    adapter = get_adapter("python")
    for node in entities.values():
        if node.path not in full:
            data = sources.read(commit, node.path) or b""
            full[node.path] = {e.qualname: e for e in adapter.parse_source(data, node.path)} if data else {}
    links = []
    for f, q, basis in positives + negatives:
        frag = graph.fragments[f]
        entity = full.get(entities[q].path, {}).get(q)
        code = sources.code(commit, entity) if entity is not None else ""
        links.append(LinkCandidate(link_id=f"{repo.name}:{f}:{q}", split=repo.split, repo=repo.name,
                                   commit=commit, fragment_id=f, fragment_title=frag.title,
                                   fragment_text=frag.text, entity=q, entity_kind=entities[q].kind,
                                   entity_code=code[:4000], basis=basis))
    return links

def order_pairs(pairs: list[Pair], seed: int, pilot: int) -> list[Pair]:
    rng = random.Random(seed)

    result = []
    for split in ("cal", "test"):
        strata: dict[tuple, list[Pair]] = {}
        for p in sorted((p for p in pairs if p.split == split), key=lambda p: p.pair_id):
            strata.setdefault((p.signature_changed, p.doc_touched, p.repo), []).append(p)
        for items in strata.values():
            rng.shuffle(items)
        keys = sorted(strata)
        while any(strata[k] for k in keys):
            for k in keys:
                if strata[k]:
                    result.append(strata[k].pop())
    for n, p in enumerate(result, 1):
        p.order = n
    for p in [p for p in result if p.split == "cal"][:pilot]:
        p.split = "pilot"
    return result

def order_links(links: list[LinkCandidate], seed: int) -> list[LinkCandidate]:
    rng = random.Random(seed)
    links = sorted(links, key=lambda x: x.link_id)
    rng.shuffle(links)
    for n, link in enumerate(links, 1):
        link.order = n
    return links