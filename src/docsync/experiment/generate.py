from __future__ import annotations

import dataclasses
from collections import defaultdict
from pathlib import Path

from ..context import (ContextIndex, TokenCounter, code_entries, commit_entries, fragment_entries, git_commits,
                       open_workspace)
from ..dataset.spec import DatasetSpec, run_git
from ..generation.client import ChatClient
from ..generation.prompts import CodePair, TargetInput
from ..generation.propose import Proposal, complete, signature_of, with_context
from ..generation.styles import project_style, style_for
from ..links import API, DOCSTRING, Fragment, build_graph
from ..parsing import repo_cache
from ..progress import Ticker, stage
from ..semantic import worktree
from ..semantic.encoder import Encoder
from ..semantic.lexical import IGNORED, interface, mentioned
from ..semantic.normalize import snippet_entity
from ..verify import documented_params, hallucination_rate, parameter_agreement, text_symbols, verify_api, verify_text
from .data import Target, append_jsonl, read_jsonl

KINDS = {"readme_section": "readme_section", "docstring": DOCSTRING, "api_endpoint": API}

def stale_and_required(target: Target) -> tuple[set[str], set[str]]:
    stale, required = set(), set()
    words = mentioned(target.first.fragment_text)
    for p in target.pairs:
        old, new = snippet_entity(p.old_code, p.kind), snippet_entity(p.new_code, p.kind)
        if old is None or new is None:
            continue
        stale |= interface(old) - interface(new)
        if (set(old.param_names) - IGNORED) & words:
            required |= set(new.param_names) - set(old.param_names) - IGNORED
    return stale, required

def target_input(target: Target, ws, project: str) -> TargetInput:
    first = target.first
    kind = KINDS.get(first.fragment_kind, first.fragment_kind)
    pairs, lines = [], []
    for p in target.pairs:
        signature = signature_of(p.entity_new, ws) if kind == DOCSTRING else None
        pairs.append(CodePair(p.entity_new, p.old_code, p.new_code, signature))
        lines.append(f"{p.entity_new} ({p.event}, {p.change_class} change)")
    style = style_for(first.fragment_text, project) if kind == DOCSTRING else "plain"
    route = first.fragment_id.split(" ", 1)[1] if kind == API and " " in first.fragment_id else None
    return TargetInput(kind, first.fragment_text, pairs, lines, style, route)

def fragment_for(target: Target, graph) -> Fragment:
    first = target.first
    found = graph.fragments.get(first.fragment_id)
    if found is None:
        found = Fragment(first.fragment_id, KINDS.get(first.fragment_kind, first.fragment_kind), first.fragment_path,
                         first.fragment_title, first.fragment_text, 1, 1)
    return dataclasses.replace(found, text=first.fragment_text)

def facts(text: str | None, signature: list[str] | None, symbols: set[str]) -> dict:
    """PA (2.5) and HR (2.6) of one generated text; None when the text has nothing to measure."""
    if not text:
        return {"pa": None, "hr": None}
    pa = parameter_agreement(text, signature) if signature is not None and documented_params(text) else None
    hr = hallucination_rate(text, symbols) if text_symbols(text) else None
    return {"pa": pa, "hr": hr}

def commit_time(spec: DatasetSpec, repo: str, commit: str) -> int:
    """Commits are processed in history order, so the context index re-encodes only what changed."""
    try:
        return int(run_git(spec.repos_dir / repo, "show", "-s", "--format=%ct", commit).strip())
    except Exception:
        return 0

class Checkout:
    """Version of a dataset repository after the commit: worktree, workspace, link graph and context index."""

    def __init__(self, spec: DatasetSpec, encoder: Encoder, config: dict, use_context: bool):
        self.spec, self.encoder, self.config, self.use_context = spec, encoder, config, use_context
        self.indexes: dict[str, ContextIndex] = {}
        self.current = None

    def open(self, repo: str, commit: str, parent: str):
        if self.current and self.current[0] == (repo, commit):
            return self.current[1]
        clone = self.spec.repos_dir / repo
        if not (clone / ".git").exists():
            raise SystemExit(f"{clone} not found; run docsync dataset fetch")
        tree = worktree(clone, commit, "experiment")
        try:
            commits = git_commits(clone, parent, commit)
        except Exception:
            commits = [(commit, run_git(clone, "log", "-1", "--format=%B", commit).strip())]
        ws = open_workspace(tree, self.config, commits, cache=repo_cache(clone))
        graph, _ = build_graph(tree, self.config, cache=repo_cache(clone))
        index = None
        if self.use_context:
            if repo not in self.indexes:
                self.indexes[repo] = ContextIndex(clone / ".docsync" / "index", self.encoder)
            index = self.indexes[repo]
            index.sync(code_entries(ws.entities) + fragment_entries(graph) + commit_entries(ws.commits))
        self.current = ((repo, commit), (ws, graph, index, project_style(ws.entities)))
        return self.current[1]

    def close(self) -> None:
        for index in self.indexes.values():
            index.close()

def generate_one(target: Target, checkout: Checkout, client: ChatClient, counter: TokenCounter, config: dict) -> dict:
    first = target.first
    ws, graph, index, project = checkout.open(first.repo, first.commit, first.parent)
    t = target_input(target, ws, project)
    fragment = fragment_for(target, graph)
    proposal = Proposal(fragment.id, t.kind, fragment.path, fragment.start_line, fragment.end_line,
                        [p.entity_new for p in target.pairs], [], "dry_run", t.current_text)
    entities = [ws.by_qual[p.entity_new] for p in target.pairs if p.entity_new in ws.by_qual]
    settings = dict(config)
    settings["context"] = dict(config.get("context", {}), enabled=checkout.use_context)
    messages = with_context(proposal, t, entities, fragment, graph, ws, index, checkout.encoder, counter, settings)
    stale, required = stale_and_required(target)
    signature = t.pairs[0].signature if len(t.pairs) == 1 else None
    handler = ws.by_qual.get(first.entity_new)

    def check(text, fields):
        if t.kind == API:
            return verify_api(fields or {}, t.current_text, ws.symbols, t.route,
                              handler.param_names if handler else None, stale, required)
        return verify_text(text or "", t.current_text, ws.symbols, stale, signature, required, edited=True)

    complete(proposal, messages, t.kind, check, client, int(config.get("generation", {}).get("r_max", 2)))
    text = proposal.new_text if t.kind != API else "\n".join(str(v) for v in (proposal.fields or {}).values())
    return {"key": target.key, "status": proposal.status, "new_text": proposal.new_text, "fields": proposal.fields,
            "errors": proposal.errors, "warnings": proposal.warnings, "attempts": proposal.attempts,
            "prompt_tokens": proposal.prompt_tokens, "completion_tokens": proposal.completion_tokens,
            "cost": proposal.cost, "seconds": proposal.seconds, "context_tokens": proposal.context_tokens,
            "context": proposal.context, "raw": proposal.raw, **facts(text, signature, ws.symbols)}

def run_generation(targets: list[Target], spec: DatasetSpec, encoder: Encoder, client: ChatClient,
                   counter: TokenCounter, config: dict, path: Path, use_context: bool,
                   limit: int | None = None) -> dict[str, dict]:
    done = read_jsonl(path)
    todo = [t for t in targets if t.key not in done]
    if limit is not None:
        todo = todo[:limit]
    by_commit: dict[tuple, list[Target]] = defaultdict(list)
    for t in todo:
        by_commit[(t.first.repo, t.first.commit)].append(t)
    by_commit = dict(sorted(by_commit.items(), key=lambda kv: (kv[0][0], commit_time(spec, *kv[0]))))
    stage(f"generation {'with' if use_context else 'without'} context: {len(done)} done, {len(todo)} to generate "
          f"in {len(by_commit)} commits")
    checkout = Checkout(spec, encoder, config, use_context)
    ticker = Ticker("generated fragments", total=len(todo))
    try:
        for items in by_commit.values():
            for target in items:
                item = generate_one(target, checkout, client, counter, config)
                if item["status"] == "failed":
                    stage(f"generation failed for {target.key}: {item['errors']}; run the command again to retry")
                    return done
                append_jsonl(path, item)
                done[item["key"]] = item
                ticker.tick()
    finally:
        ticker.done()
        checkout.close()
    return done