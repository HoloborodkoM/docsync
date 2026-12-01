from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..diff.git_source import git
from ..progress import stage
from ..semantic import check_pairs, undocumented, worktree
from ..verify import check_documentation
from .publish import GitHub, GitLab, PublishError, Report, render, suggestions_for, write_summary
from .state import Rejected

@dataclass
class CiContext:
    platform: str
    base: str
    head: str
    number: int | None = None
    project: str | None = None
    fork: bool = False
    token: str | None = None
    api: str | None = None
    summary: str | None = None

    @property
    def can_publish(self) -> bool:
        return self.platform in ("github", "gitlab") and bool(self.token) and self.number is not None and not self.fork

def github_context(env: dict) -> CiContext:
    event = {}
    if env.get("GITHUB_EVENT_PATH") and Path(env["GITHUB_EVENT_PATH"]).is_file():
        event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    pr = event.get("pull_request") or {}
    head_repo = ((pr.get("head") or {}).get("repo") or {}).get("full_name")
    base_repo = ((pr.get("base") or {}).get("repo") or {}).get("full_name") or env.get("GITHUB_REPOSITORY")
    return CiContext("github", (pr.get("base") or {}).get("sha") or env.get("DOCSYNC_BASE", "HEAD~1"),
                     (pr.get("head") or {}).get("sha") or env.get("GITHUB_SHA", "HEAD"), pr.get("number"), base_repo,
                     bool(head_repo and base_repo and head_repo != base_repo), env.get("GITHUB_TOKEN"),
                     env.get("GITHUB_API_URL", "https://api.github.com"), env.get("GITHUB_STEP_SUMMARY"))

def gitlab_context(env: dict) -> CiContext:
    iid = env.get("CI_MERGE_REQUEST_IID")
    source, target = env.get("CI_MERGE_REQUEST_SOURCE_PROJECT_ID"), env.get("CI_MERGE_REQUEST_PROJECT_ID")
    return CiContext("gitlab", env.get("CI_MERGE_REQUEST_DIFF_BASE_SHA") or env.get("DOCSYNC_BASE", "HEAD~1"),
                     env.get("CI_COMMIT_SHA", "HEAD"), int(iid) if iid else None, target or env.get("CI_PROJECT_ID"),
                     bool(source and target and source != target), env.get("GITLAB_TOKEN"),
                     env.get("CI_API_V4_URL", "https://gitlab.com/api/v4"))

def detect(env: dict | None = None, platform: str = "auto", base: str | None = None,
           head: str | None = None) -> CiContext:
    env = dict(os.environ if env is None else env)
    if platform == "auto":
        platform = "github" if env.get("GITHUB_ACTIONS") else "gitlab" if env.get("GITLAB_CI") else "local"
    if platform == "github":
        ctx = github_context(env)
    elif platform == "gitlab":
        ctx = gitlab_context(env)
    else:
        ctx = CiContext("local", base or "HEAD~1", head or "HEAD")
    ctx.base, ctx.head = base or ctx.base, head or ctx.head
    return ctx

def publisher(ctx: CiContext):
    if not ctx.can_publish:
        return None
    if ctx.platform == "github":
        return GitHub(ctx.token, ctx.project, int(ctx.number), ctx.api)
    return GitLab(ctx.token, ctx.project, int(ctx.number), ctx.api)

def resolve(repo: str | Path, rev: str) -> str:
    return git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip()

def merge_base(repo: str | Path, base: str, head: str) -> str:
    try:
        return git(repo, "merge-base", base, head).decode().strip()
    except Exception:
        return base

def run_ci(repo: str | Path, config: dict, ctx: CiContext, generate: bool, make_models, publish: bool = True,
           out: str | Path | None = None) -> tuple[Report, str, dict]:
    """Algorithm 2.2 in CI: UC2 checks, UC1 proposals, publication as suggestions and a report comment."""
    repo = Path(repo).resolve()
    ctx.head = resolve(repo, ctx.head)
    base = merge_base(repo, resolve(repo, ctx.base), ctx.head)
    target = publisher(ctx) if publish else None
    rejected = Rejected.for_repo(repo)
    if target is not None:
        try:
            existing = target.report_comment()
        except PublishError as err:
            stage(f"cannot read the report comment: {err}")
            existing = None
        if existing:
            rejected.read_comment(existing.get("body") or "")
    docs = check_documentation(repo, base, ctx.head, False, config)
    if ctx.fork and generate:
        stage("pull request from a fork: secrets are unavailable, proposals are not generated")
        generate = False
    mode = "proposals" if generate else ("check only (fork)" if ctx.fork else "check only")
    report = Report(base, ctx.head, mode, docs=[i.to_dict() for i in docs.issues], changed_docs=docs.changed)
    encoder, th, client, counter = make_models(generate)
    if generate:
        from ..generation import propose
        run = propose(repo, base, ctx.head, False, config, encoder, th, client, counter, rejected=rejected,
                      history=not ctx.fork)
        report.proposals = [p.to_dict() for p in run.proposals]
        report.pairs = [r.to_dict() for r in run.reports]
        report.undocumented = run.undocumented
        report.totals = run.totals
        root = worktree(repo, ctx.head, "head")
        report.suggestions, problems = suggestions_for(root, report.proposals, config, cache_repo=repo)
        for p in report.proposals:
            reason = problems.get(p["fragment_id"])
            if reason and reason.startswith("no change needed"):
                p["up_to_date"] = True
            elif reason:
                p.setdefault("errors", []).append(f"not applicable automatically: {reason}")
    else:
        reports, result, _ = check_pairs(repo, base, ctx.head, False, config, encoder, th)
        report.pairs = [r.to_dict() for r in reports]
        report.undocumented = undocumented(result)
    published = {}
    if target is not None:
        try:
            published = target.publish(report, rejected, ctx.head)
        except PublishError as err:
            published = {"error": str(err)}
    body = render(report, rejected)
    write_summary(body, ctx.summary)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(body, encoding="utf-8")
    rejected.save()
    return report, body, published