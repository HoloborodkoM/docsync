import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from docsync.config import load_config
from docsync.context import TokenCounter
from docsync.diff.git_source import git_env
from docsync.generation import MANUAL, REJECTED, Completion, propose
from docsync.generation.initial import initial, targets
from docsync.links import build_graph
from docsync.parsing import ParseCache, get_adapter, parse_repository
from docsync.semantic import Thresholds, check_pairs, make_encoder
from docsync.update import (AUTHORED, GENERATED, History, Rejected, apply_proposals, changed_region, commit,
                            render_docstring)
from docsync.update.apply import docstring_insert, json_edit, readme_edit, route_edit, yaml_edit
from docsync.update.ci import detect
from docsync.update.publish import GitHub, Report, Suggestion, render, right_lines
from docsync.verify import check_documentation

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CONFIG = ("models:\n  encoder:\n    name: hash\n  generator:\n    tokenizer: null\n"
          "thresholds:\n  tau_delta: 0.0\n  tau_s: 0.0\n  tau_sigma: 0.0\n")

def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode()

@pytest.fixture
def repo(tmp_path):
    target = tmp_path / "project"
    shutil.copytree(EXAMPLES / "project", target)
    (target / ".docsync.yaml").write_text(CONFIG, encoding="utf-8")
    (target / ".gitignore").write_text(".docsync/\n", encoding="utf-8")
    git(target, "init", "-q")
    git(target, "config", "user.email", "t@example.com")
    git(target, "config", "user.name", "t")
    git(target, "add", ".")
    git(target, "commit", "-q", "-m", "base")
    return target

class EchoClient:
    model = "fake"
    base_url = "local"
    temperature = 0.0
    settings = {}

    def complete(self, messages):
        user = messages[1]["content"]
        if "<<<JSON" in user:
            return Completion("<<<JSON\n{\"summary\": \"Best score\"}\nJSON>>>", 10, 5, 0.01, "fake")
        if "<<<CURRENT" not in user:
            return Completion("<<<TEXT\nDraft text.\nTEXT>>>", 10, 5, 0.01, "fake")
        current = user.split("<<<CURRENT\n", 1)[1].split("\nCURRENT>>>")[0]
        missing = re.findall(r"`(\w+)`", " ".join(re.findall(r"incomplete: (.*)", user)))
        return Completion(f"<<<TEXT\n{current} Updated {' '.join(missing)}.\nTEXT>>>", 10, 5, 0.01, "fake")

    def cost(self, completion):
        return 0.0

def run_propose(repo, base="HEAD", head=None, rejected=None):
    config = load_config(repo)
    encoder = make_encoder(config, root=repo)
    return propose(repo, base, head, False, config, encoder, Thresholds.from_config(config), EchoClient(),
                   TokenCounter(), rejected=rejected)

def test_render_and_edit_docstrings():
    assert render_docstring("One line.", "    ") == ['    """One line."""']
    assert render_docstring("Head.\n\nBody.", "    ") == ['    """Head.', "", "    Body.", '    """']
    assert render_docstring("Path C:\\x", "") == ['r"""Path C:\\x"""']
    code = '@app.get("/x")\ndef f(a):\n    return a\n'
    entity = get_adapter("python").parse_source(code.encode(), "m.py")[0]
    assert docstring_insert(code, entity, "Return a.").splitlines()[2] == '    """Return a."""'

def test_readme_yaml_json_and_route_edits():
    from docsync.links.markdown import split_sections
    text = "# T\n\nIntro.\n\n## A\n\nOld text.\n\n## B\n\nKeep.\n"
    section = [f for f in split_sections(text, "README.md") if f.title == "A"][0]
    assert readme_edit(text, section, "## A\n\nNew text.") == "# T\n\nIntro.\n\n## A\n\nNew text.\n\n## B\n\nKeep.\n"
    spec = (EXAMPLES / "project" / "openapi.yaml").read_text(encoding="utf-8")
    new = yaml_edit(spec, "/scores/best", "get", {"summary": "Lowest score", "parameters": {"limit": "N results."},
                                                  "responses": {"200": "The lowest score."}})
    import yaml
    op = yaml.safe_load(new)["paths"]["/scores/best"]["get"]
    assert op["summary"] == "Lowest score" and op["parameters"][0]["description"] == "N results."
    assert op["responses"]["200"]["description"] == "The lowest score." and "info:" in new
    added = yaml.safe_load(yaml_edit(spec, "/board/total", "get", {"description": "Sum."}))
    assert added["paths"]["/board/total"]["get"]["description"] == "Sum."
    data = json.dumps({"paths": {"/a/{id}": {"get": {"summary": "A"}}}}, indent=2)
    assert json.loads(json_edit(data, "/a/{id}", "get", {"summary": "B"}))["paths"]["/a/{id}"]["get"]["summary"] == "B"
    from docsync.links import Fragment
    line = '@app.post("/i", summary="Add a result", description="Adds one.")\ndef f():\n    pass\n'
    fragment = Fragment("api:POST /i", "api_endpoint", "m.py", "", "", 1, 1, entity="m.f")
    assert 'summary="Add results"' in route_edit(line, fragment, {"summary": "Add results"})
    assert changed_region("a\nb\nc\n", "a\nB\nc\n") == (2, 2, ["B"])
    assert changed_region("a\nc\n", "a\nb\nc\n") == (1, 1, ["a", "b"])

def test_parse_cache_reuses_entities(tmp_path, repo):
    cache = ParseCache(tmp_path / "c.pickle")
    config = load_config(repo)
    first, _ = parse_repository(repo, config, cache)
    files = len(cache.items)
    again = ParseCache(tmp_path / "c.pickle")
    second, _ = parse_repository(repo, config, again)
    assert again.hits == files > 0 and again.misses == 0
    assert [e.fingerprint for e in first] == [e.fingerprint for e in second]

def test_fast_mode_and_deleted_entities(repo):
    with open(repo / "README.md", "a", encoding="utf-8") as fh:
        fh.write("\n## Звіт\n\nФункція `legacy_report(scores)` друкує результати.\n")
    git(repo, "commit", "-qam", "docs")
    new = (EXAMPLES / "changes" / "scores_v2.py").read_text(encoding="utf-8")
    (repo / "shop" / "scores.py").write_text(new, encoding="utf-8")
    reports, result, _ = check_pairs(repo, "HEAD", None, False, load_config(repo), None, None)
    by = {(r.entity_new, r.fragment_id): r.decision for r in reports}
    assert by[("shop.scores.is_passed", "docstring:shop.scores.is_passed")].channel == "lexical"
    assert by[("shop.scores.best_score", "docstring:shop.scores.best_score")].channel == "sigma_only"
    assert by[("shop.scores.legacy_report", "readme:README.md#звіт")].channel == "deleted"
    assert not any(r.fragment_id == "docstring:shop.scores.legacy_report" for r in reports)

def test_propose_states_rejection_and_apply(repo):
    new = (EXAMPLES / "changes" / "scores_v2.py").read_text(encoding="utf-8")
    (repo / "shop" / "scores.py").write_text(new, encoding="utf-8")
    git(repo, "commit", "-qam", "code")
    step = new.replace("def add(self, item):", "def add(self, item, index=0):").replace("insert(0,", "insert(index,")
    (repo / "shop" / "scores.py").write_text(step, encoding="utf-8")
    line = next(i + 2 for i, text in enumerate(step.splitlines()) if "def add(self, item, index=0):" in text)
    run = run_propose(repo)
    add = next(p for p in run.proposals if p.fragment_id == "docstring:shop.scores.Board.add")
    assert add.origin == AUTHORED and add.keys and add.start_line == line
    proposals = [p.to_dict() for p in run.proposals]
    config = load_config(repo)
    assert apply_proposals(repo, proposals, config, write=False).applied == []
    result = apply_proposals(repo, proposals, config, only=[add.fragment_id])
    text = (repo / "shop" / "scores.py").read_text(encoding="utf-8")
    assert result.applied == [add.fragment_id] and "board. Updated index." in text
    sha = commit(repo, result, config)
    assert "Co-authored-by: docsync" in git(repo, "show", "-s", "--format=%B", sha)
    assert History(repo, None, config).origin("shop/scores.py", line, line) == GENERATED
    code = (repo / "shop" / "scores.py").read_text(encoding="utf-8").replace("index=0):", "index=0, check=True):")
    (repo / "shop" / "scores.py").write_text(code, encoding="utf-8")
    again = run_propose(repo)
    add = next(p for p in again.proposals if p.fragment_id == "docstring:shop.scores.Board.add")
    assert add.origin == GENERATED
    store = Rejected()
    store.add(add.keys)
    rejected = run_propose(repo, rejected=store)
    assert next(p for p in rejected.proposals if p.fragment_id == add.fragment_id).status == REJECTED
    stale = add.to_dict() | {"old_hash": "0" * 40}
    assert "changed after the proposal" in apply_proposals(repo, [stale], config, write=False).skipped[0][1]

def test_missing_fragment_is_manual(repo):
    text = (repo / "README.md").read_text(encoding="utf-8").replace("## Найкращий результат", "## Інше")
    (repo / "README.md").write_text(text, encoding="utf-8")
    code = (repo / "shop" / "scores.py").read_text(encoding="utf-8")
    code = code.replace("def best_score(scores):\n", "def best_score(values):\n").replace("max(scores)", "max(values)")
    (repo / "shop" / "scores.py").write_text(code, encoding="utf-8")
    run = run_propose(repo)
    gone = [p for p in run.proposals if p.fragment_id == "readme:README.md#найкращий-результат"]
    assert gone and gone[0].status == MANUAL

def test_history_without_full_history_is_authored(repo, monkeypatch):
    history = History(repo, None, load_config(repo))
    history.available = False
    assert history.origin("shop/scores.py", 4, 4) == AUTHORED

def test_check_docs_table_2_17(repo):
    readme = (repo / "README.md").read_text(encoding="utf-8").replace("найбільший результат", "див. `worst_score()`")
    (repo / "README.md").write_text(readme, encoding="utf-8")
    doc = '"""Mean.\n\n    :param scores: values.\n    :param w: x.\n    :rtype: str\n    """'
    code = (repo / "shop" / "scores.py").read_text(encoding="utf-8")
    code = code.replace('"""Return the arithmetic mean of scores."""', doc)
    code = code.replace("def average(scores):", "def average(scores) -> float:")
    (repo / "shop" / "scores.py").write_text(code, encoding="utf-8")
    spec = (repo / "openapi.yaml").read_text(encoding="utf-8")
    spec = spec.replace("summary: Remove all results", "summary: Remove everything")
    (repo / "openapi.yaml").write_text(spec, encoding="utf-8")
    git(repo, "add", "-A")
    report = check_documentation(repo, "HEAD", None, True, load_config(repo))
    found = {(i.level, i.check) for i in report.issues}
    assert ("error", "readme mentions") in found and ("error", "parameters") in found
    assert ("warning", "return type") in found and ("error", "api operation") in found
    assert git(repo, "diff", "--cached", "--name-only").split() == ["README.md", "openapi.yaml", "shop/scores.py"]

def test_check_docs_ignores_renamed_entity_docstring(repo):
    code = (repo / "shop" / "scores.py").read_text(encoding="utf-8").replace("def average(scores):", "def mean(scores):")
    (repo / "shop" / "scores.py").write_text(code, encoding="utf-8")
    report = check_documentation(repo, "HEAD", None, False, load_config(repo))
    assert report.changed == [] and report.issues == []

def test_initial_generation_drafts(repo):
    config = load_config(repo)
    entities, _ = parse_repository(repo, config)
    names = [e.qualname for e in targets(entities, config)]
    assert names == ["shop.api.add_item", "shop.api.total_endpoint", "shop.api.health"]
    run = initial(repo, config, make_encoder(config, root=repo), EchoClient(), TokenCounter(), limit=1)
    draft = run.proposals[0]
    assert draft.create and draft.new_text == "Draft text." and draft.status == "ok"
    apply_proposals(repo, [draft.to_dict()], config)
    assert '    """Draft text."""' in (repo / "shop" / "api.py").read_text(encoding="utf-8").splitlines()

def test_rejected_from_comment_and_report():
    store = Rejected()
    store.read_comment("- [x] `a` <!-- docsync:key k1,k2 -->\n- [ ] `b` <!-- docsync:key k3 -->\n"
                       "<!-- docsync:rejected k9 -->")
    assert store.keys == {"k1", "k2", "k9"}
    s = Suggestion("docstring:m.f", "m.py", 3, 4, ["x", "y"], "k3", True, "--- a\n+++ b\n")
    report = Report("a" * 40, "b" * 40, "proposals", proposals=[{
        "fragment_id": "docstring:m.f", "path": "m.py", "start_line": 3, "channels": ["main"], "origin": "authored",
        "status": "ok", "keys": ["k3"], "errors": []}], suggestions=[s])
    body = render(report, store)
    assert "docsync:report" in body and "patch below" in body and "docsync:rejected k1 k2 k9" in body
    assert "```suggestion\nx\ny\n```" in s.body() and "suggestion:-0+1" in s.body("gitlab")
    assert right_lines("@@ -1,2 +3,4 @@\n x\n@@ -9 +20 @@") == [(3, 6), (20, 20)]

def test_github_publish_inline_and_report(monkeypatch):
    calls = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake(request, timeout):
        calls.append((request.get_method(), request.full_url, request.data))
        url = request.full_url
        if url.endswith("/files?per_page=100&page=1"):
            data = [{"filename": "m.py", "patch": "@@ -1,3 +1,5 @@\n a"}]
        elif "/comments?" in url:
            data = []
        else:
            data = {"id": 1}
        return Response(json.dumps(data).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake)
    inside = Suggestion("docstring:m.f", "m.py", 2, 3, ["x"], "k1", False, "p")
    outside = Suggestion("readme:R.md#a", "R.md", 5, 5, ["y"], "k2", False, "--- a/R.md\n+++ b/R.md\n")
    report = Report("a" * 40, "b" * 40, "proposals", suggestions=[inside, outside])
    result = GitHub("t", "o/r", 7).publish(report, Rejected(), "b" * 40)
    review = json.loads(next(d for m, u, d in calls if u.endswith("/pulls/7/reviews")))
    assert result == {"inline": 1, "report": "created"} and review["comments"][0]["start_line"] == 2
    assert inside.inline and not outside.inline
    comment = json.loads(next(d for m, u, d in calls if m == "POST" and u.endswith("/issues/7/comments")))
    assert "Patch for <code>readme:R.md#a</code>" in comment["body"]

def test_ci_context_and_fork(tmp_path):
    event = {"pull_request": {"number": 3, "base": {"sha": "b1", "repo": {"full_name": "o/r"}},
                              "head": {"sha": "h1", "repo": {"full_name": "fork/r"}}}}
    path = tmp_path / "event.json"
    path.write_text(json.dumps(event), encoding="utf-8")
    ctx = detect({"GITHUB_ACTIONS": "true", "GITHUB_EVENT_PATH": str(path), "GITHUB_TOKEN": "t"})
    assert (ctx.platform, ctx.base, ctx.head, ctx.number, ctx.fork, ctx.can_publish) == ("github", "b1", "h1", 3, True,
                                                                                         False)
    lab = detect({"GITLAB_CI": "true", "CI_MERGE_REQUEST_IID": "5", "CI_MERGE_REQUEST_DIFF_BASE_SHA": "b",
                  "CI_COMMIT_SHA": "h", "CI_MERGE_REQUEST_PROJECT_ID": "1", "CI_MERGE_REQUEST_SOURCE_PROJECT_ID": "1",
                  "GITLAB_TOKEN": "t"})
    assert lab.platform == "gitlab" and lab.can_publish and not lab.fork

def test_git_env_inside_hooks(monkeypatch):
    monkeypatch.setenv("GIT_INDEX_FILE", ".git/index")
    assert "GIT_INDEX_FILE" not in git_env(True)
    assert Path(git_env(False)["GIT_INDEX_FILE"]).is_absolute()

def test_graph_cache_argument(repo):
    cache = ParseCache(None)
    graph, _ = build_graph(repo, load_config(repo), cache=cache)
    assert graph.fragments and cache.items

def test_cli_streams_switch_to_utf8(monkeypatch):
    from docsync.cli.main import utf8_streams
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1251")
    monkeypatch.setattr("sys.stdout", stream)
    utf8_streams()
    print("Δ σ λ", file=stream)
    stream.flush()
    assert raw.getvalue().decode("utf-8").strip() == "Δ σ λ"

def test_apply_skips_fragments_that_are_up_to_date(repo):
    config = load_config(repo)
    graph, _ = build_graph(repo, config)
    f = graph.fragments["docstring:shop.scores.best_score"]
    p = {"fragment_id": f.id, "kind": f.kind, "path": f.path, "start_line": f.start_line, "entities": [],
         "status": "ok", "old_text": f.text, "new_text": f.text, "origin": GENERATED}
    result = apply_proposals(repo, [p], config, write=False)
    assert result.applied == [] and "already up to date" in result.skipped[0][1] and not result.files

def test_missing_ca_bundle_is_replaced(monkeypatch, tmp_path):
    import os
    from docsync.cli.main import fix_ca_bundle
    monkeypatch.setenv("CURL_CA_BUNDLE", str(tmp_path / "missing.crt"))
    fix_ca_bundle()
    assert os.path.isfile(os.environ["CURL_CA_BUNDLE"])