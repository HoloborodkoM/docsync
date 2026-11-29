import io
import json
import shutil
import subprocess
import urllib.error
from pathlib import Path

import pytest

from docsync.config import load_config
from docsync.context import (Block, ContextIndex, TokenCounter, build_dependencies, call_sites, code_entries,
                             context_budget, external_doc, file_imports, fit)
from docsync.generation import (DRY_RUN, OK, ChatClient, Completion, build_messages, parse_response,
                                project_style, propose)
from docsync.generation.prompts import CodePair, TargetInput
from docsync.generation.styles import docstring_style
from docsync.parsing import get_adapter, parse_repository
from docsync.semantic import HashEncoder, Thresholds, make_encoder
from docsync.verify import (documented_params, hallucination_rate, parameter_agreement, text_symbols,
                            verify_api, verify_text)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

def entities_of(code: str, path: str = "pkg/mod.py"):
    return get_adapter("python").parse_source(code.encode("utf-8"), path)

def test_dependencies_on_example_project():
    config = load_config(ROOT)
    entities, _ = parse_repository(EXAMPLES / "project", config)
    deps = build_dependencies(entities)
    assert "shop.scores.best_score" in deps.calls["shop.api.get_best"]

    assert "shop.api.get_best" in deps.callers["shop.scores.best_score"]
    api = next(e for e in entities if e.qualname == "shop.api")
    assert file_imports(api)["best_score"] == "shop.scores.best_score"
    caller = next(e for e in entities if e.qualname == "shop.api.get_best")
    assert "best_score(board.items[-limit:])" in call_sites(caller, "best_score")[0]

def test_external_docstring_is_read_without_import():
    entities = entities_of("import json\n\ndef dump(x):\n    return json.dumps(x)\n")
    deps = build_dependencies(entities)
    assert deps.external["pkg.mod.dump"] == {"json.dumps"}
    assert "Serialize" in external_doc("json.dumps")

def test_symbols_and_documented_params():
    text = "Call `Board.total()` or ``best_score``.\n\n```python\nb = Board([1])\nb.add(2)\nprint(ghost(b))\n```"
    assert text_symbols(text) == ["Board.total", "best_score", "Board", "add", "print", "ghost"]
    assert documented_params(":param scores: list.\n:param int limit: bound.") == ["scores", "limit"]
    assert documented_params("Sum.\n\nArgs:\n    scores (list): values.\n    limit: bound.\n\nReturns:\n    int") == ["scores", "limit"]
    assert documented_params("Sum.\n\nParameters\n----------\nscores : list\n    Values.\nlimit : int\n\nReturns\n-------\nint") == ["scores", "limit"]
    assert docstring_style(":param x: y") == "rest" and docstring_style("Args:\n    x: y") == "google"

def test_verify_text_errors_and_warnings():
    symbols = {"best_score", "scores", "limit", "Board", "total"}
    ok = verify_text("Return the lowest `best_score` value.", "Return the highest.", symbols, set(), ["scores"])
    assert ok.ok and ok.symbols == ["best_score"]
    bad = verify_text("Use `ghost()`.\n\n:param scores: values.\n:param extra: no.", "", symbols, {"login_return"},
                      ["scores", "limit"])
    assert any("ghost" in e for e in bad.errors) and any("extra" in e for e in bad.errors)
    assert any("limit" in w for w in bad.warnings)
    old_symbol = verify_text("Like `legacy()` before.", "See `legacy()`.", symbols, set())
    assert old_symbol.ok and old_symbol.unknown == ["legacy"]
    stale = verify_text("Pass login_return to it.", "", symbols, {"login_return"})
    assert any("login_return" in e for e in stale.errors)
    same = verify_text("Check the  score.", "Check the score.", symbols, set())
    assert any("unchanged" in e for e in same.errors)
    missing = verify_text("Check whether the score reaches the limit now.", "Check the score.", symbols, set(),
                          required={"strict"})
    assert missing.errors == ["new parameter `strict` is not described"]
    done = verify_text("Check the score.", "Check the score.", symbols, set(), edited=True)
    assert done.ok and "already updated" in done.warnings[0]
    assert parameter_agreement(":param scores: a.\n:param extra: b.", ["scores"]) == 0.5
    assert hallucination_rate("`Board` and `ghost`", symbols) == 0.5

def test_verify_api_fields():
    symbols = {"get_best", "limit"}
    ok = verify_api({"summary": "Best", "parameters": {"limit": "How many."}}, "", symbols, "/scores/best", ["limit"])
    assert ok.ok
    bad = verify_api({"summary": "Best", "parameters": {"top": "x"}, "path": "/x"}, "", symbols, "/s/{id}", ["limit"])
    assert len(bad.errors) == 2

def test_prompt_layout_and_parsing():
    t = TargetInput("docstring", "Return the highest score.", [CodePair("m.best", "def best(s): return max(s)",
                    "def best(s): return min(s)", ["s"])], ["m.best: σ=1"], "google")
    user = build_messages(t, ["[callee] f\nsignature"])[1]["content"]
    assert user.index("TASK") < user.index("INPUT") < user.index("CONTEXT") < user.index("CONSTRAINTS")
    assert user.rstrip().endswith("TEXT>>>.") and "Google" in user and ": s." in user
    assert parse_response("docstring", "x\n<<<TEXT\nReturn the lowest.\nTEXT>>>\n")[0] == "Return the lowest."
    assert parse_response("docstring", "no markers")[2].startswith("response format")
    assert parse_response("docstring", "<<<TEXT Return the median.\nTEXT>>>")[0] == "Return the median."
    assert parse_response("docstring", "<<<TEXT\n```python\n\"\"\"Return x.\"\"\"\n```\nTEXT>>>")[0] == "Return x."
    assert parse_response("docstring", "Here:\n\"\"\"\nReturn y.\n\"\"\"")[0] == "Return y."
    assert parse_response("docstring", "<<<TEXT\nReturn z.")[0] == "Return z."
    assert parse_response("docstring", "<<<\nReturn w.\n\nReturns\n-------\nint\n>>>")[0].startswith("Return w.")
    assert parse_response("docstring", "<<<TEXT\nSee:\n>>> f()\n1\nTEXT>>>")[0] == "See:\n>>> f()\n1"
    assert parse_response("api_endpoint", "<<<JSON\n{\"summary\": \"S\"}\nJSON>>>")[1] == {"summary": "S"}

def test_budget_and_fit_keep_priority_order():
    assert context_budget({"max_tokens": 6000}, {"window": 10000, "max_tokens": 1000}, 500, 3000) == 5500
    assert context_budget({"max_tokens": 6000}, {"window": 32000, "max_tokens": 1000}, 500, 3000) == 6000
    counter = TokenCounter(chars_per_token=1.0)
    blocks = [Block(1, "a", "a", "x" * 40, 1.0), Block(2, "b", "b", "y" * 40, 1.0), Block(5, "c", "c", "z" * 40, 1.0)]
    chosen, dropped = fit(blocks, 120, counter)
    assert [b.key for b in chosen] == ["a", "b"] and [b.key for b in dropped] == ["c"]

def test_index_sync_is_incremental(tmp_path):
    entities = entities_of("def f(a):\n    return a + 1\n\ndef g(b):\n    return b * 2\n")
    index = ContextIndex(tmp_path / "index", HashEncoder())
    first = index.sync(code_entries(entities))

    assert first["updated"] == 2
    assert index.sync(code_entries(entities))["updated"] == 0
    changed = entities_of("def f(a):\n    return a - 1\n")
    stats = index.sync(code_entries(changed))
    assert stats["updated"] == 1 and stats["removed"] == 1
    hits = index.search(HashEncoder().code("def f(a):\n    return a - 1"), 5)
    assert hits[0].entry.ref == "pkg.mod.f"
    index.close()

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

def test_chat_client_request_and_retry(monkeypatch):
    sent, calls = [], {"n": 0}

    def fake_urlopen(request, timeout):
        calls["n"] += 1
        sent.append(request)
        if calls["n"] == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "busy", {}, io.BytesIO(b"rate limit"))
        data = {"model": "qwen", "provider": "SiliconFlow", "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}
        return FakeResponse(json.dumps(data).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setenv("TEST_KEY", "secret")
    client = ChatClient({"base_url": "https://example.org/v1", "model": "qwen", "api_key_env": "TEST_KEY",

                         "provider": {"order": ["siliconflow"]}, "price_in": 0.07, "price_out": 0.28, "seed": 0})
    completion = client.complete([{"role": "user", "content": "hi"}])
    body = json.loads(sent[-1].data)
    assert completion.text == "OK" and calls["n"] == 2
    assert body["temperature"] == 0 and body["provider"] == {"order": ["siliconflow"]} and body["seed"] == 0
    assert sent[-1].get_header("Authorization") == "Bearer secret"
    assert client.cost(completion) == pytest.approx((1000 * 0.07 + 100 * 0.28) / 1e6)
    monkeypatch.delenv("TEST_KEY")
    with pytest.raises(Exception, match="TEST_KEY"):
        client.complete([{"role": "user", "content": "hi"}])

class FakeClient:
    model = "fake"
    base_url = "local"
    temperature = 0.0
    settings = {}

    def __init__(self, first_bad: bool = False):
        self.first_bad = first_bad
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        user = messages[1]["content"]
        if self.first_bad and len(messages) == 2:
            text = "<<<TEXT\nUse `ghost_function()` now.\nTEXT>>>"
        elif "<<<JSON" in user:
            text = "<<<JSON\n{\"summary\": \"Best score\"}\nJSON>>>"
        else:
            text = "<<<TEXT\nUpdated description, strict mode included.\nTEXT>>>"
        return Completion(text, 100, 10, 0.01, "fake")


    def cost(self, completion):
        return 0.0

def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

@pytest.fixture
def repo(tmp_path):
    target = tmp_path / "project"
    shutil.copytree(EXAMPLES / "project", target)
    git(target, "init", "-q")
    git(target, "config", "user.email", "t@example.com")
    git(target, "config", "user.name", "t")
    git(target, "add", ".")
    git(target, "commit", "-q", "-m", "base")
    (target / ".docsync.yaml").write_text(
        "models:\n  encoder:\n    name: hash\n  generator:\n    tokenizer: null\n"
        "thresholds:\n  tau_delta: 0.0\n  tau_s: 0.0\n  tau_sigma: 0.0\n", encoding="utf-8")
    new = (EXAMPLES / "changes" / "scores_v2.py").read_text(encoding="utf-8")
    (target / "shop" / "scores.py").write_text(new, encoding="utf-8")
    return target

def test_propose_end_to_end_with_retry(repo):
    config = load_config(repo)
    encoder = make_encoder(config, root=repo)
    th = Thresholds.from_config(config)
    client = FakeClient(first_bad=True)
    run = propose(repo, "HEAD", None, False, config, encoder, th, client, TokenCounter())
    by_id = {p.fragment_id: p for p in run.proposals}
    add = by_id["docstring:shop.scores.Board.add"]
    assert add.status == OK and add.attempts == 2 and add.new_text == "Updated description, strict mode included."
    assert all(p.status == OK for p in run.proposals) and client.calls == 2 * len(run.proposals)

    assert run.proposals[0].channels == ["lexical"]
    assert run.index["entries"] > 0 and (repo / ".docsync" / "index").is_dir()
    assert any(c.startswith("2:usage of add in shop.api.add_item") for c in add.context)
    assert sum(c.startswith("1:similar code") for c in add.context) <= 3
    assert project_style([]) == "plain"

def test_propose_dry_run_and_without_context(repo):
    config = load_config(repo)
    config["context"]["enabled"] = False
    encoder = make_encoder(config, root=repo)
    client = FakeClient()
    run = propose(repo, "HEAD", None, False, config, encoder, Thresholds.from_config(config), client,
                  TokenCounter(), dry_run=True)
    assert client.calls == 0 and run.proposals and all(p.status == DRY_RUN for p in run.proposals)
    assert "CONTEXT: none." in run.proposals[0].messages[1]["content"]