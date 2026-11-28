import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from docsync import config as config_module
from docsync.cli.main import main
from docsync.config import load_config
from docsync.semantic import (HashEncoder, SentenceEncoder, Thresholds, VectorCache, analyze, candidates,
                              canonical, change_measure, code_chunks, consistency, decide, fit_link,
                              fit_rule, make_encoder, normalized_code, run_check, text_chunks)
from docsync.semantic import lexical_sign, snippet_entity
from docsync.semantic.rule import LEXICAL, MAIN, NONE, STRUCTURAL, UNCHANGED, NotCalibrated

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

CODE = """def total(self):
    tmp = 0
    for p in self.items:
        tmp += p
    return tmp"""

def test_canonical_and_chunks():
    assert canonical("  a = 1\n\n    b = 2  \n") == "a = 1\nb = 2"
    chunks = code_chunks(CODE, max_chars=30)
    assert len(chunks) >= 2
    assert all(len(c) <= 30 for c in chunks)
    assert "\n".join(chunks).replace("\n", " ").split() == canonical(CODE).replace("\n", " ").split()

    assert text_chunks("First paragraph.\n\nSecond one.", max_chars=20) == ["First paragraph.", "Second one."]
    assert text_chunks("A.\n\nB.", max_chars=100) == ["A.\n\nB."]

def test_normalized_code_removes_docstring_and_comments():
    raw = 'def f(x):\n    """(docstring hidden)"""\n    # note\n    return x + 1'
    text, fingerprint = normalized_code(raw)
    assert "docstring" not in text and "note" not in text
    assert normalized_code('def f(x):\n    return x  +  1')[1] == fingerprint

def test_hash_encoder_unit_vectors_and_cache(tmp_path):
    cache = VectorCache(tmp_path / "v.sqlite")
    enc = HashEncoder(max_chars=2000, cache=cache)
    v = enc.code(CODE)
    assert abs(float(np.linalg.norm(v)) - 1) < 1e-6
    assert enc.calls == 1
    enc.code(CODE)
    assert enc.calls == 1
    cache.close()
    again = HashEncoder(max_chars=2000, cache=VectorCache(tmp_path / "v.sqlite"))
    assert np.allclose(again.code(CODE), v) and again.calls == 0
    assert enc.code("") is None and enc.text("   ") is None

def test_measures():
    enc = HashEncoder()
    v = enc.code(CODE)
    assert change_measure(v, v) == pytest.approx(0.0, abs=1e-6)
    assert change_measure(v, enc.code("def g(): return 42")) > 0.5
    assert consistency(None, v) == 0.0

def test_thresholds_validation_and_config():
    with pytest.raises(ValueError):
        Thresholds(0.1, 0.01, 0.02)

    with pytest.raises(ValueError):
        Thresholds(0.1, 0.01, -0.001)
    with pytest.raises(NotCalibrated):
        Thresholds.from_config({"thresholds": {"tau_delta": None, "tau_s": 0.1, "tau_sigma": 0.0}})
    th = Thresholds.from_config({"thresholds": {"tau_delta": 0.1, "tau_s": 0.05, "tau_sigma": 0.01, "tau_link": 0.7}})
    assert th.tau_link == 0.7

def test_decide_channels():
    th = Thresholds(tau_delta=0.10, tau_s=0.05, tau_sigma=0.01)
    assert decide(0.20, 0.06, 0, 0, th) == (1, MAIN)
    assert decide(0.10, 0.06, 0, 0, th) == (0, NONE)
    assert decide(0.02, 0.02, 1, 0, th) == (1, STRUCTURAL)
    assert decide(0.02, 0.02, 0, 0, th) == (0, NONE)
    assert decide(0.50, 0.00, 1, 0, th) == (0, NONE)
    assert decide(0.00, -0.10, 0, 1, th) == (1, LEXICAL)
    off = Thresholds(0.10, 0.05, 0.01, lexical=False, structural=False)
    assert decide(0.00, -0.10, 0, 1, off) == (0, NONE)
    assert decide(0.02, 0.02, 1, 0, off) == (0, NONE)

def test_lexical_sign():
    old = snippet_entity("def login(user, login_return=None):\n    return user")
    new = snippet_entity("def login(user, response=None):\n    return user")
    lam, why = lexical_sign(old, new, "Call `login(user, login_return=...)`.")
    assert lam == 1 and "login_return" in why[0]
    added = snippet_entity("def request(method, url, proxies=None):\n    return method")
    base = snippet_entity("def request(method, url):\n    return method")
    lam, why = lexical_sign(base, added, ":param method: HTTP method.\n:param url: target URL.")
    assert lam == 1 and "proxies" in why[0]
    assert lexical_sign(base, added, "Send a request.")[0] == 0
    assert lexical_sign(base, added, "Send a request with proxies.")[0] == 0

def test_analyze_skips_models_for_equal_trees():
    enc = HashEncoder()
    th = Thresholds(0.0, 0.0, 0.0)
    d = analyze(CODE, CODE, "Return the sum.", 0, True, enc, th)
    assert (d.d, d.channel, d.delta, enc.calls) == (0, UNCHANGED, 0.0, 0)
    d = analyze(CODE, CODE.replace("tmp", "acc"), "Return the sum.", 0, False, enc, th)
    assert d.delta > 0 and d.delta_s is not None and enc.calls > 0
    assert "Δ=" in d.explain(th)

def test_candidates_are_midpoints():
    c = candidates([0.1, 0.3, 0.3, 0.5])
    assert list(c) == pytest.approx([0.1 - 1e-6, 0.2, 0.4, 0.5 + 1e-6])

def test_fit_rule_separates_and_prefers_fewer_decisions():
    delta = [0.30, 0.25, 0.05, 0.01, 0.20, 0.03, 0.02, 0.0]
    dsum = [0.10, 0.08, 0.01, 0.06, 0.00, 0.07, 0.03, 0.0]
    sigma = [0, 0, 0, 1, 0, 0, 0, 0]

    label = [1, 1, 0, 1, 0, 0, 0, 0]
    repos = ["a", "a", "a", "b", "b", "b", "a", "b"]
    unchanged = [0, 0, 0, 0, 0, 0, 0, 1]
    fit = fit_rule(delta, dsum, sigma, label, repos, unchanged)
    assert fit.pooled.f1 == 1.0 and fit.predicted == 3
    assert 0 <= fit.tau_sigma <= fit.tau_s
    ablation = fit_rule(delta, dsum, sigma, label, repos, unchanged, structural=False)
    assert ablation.pooled.f1 < 1.0

def test_fit_link_keeps_mentions():
    fit = fit_link([0.9, 0.2, 0.8, 0.1], [False, True, False, False], [True, True, False, False])
    assert fit.scores.recall == 1.0 and 0.8 < fit.tau_link <= 0.9

def test_sentence_encoder_wiring(monkeypatch):
    calls = {}

    class FakeModel:
        max_seq_length = 0

        def __init__(self, name, revision=None, device=None, trust_remote_code=False, **kwargs):
            calls.update(name=name, revision=revision, device=device, trust=trust_remote_code, extra=kwargs)

        def encode(self, texts, **kwargs):
            calls["kwargs"] = kwargs
            return np.ones((len(texts), 4), dtype=np.float32)

        def get_sentence_embedding_dimension(self):
            return 4

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeModel))
    config = load_config(ROOT)
    config["models"]["encoder"]["revision"] = "abc123"
    config["models"]["encoder"]["code_revision"] = "def456"

    enc = make_encoder(config, cache=False)
    assert isinstance(enc, SentenceEncoder)
    assert enc.text("Hello.") is not None and enc.dimension == 4
    assert calls["name"] == "Qwen/Qwen3-Embedding-0.6B" and calls["revision"] == "abc123"
    assert calls["trust"] is True and calls["kwargs"]["normalize_embeddings"] is True
    assert enc.model.max_seq_length == 1024
    assert calls["extra"]["config_kwargs"] == {"code_revision": "def456"}

def test_thresholds_file_is_merged(tmp_path, monkeypatch):
    path = tmp_path / "thresholds.yaml"
    monkeypatch.setattr(config_module, "THRESHOLDS_PATH", path)
    config_module.save_thresholds({"encoder": "hash", "thresholds": {"tau_delta": 0.1, "tau_s": 0.02,
                                                                     "tau_sigma": 0.0, "tau_link": 0.9}}, path)
    config = load_config(tmp_path)
    assert config["thresholds"]["tau_s"] == 0.02 and config["calibration"]["encoder"] == "hash"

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
        "models:\n  encoder:\n    name: hash\nthresholds:\n  tau_delta: 0.0\n  tau_s: 0.0\n  tau_sigma: 0.0\n",
        encoding="utf-8")
    new = (EXAMPLES / "changes" / "scores_v2.py").read_text(encoding="utf-8")
    (target / "shop" / "scores.py").write_text(new, encoding="utf-8")

    return target

def test_run_check_end_to_end(repo):
    config = load_config(repo)
    enc = make_encoder(config, root=repo)
    reports, _ = run_check(repo, "HEAD", None, False, config, enc, Thresholds.from_config(config))
    by = {(r.entity_new, r.fragment_id): r for r in reports}
    best = by[("shop.scores.best_score", "docstring:shop.scores.best_score")]
    assert best.decision.sigma == 1 and best.edge_type == "documents"
    assert by[("shop.scores.normalize", "docstring:shop.scores.normalize")].decision.channel == UNCHANGED
    assert any(r.fragment_kind == "readme_section" for r in reports)
    assert (repo / ".docsync" / "base" / "shop" / "scores.py").is_file()

def test_check_command_exit_codes(repo, capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(config_module, "THRESHOLDS_PATH", tmp_path / "none.yaml")
    code = main(["check", "--repo", str(repo), "-v"])
    out = capsys.readouterr().out
    assert code in (0, 1) and "need update" in out and "shop.scores.best_score" in out
    (repo / ".docsync.yaml").write_text("models:\n  encoder:\n    name: hash\n", encoding="utf-8")
    assert main(["check", "--repo", str(repo)]) == 2