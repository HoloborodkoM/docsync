import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook

from docsync.config import load_config
from docsync.context import TokenCounter
from docsync.dataset.spec import load_spec
from docsync.experiment.analysis import acceptable, analyse
from docsync.experiment.b3 import parse_answer, run_b3
from docsync.experiment.data import Pair, Target, read_jsonl, targets_of
from docsync.experiment.decide import ABLATIONS, APPROACHES, decisions
from docsync.experiment.generate import run_generation
from docsync.experiment.human import agreement, export_sheet, read_sheet
from docsync.experiment.judge import order_of, parse_grades, run_judge
from docsync.experiment.stats import boot_f1_diff, interval, level, mcnemar, resample, spearman
from docsync.experiment.textq import bleu, rouge_l
from docsync.generation import Completion
from docsync.semantic import HashEncoder, Thresholds

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

def pair(order, label, group, change_class="body", repo="r", commit="c" * 40, fragment="docstring:m.f", unit="m.f",
         delta=0.0, delta_s=0.0, sigma=0, lam=0, split="test", reference="", unchanged=0):
    features = {"unchanged": str(unchanged), "sigma": str(sigma), "lam": str(lam), "delta": str(delta),
                "delta_s": str(delta_s)}
    return Pair(order, split, repo, commit, "p" * 40, unit, unit, "function", "changed", change_class, fragment,

                "docstring", "m.py", unit, "Return the value.", "def f(x):\n    return x",
                "def f(x):\n    return x + 1", label, group, reference, features)

def synthetic():
    test = [pair(1, 1, "(a)", "signature", fragment="docstring:m.a", unit="m.a", delta=0.5, delta_s=0.3, lam=1,
                 reference="Return the value plus one."),
            pair(2, 0, "(b)", "signature", fragment="docstring:m.b", unit="m.b", delta=0.01),
            pair(3, 1, "(c)", fragment="docstring:m.c", unit="m.c", delta=0.4, delta_s=0.2, sigma=1,
                 reference="Return twice the value."),
            pair(4, 0, "(d)", fragment="docstring:m.d", unit="m.d", unchanged=1),
            pair(5, 0, "(b)", "signature", fragment="readme:README.md#use", unit="m.b", delta=0.02)]
    cal = [pair(10, 1, "(c)", split="cal", repo="x", delta=0.4, delta_s=0.2, sigma=1),
           pair(11, 0, "(d)", split="cal", repo="x", delta=0.01, delta_s=0.0),
           pair(12, 1, "(a)", "signature", split="cal", repo="y", delta=0.3, delta_s=0.1, lam=1),
           pair(13, 0, "(b)", "signature", split="cal", repo="y", delta=0.02, delta_s=0.0)]
    return test, cal

def test_stats():
    assert level(5) == pytest.approx(0.99) and level(4) == pytest.approx(0.9875)
    assert mcnemar(np.array([True] * 6), np.array([False] * 6))["p"] == pytest.approx(2 / 64)
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    y = np.array([True, False, True, False])
    a, b = np.array([True, False, True, False]), np.array([True, True, True, True])
    diff = boot_f1_diff(a, b, y, resample(4, 500, 1))
    low, high = interval(diff, 0.95)
    assert diff.shape == (500,) and 0 <= low <= high

def test_text_metrics():
    assert bleu("Return the sum of values.", "Return the sum of values.") == pytest.approx(1.0)
    assert rouge_l("return the sum", "return sum") == pytest.approx(0.8)
    assert bleu("", "x") == 0.0


def test_decisions_and_analysis():
    test, cal = synthetic()
    d = decisions(test, cal, Thresholds(0.1, 0.05, 0.05), {"2": {"answer": 1}, "3": {"answer": 1}})
    assert set(d) == {*APPROACHES, *ABLATIONS}
    assert d["B1"].tolist() == [True, True, False, False, True] and d["B2"].all() and not d["B0"].any()
    assert d["system"].tolist() == [True, False, True, False, False]
    targets = targets_of(test)
    ok = {t.key: {"key": t.key, "status": "ok", "new_text": "Return the value plus one.", "cost": 0.001,
                  "prompt_tokens": 100, "completion_tokens": 10, "seconds": 1.0, "pa": 1.0, "hr": 0.0}
          for t in targets}
    judged = {t.key: {"ctx": {"correspondence": 5, "completeness": 4, "clarity": 5},
                      "noctx": {"correspondence": 3, "completeness": 3, "clarity": 4}} for t in targets if t.label}
    r = analyse(test, d, {"2": {"answer": 1, "cost": 0.0001}}, ok, ok, judged, None, 0.05, 300, 1, None)
    assert r["H1"]["table"]["system"]["F1"] == pytest.approx(1.0) and r["H1"]["checks"]["FPR (b) system < B1"]
    assert r["H1"]["kinds"]["docstring"]["system"]["n"] == 5
    assert r["H2"]["table"]["system"]["proposals"] == 2 and r["H2"]["table"]["B2"]["proposals"] == 5
    assert r["H2"]["table"]["B3"]["cost"] > r["H2"]["table"]["system"]["cost"]
    assert r["H3"]["A"]["system"] == pytest.approx(1.0) and r["H3"]["A"]["B0"] == pytest.approx(0.5)
    assert r["text"]["with context"]["judge correspondence"] == 5.0 and r["text"]["references"] == 2

def test_acceptable_requires_change_for_positive():
    target = Target("k", [pair(1, 1, "(a)")])
    same = {"k": {"status": "ok", "new_text": "Return the  value."}}
    assert not acceptable(target, same, {}, False)
    assert acceptable(Target("k", [pair(1, 0, "(d)")]), same, {}, False)

class Answers:
    model = "fake"
    base_url = "local"
    temperature = 0.0
    settings = {}

    def __init__(self, text):

        self.text = text
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        return Completion(self.text, 200, 5, 0.1, "fake")

    def cost(self, completion):
        return 0.00001

def test_b3_cache_and_parse(tmp_path):
    test, _ = synthetic()
    assert parse_answer("Yes.") == 1 and parse_answer("NO") == 0 and parse_answer("maybe") is None
    client = Answers("NO")
    run_b3(test, client, tmp_path / "b3.jsonl", limit=2)
    done = run_b3(test, client, tmp_path / "b3.jsonl")
    assert len(done) == 5 and client.calls == 5 and done["1"]["answer"] == 0

def test_judge_and_human_check(tmp_path):
    test, _ = synthetic()
    targets = [t for t in targets_of(test) if t.label]
    gen = {t.key: {"new_text": "Text."} for t in targets}
    grades = '{"A": {"correspondence": 5, "completeness": 4, "clarity": 4}, "B": {"correspondence": 2, "completeness": 2, "clarity": 3}}'
    judged = run_judge(targets, gen, gen, Answers(grades), tmp_path / "judge.jsonl", 42)
    assert len(judged) == 2 and parse_grades("x") is None and isinstance(order_of("k", 1), bool)
    first = judged[targets[0].key]
    assert {first["ctx"]["correspondence"], first["noctx"]["correspondence"]} == {5, 2}
    path = tmp_path / "human.xlsx"
    assert export_sheet(targets, gen, gen, judged, path, 3, 1) == 3
    wb = load_workbook(path)
    ws, key = wb["grades"], {r[0]: (r[1], r[2]) for r in wb["key"].iter_rows(min_row=2, values_only=True)}
    for row in range(2, 5):

        target, variant = key[ws.cell(row, 1).value]
        for col, criterion in zip((5, 6, 7), ("correspondence", "completeness", "clarity")):
            ws.cell(row, col).value = judged[target][variant][criterion]
    wb.save(path)
    check = agreement(read_sheet(path), judged)
    assert check["n"] == 3 and check["reliable"] and check["correspondence"]["kappa"] == pytest.approx(1.0)
    assert len(check["points"]["clarity"]) == 3

def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode().strip()

@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    repo = root / "repos" / "shop"
    shutil.copytree(EXAMPLES / "project", repo)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "base")
    parent = git(repo, "rev-parse", "HEAD")
    (repo / "shop" / "scores.py").write_text((EXAMPLES / "changes" / "scores_v2.py").read_text(encoding="utf-8"),
                                             encoding="utf-8")
    git(repo, "commit", "-qam", "make best_score return the minimum")
    commit = git(repo, "rev-parse", "HEAD")
    (root / "dataset.yaml").write_text(f"repos:\n  - {{name: shop, url: none, commit: {commit}, split: test}}\n",
                                       encoding="utf-8")
    p = pair(1, 1, "(c)", repo="shop", commit=commit, fragment="docstring:shop.scores.best_score",
             unit="shop.scores.best_score")
    p.parent, p.fragment_path, p.fragment_text = parent, "shop/scores.py", "Return the highest score from the list."
    p.old_code = 'def best_score(scores):\n    """(docstring hidden)"""\n    return max(scores)'
    p.new_code = 'def best_score(scores):\n    """(docstring hidden)"""\n    return min(scores)'

    return load_spec(root / "dataset.yaml"), p

@pytest.mark.parametrize("use_context", [False, True])
def test_generation_on_repository(dataset, tmp_path, use_context):
    spec, p = dataset
    config = load_config(ROOT)
    config["models"]["generator"]["tokenizer"] = None
    client = Answers("<<<TEXT\nReturn the lowest score from the list.\nTEXT>>>")
    path = tmp_path / "gen.jsonl"
    done = run_generation(targets_of([p]), spec, HashEncoder(), client, TokenCounter(), config, path, use_context)
    item = done[targets_of([p])[0].key]
    assert item["status"] == "ok" and item["new_text"].startswith("Return the lowest")
    assert (item["context_tokens"] > 0) == use_context and json.loads(path.read_text(encoding="utf-8").splitlines()[0])["key"]
    assert read_jsonl(path) and client.calls == 1
    run_generation(targets_of([p]), spec, HashEncoder(), client, TokenCounter(), config, path, use_context)
    assert client.calls == 1

def test_repair_finds_text_cut_by_old_parser(tmp_path, monkeypatch):
    from docsync.experiment import run
    test, cal = synthetic()
    folder = tmp_path / "exp"
    folder.mkdir()
    s = run.Setup(None, {"experiment": {}}, HashEncoder(), Thresholds(0.1, 0.05, 0.05), test, cal, folder)
    key = targets_of(test)[0].key
    raw = "<<<TEXT\nExample:\n>>> f(1)\n2\nTEXT>>>"
    cut = {"key": key, "new_text": "Example:", "raw": raw, "status": "ok"}
    good = {"key": targets_of(test)[1].key, "new_text": "Fine.", "raw": "<<<TEXT\nFine.\nTEXT>>>", "status": "ok"}
    (folder / "generation_ctx.jsonl").write_text(json.dumps(cut) + "\n" + json.dumps(good) + "\n", encoding="utf-8")
    (folder / "judge.jsonl").write_text(json.dumps({"key": key}) + "\n", encoding="utf-8")
    result = run.step_repair(s)
    assert result["affected"] == [key] and list(s.cache("generation_ctx.jsonl")) == [good["key"]]
    assert not s.cache("judge.jsonl") and run.repaired(s) == {key}

def test_plot_data_and_figures(tmp_path):
    pytest.importorskip("matplotlib")
    from docsync.experiment.analysis import plot_data
    from docsync.experiment.report import figures
    test, cal = synthetic()
    th = Thresholds(0.1, 0.05, 0.05)
    d = decisions(test, cal, th, {"2": {"answer": 1}, "3": {"answer": 1}})
    plots = plot_data(test, cal, th, d, steps=5)
    assert plots["confusion"]["test"] == [[2, 0], [0, 3]] and len(plots["surface"]["f1"]) == 5
    assert plots["repos"]["r"]["positives"] == 2 and len(plots["test"]["delta"]) == 5
    r = analyse(test, d, {"2": {"answer": 1, "cost": 0.0001}}, {}, {}, {}, None, 0.05, 50, 1, None)
    r["plots"] = plots
    names = {p.name for p in figures(r, tmp_path)}
    assert len(plots["sensitivity"]["test"]) == 21 and plots["sensitivity"]["factor"][10] == 1.0
    assert {"confusion.png", "measures.png", "surface.png", "repos.png", "cost_f1.png", "sensitivity.png"} <= names