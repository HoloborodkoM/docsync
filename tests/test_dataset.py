import shutil
import subprocess

import pytest
from openpyxl import load_workbook

from docsync.dataset import check, kappa, load_spec, make_second, mine_all

V1 = '''def best_score(scores):
    """Return the highest score from the list."""
    return max(scores)

def mean(scores):
    """Return the arithmetic mean."""
    total = sum(scores)
    return total / len(scores)
'''
V2 = V1.replace("max(", "min(")
V3 = V2.replace("total", "s")
README = "# Demo\n\n## Best\n\nUse `best_score(scores)` to get the highest score.\n"

def test_kappa_formula():
    assert kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    assert round(kappa([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1]), 3) == 0.333

@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_mine_label_check(tmp_path):
    repo = tmp_path / "data" / "repos" / "demo"
    repo.mkdir(parents=True)

    def git(*args):

        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    (repo / "README.md").write_text(README, encoding="utf-8")
    for n, text in enumerate([V1, V2, V3], 1):
        (repo / "scores.py").write_text(text, encoding="utf-8")
        git("add", ".")
        git("commit", "-q", "-m", f"v{n}")
    head = git("rev-parse", "HEAD").strip()
    spec_path = tmp_path / "data" / "dataset.yaml"
    spec_path.write_text(
        "seed: 1\nmax_commits: 10\nper_commit: 5\nquotas: {pilot: 0}\n"
        f"repos:\n  - {{name: demo, url: none, commit: {head}, split: test}}\n", encoding="utf-8")
    spec = load_spec(spec_path)
    mine_all(spec, log=lambda *a: None)
    labels = tmp_path / "data" / "labels"
    for name in ("pairs.xlsx", "meta.csv", "links.xlsx", "pool.json", "cards_test.html"):
        assert (labels / name).exists()

    wb = load_workbook(labels / "pairs.xlsx")
    ws = wb.active
    header = [c.value for c in ws[1]]
    rows = {ws.cell(row=r, column=header.index("fragment_id") + 1).value + "|" +
            ws.cell(row=r, column=header.index("entity_old") + 1).value: r for r in range(2, ws.max_row + 1)}
    assert set(rows) == {"docstring:scores.best_score|scores.best_score",
                         "readme:README.md#best|scores.best_score",
                         "docstring:scores.mean|scores.mean"}
    for key, r in rows.items():
        ws.cell(row=r, column=header.index("consistent_before") + 1).value = 1
        ws.cell(row=r, column=header.index("label") + 1).value = 0 if "mean" in key else 1

    wb.save(labels / "pairs.xlsx")

    assert check(spec, log=lambda *a: None) == 0
    exported = (labels / "pairs_labeled.csv").read_text(encoding="utf-8")
    assert exported.count("(c)") == 2 and exported.count("(d)") == 1
    assert "Return the lowest score" not in exported

    make_second(spec, 2, log=lambda *a: None)
    second = load_workbook(labels / "second.xlsx").active
    assert second.max_row == 3
    assert "label" in [c.value for c in second[1]]
    assert all(second.cell(row=r, column=[c.value for c in second[1]].index("label") + 1).value is None
               for r in (2, 3))