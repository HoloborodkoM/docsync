import pytest

from docsync.parsing import SkipFile, get_adapter

SRC = '''"""Module doc."""
import math

# comment
def best_score(scores):
    """Return the highest score from the list."""
    # pick max
    return max(scores)


class Board:
    """A board."""

    @staticmethod
    def make(a: int, b=2, *args, c: str = "x", **kw) -> "Board":
        return Board()

    def total(self, items):
        tmp = 0
        for p in items:
            tmp += p
        return tmp
'''


@pytest.fixture(scope="module")
def adapter():
    return get_adapter("python")



@pytest.fixture(scope="module")
def entities(adapter):
    return {e.qualname: e for e in adapter.parse_source(SRC, "pkg/scores.py")}


def test_qualnames(entities):
    assert set(entities) == {
        "pkg.scores", "pkg.scores.best_score", "pkg.scores.Board",
        "pkg.scores.Board.make", "pkg.scores.Board.total",
    }


def test_kinds_and_parents(entities):
    assert entities["pkg.scores"].kind == "module"
    assert entities["pkg.scores.Board"].kind == "class"
    total = entities["pkg.scores.Board.total"]
    assert total.kind == "function" and total.is_method
    assert total.parent == "pkg.scores.Board"


def test_docstrings(entities):
    assert entities["pkg.scores"].docstring == "Module doc."
    best = entities["pkg.scores.best_score"]
    assert best.docstring == "Return the highest score from the list."
    assert best.docstring_lines == (6, 6)
    assert entities["pkg.scores.Board.total"].docstring is None


def test_code_text_without_docstring_and_comments(entities):
    text = entities["pkg.scores.best_score"].code_text

    assert text == "def best_score(scores):\n    return max(scores)"


def test_method_text_is_dedented(entities):
    assert entities["pkg.scores.Board.total"].code_text.startswith("def total(self, items):")


def test_params_and_signature(entities):
    make = entities["pkg.scores.Board.make"]
    assert [p.name for p in make.params] == ["a", "b", "args", "c", "kw"]
    assert make.params[2].kind == "var_positional"
    assert make.params[4].kind == "var_keyword"
    assert make.params[0].annotation == "int"
    assert make.params[1].default == "2"
    assert make.returns == '"Board"'
    assert make.signature.startswith("@staticmethod def make(")
    assert entities["pkg.scores.Board.total"].param_names == ["items"]


def test_formatting_does_not_change_tree(adapter):
    a = "def f(x):\n    '''Doc.'''\n    return max( x )\n"
    b = "def f(x):\n    '''Інший опис.'''\n\n    # коментар\n    return max(x)\n"
    fa = adapter.parse_source(a, "m.py")[1]
    fb = adapter.parse_source(b, "m.py")[1]
    assert fa.fingerprint == fb.fingerprint


def test_semantic_change_changes_tree(adapter):
    a = "def f(x):\n    return max(x)\n"
    b = "def f(x):\n    return min(x)\n"
    fa = adapter.parse_source(a, "m.py")[1]
    fb = adapter.parse_source(b, "m.py")[1]

    assert fa.fingerprint != fb.fingerprint


def test_syntax_error_is_skipped(adapter):
    with pytest.raises(SkipFile):
        adapter.parse_source("def f(:\n    pass\n", "broken.py")


@pytest.mark.parametrize("path, expected", [
    ("pkg/scores.py", "pkg.scores"),
    ("src/pkg/scores.py", "pkg.scores"),
    ("pkg/__init__.py", "pkg"),
    ("pkg\\sub\\mod.py", "pkg.sub.mod"),
])
def test_module_qualname(adapter, path, expected):
    assert adapter.module_qualname(path) == expected