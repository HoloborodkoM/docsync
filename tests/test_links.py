import shutil
from pathlib import Path

import pytest

from docsync.config import load_config
from docsync.links import Graph, build_graph, fragments_mentioning, to_mermaid
from docsync.links.markdown import code_spans, split_sections
from docsync.links.mentions import build_index, find_mentions
from docsync.links.openapi import normalize_route, parse_spec
from docsync.links.routes import routes_of
from docsync.parsing import get_adapter, matches

PROJECT = Path(__file__).resolve().parents[1] / "examples" / "project"

MD = """Вступ без заголовка.

# Title

Text with `code_span` here.

```python
# not a heading
x = 1
```

Sub
---

Body.

# Title


Again.
"""

def test_markdown_sections():
    sections = split_sections(MD, "README.md")
    assert [s.title for s in sections] == ["README.md", "Title", "Sub", "Title"]
    assert [s.level for s in sections] == [0, 1, 2, 1]
    assert sections[1].id == "readme:README.md#title"
    assert sections[3].id == "readme:README.md#title-1"
    assert sections[1].start_line == 3 and sections[1].end_line == 11
    assert "# not a heading" in sections[1].text

def test_code_spans():
    assert code_spans("a `x.y()` b\n```\nfoo(1)\n```\n") == ["x.y()", "foo(1)"]

def test_openapi_fragments():
    text = (PROJECT / "openapi.yaml").read_text(encoding="utf-8")
    frags = {f.id: f for f in parse_spec(text, "openapi.yaml")}
    best = frags["api:GET /scores/best"]
    assert best.operation_id == "get_best"
    assert "parameter limit: How many last results to consider." in best.text
    assert "response 200: The highest score." in best.text
    assert (best.start_line, best.end_line) == (7, 18)

def test_normalize_route():
    assert normalize_route("/users/<int:user_id>/") == "/users/{user_id}"
    assert normalize_route("items/{id}") == "/items/{id}"

def test_routes_from_decorators():
    adapter = get_adapter("python")
    src = (PROJECT / "shop" / "api.py").read_bytes()

    ents = {e.name: e for e in adapter.parse_source(src, "shop/api.py")}
    assert [(r.method, r.route) for r in routes_of(ents["get_best"])] == [("get", "/scores/best")]
    assert routes_of(ents["total_endpoint"])[0].operation_id == "board_total"
    assert routes_of(ents["add_item"])[0].summary == "Add a result"
    assert routes_of(ents["health"])[0].method == "get"
    only_doc = adapter.parse_source('@app.get("/x")\ndef f():\n    """Doc."""\n', "m.py")[1]
    assert routes_of(only_doc)[0].route == "/x"

def _mentions(text, source):
    entities = get_adapter("python").parse_source(source, "pkg/mod.py")
    fragment = split_sections(text, "README.md")[0]
    kinds = {e.qualname: e.kind for e in entities}
    return find_mentions(fragment, build_index(entities), kinds)

def test_mentions_rules():
    source = "class Board:\n    def add(self):\n        pass\n\ndef mean_value(x):\n    pass\n\ndef total(x):\n    pass\n\nclass Other:\n    def total(self):\n        pass\n"
    found = _mentions("Board keeps results; use `board.add()` and mean_value. Total is total.", source)
    assert set(found) == {"pkg.mod.Board", "pkg.mod.Board.add", "pkg.mod.mean_value"}
    assert _mentions("Call `total(x)` here.", source) == {}
    assert set(_mentions("See `pkg.mod` and `mod`.", source)) == {"pkg.mod"}

def test_patterns_for_docs():
    assert matches("docs/usage.md", ["docs/**/*.md"])
    assert matches("docs/a/b.md", ["docs/**/*.md"])

@pytest.fixture()
def config():
    return load_config(PROJECT)

def test_graph_of_example_project(config):
    graph, skipped = build_graph(PROJECT, config)
    assert skipped == []

    types = [e.type for e in graph.edges]
    assert (types.count("documents"), types.count("specifies"), types.count("describes")) == (13, 3, 6)
    spec = {(e.fragment, e.entity) for e in graph.edges if e.type == "specifies"}
    assert spec == {("api:GET /scores/best", "shop.api.get_best"),
                    ("api:GET /board/total", "shop.api.total_endpoint"),
                    ("api:POST /board/items", "shop.api.add_item")}
    assert graph.edges_from("api:DELETE /board/reset") == []
    assert {f.id for f in graph.fragments_of("shop.scores.best_score")} == {
        "docstring:shop.scores.best_score", "readme:README.md#найкращий-результат"}
    assert all(e.weight is None for e in graph.edges if e.type == "describes")

def test_semantic_links_and_incremental_update(config, tmp_path):
    root = tmp_path / "project"
    shutil.copytree(PROJECT, root)
    config["thresholds"]["tau_link"] = 0.5
    calls = []

    def scorer(entity, fragment):
        calls.append((entity.qualname, fragment.id))
        return 0.9 if (entity.name, fragment.title) == ("normalize", "Нормування") else -0.2

    graph, _ = build_graph(root, config, scorer=scorer)
    edge = [e for e in graph.edges if e.fragment == "readme:docs/usage.md#нормування"][0]
    assert edge.entity == "shop.scores.normalize" and edge.weight == 0.9
    assert edge.basis.startswith("semantic similarity")
    mention = [e for e in graph.edges if e.entity == "shop.scores.best_score" and e.type == "describes"][0]
    assert mention.weight == 0.0 and mention.basis == "mention `best_score`"

    graph.save(root / ".docsync" / "graph.json")
    previous = Graph.load(root / ".docsync" / "graph.json")
    first = len(calls)
    build_graph(root, config, scorer=scorer, previous=previous)

    assert len(calls) == first

    (root / "docs" / "usage.md").write_text("# New\n\nText.\n", encoding="utf-8")
    build_graph(root, config, scorer=scorer, previous=previous)
    assert {f for _, f in calls[first:]} == {"readme:docs/usage.md#new"}

def test_mentions_of_old_name(config):
    graph, _ = build_graph(PROJECT, config)
    found = fragments_mentioning(list(graph.fragments.values()), "best_score")
    assert {f.id for f in found} == {"readme:README.md#найкращий-результат"}

def test_mermaid_export(config):
    graph, _ = build_graph(PROJECT, config)
    text = to_mermaid(graph)
    assert text.startswith("flowchart LR")
    assert '-.->|"describes"|' in text and '-->|"specifies w=1.00"|' in text