from __future__ import annotations

from .model import Graph

KIND_NAMES = {"docstring": "Docstring", "readme_section": "README-section",
              "api_endpoint": "API-endpoint", "function": "Function", "class": "Class",
              "module": "Module"}

def _label(text: str) -> str:
    return text.replace('"', "'")

def to_mermaid(graph: Graph) -> str:
    ids: dict[str, str] = {}
    lines = ["flowchart LR"]
    linked_fragments = sorted({e.fragment for e in graph.edges})
    linked_entities = sorted({e.entity for e in graph.edges})
    lines.append('  subgraph Vd["Documentation (V_d)"]')
    for n, fid in enumerate(linked_fragments):
        ids[fid] = f"d{n}"
        f = graph.fragments[fid]
        lines.append(f'    d{n}["{KIND_NAMES[f.kind]}<br/>{_label(f.title)}"]')
    lines.append("  end")
    lines.append('  subgraph Vc["Code (V_c)"]')
    for n, q in enumerate(linked_entities):
        ids[q] = f"c{n}"
        node = graph.entities[q]
        lines.append(f'    c{n}["{KIND_NAMES[node.kind]}<br/>{_label(q)}"]')
    lines.append("  end")
    for e in graph.edges:
        weight = "" if e.weight is None else f" w={e.weight:.2f}"
        style = "-->" if e.type != "describes" else "-.->"
        lines.append(f'  {ids[e.fragment]} {style}|"{e.type}{weight}"| {ids[e.entity]}')

    return "\n".join(lines)