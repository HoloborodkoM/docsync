from __future__ import annotations

import difflib
import html
from pathlib import Path

from .mine import LinkCandidate, Pair

STYLE = """
body{font-family:Segoe UI,Arial,sans-serif;margin:16px;background:#fafafa;color:#222}
.card{background:#fff;border:1px solid #ccc;border-radius:6px;padding:12px 16px;margin:0 0 28px}
h2{font-size:18px;margin:0 0 6px} .meta{color:#555;font-size:13px;margin-bottom:10px}
.cols{display:flex;gap:12px} .cols>div{flex:1;min-width:0}
h3{font-size:14px;margin:10px 0 4px}
pre{background:#f4f4f4;border:1px solid #ddd;padding:8px;overflow:auto;font-size:12.5px;
    font-family:Consolas,monospace;white-space:pre;max-height:420px;margin:0}
pre.doc{white-space:pre-wrap;background:#fffbe6}
.line{display:block} .add{background:#e6ffed} .del{background:#ffeef0}
.hdr{color:#888} a{color:#0563c1}
"""

def _pre(text: str, cls: str = "") -> str:
    return f'<pre class="{cls}">{html.escape(text)}</pre>'

def _diff(old: str, new: str) -> str:
    lines = []
    for line in difflib.unified_diff(old.splitlines(), new.splitlines(), "before", "after", lineterm="", n=3):
        cls = ""
        if line.startswith(("---", "+++", "@@")):
            cls = "hdr"
        elif line.startswith("+"):
            cls = "add"

        elif line.startswith("-"):
            cls = "del"
        lines.append(f'<span class="line {cls}">{html.escape(line) or " "}</span>')
    return "<pre>" + "".join(lines) + "</pre>"

def _page(title: str, body: list[str]) -> str:
    return (f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f'<style>{STYLE}</style></head><body><h1>{html.escape(title)}</h1>{"".join(body)}</body></html>')

def pair_card(p: Pair) -> str:
    entity = p.entity_old if p.entity_old == p.entity_new else f"{p.entity_old} → {p.entity_new}"
    return (f'<div class="card" id="p{p.order:04d}"><h2>#{p.order} · {html.escape(entity)}</h2>'
            f'<div class="meta">split: {p.split} · repo: {p.repo} · event: {p.event} · '
            f'edge: {p.edge_type} · fragment: {html.escape(p.fragment_id)}</div>'
            f'<h3>Documentation fragment (before the change)</h3>{_pre(p.fragment_text, "doc")}'
            f'<h3>Diff of the entity</h3>{_diff(p.old_code, p.new_code)}'
            f'<div class="cols"><div><h3>Code before</h3>{_pre(p.old_code)}</div>'
            f'<div><h3>Code after</h3>{_pre(p.new_code)}</div></div></div>')

def link_card(x: LinkCandidate) -> str:
    return (f'<div class="card" id="l{x.order:04d}"><h2>#{x.order} · {html.escape(x.entity)}</h2>'
            f'<div class="meta">split: {x.split} · repo: {x.repo} · fragment: {html.escape(x.fragment_id)}</div>'
            f'<div class="cols"><div><h3>README section</h3>{_pre(x.fragment_text, "doc")}</div>'
            f'<div><h3>Code entity ({x.entity_kind})</h3>{_pre(x.entity_code)}</div></div></div>')

def write_cards(folder: Path, pairs: list[Pair], links: list[LinkCandidate]) -> None:
    for split in sorted({p.split for p in pairs}):
        cards = [pair_card(p) for p in pairs if p.split == split]
        (folder / f"cards_{split}.html").write_text(_page(f"Pairs: {split}", cards), encoding="utf-8")
    for split in sorted({x.split for x in links}):
        cards = [link_card(x) for x in links if x.split == split]
        (folder / f"links_{split}.html").write_text(_page(f"Links: {split}", cards), encoding="utf-8")