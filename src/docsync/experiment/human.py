from __future__ import annotations

import random
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font

from ..dataset.check import kappa
from .b3 import raw_diff
from .data import Target
from .judge import CRITERIA, candidate_text
from .stats import spearman

HEADERS = ["id", "code change", "documentation before", "candidate", *CRITERIA]

def export_sheet(targets: list[Target], with_ctx: dict, without_ctx: dict, judged: dict, path: Path, n: int,
                 seed: int) -> int:
    """Blind subsample for the human check of the judge (2.2.3.4): no variant, no judge grades."""
    items = [(t, v) for t in targets if t.key in judged for v in ("ctx", "noctx")]
    random.Random(seed).shuffle(items)
    items = items[:n]
    wb = Workbook()
    ws = wb.active
    ws.title = "grades"
    ws.append(HEADERS)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    key = wb.create_sheet("key")
    key.append(["id", "target", "variant"])
    for i, (t, variant) in enumerate(items, 1):
        source = with_ctx if variant == "ctx" else without_ctx

        diff = "\n\n".join(f"{p.entity_new}\n{raw_diff(p)}" for p in t.pairs)
        ws.append([i, diff[:30000], t.first.fragment_text[:30000], candidate_text(source[t.key])[:30000]])
        key.append([i, t.key, variant])
    for column, width in zip("ABCDEFG", (6, 70, 50, 50, 16, 16, 12)):
        ws.column_dimensions[column].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    key.sheet_state = "hidden"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return len(items)

def read_sheet(path: Path) -> list[dict]:
    wb = load_workbook(path, read_only=True)
    keys = {int(r[0]): (r[1], r[2]) for r in wb["key"].iter_rows(min_row=2, values_only=True) if r[0] is not None}
    rows = []
    for r in wb["grades"].iter_rows(min_row=2, values_only=True):
        if r[0] is None or any(v in (None, "") for v in r[4:7]):
            continue
        target, variant = keys[int(r[0])]
        rows.append({"target": target, "variant": variant, **{c: int(v) for c, v in zip(CRITERIA, r[4:7])}})
    return rows

def agreement(human: list[dict], judged: dict) -> dict:
    """Spearman correlation and Cohen's κ (2.10) on grades binarized as 4-5 acceptable."""
    result = {"n": 0}
    pairs = [(h, judged[h["target"]][h["variant"]]) for h in human if h["target"] in judged]
    result["n"] = len(pairs)
    for c in (*CRITERIA, "mean"):
        if c == "mean":
            hx = [sum(h[k] for k in CRITERIA) / 3 for h, _ in pairs]

            jx = [sum(j[k] for k in CRITERIA) / 3 for _, j in pairs]
        else:
            hx = [h[c] for h, _ in pairs]
            jx = [j[c] for _, j in pairs]
        result[c] = {"spearman": spearman(hx, jx), "kappa": kappa([int(v >= 4) for v in hx], [int(v >= 4) for v in jx])}
    result["points"] = {c: [[h[c], j[c]] for h, j in pairs] for c in CRITERIA}
    result["reliable"] = bool(pairs) and result["correspondence"]["kappa"] > 0.6
    return result