from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .mine import LinkCandidate, Pair

PAIR_COLUMNS = [("order", 7), ("card", 8), ("split", 7), ("repo", 14), ("entity_old", 40),
                ("entity_new", 40), ("event", 10), ("edge_type", 11), ("fragment_id", 45),
                ("signature_changed", 10), ("consistent_before", 10), ("label", 8),
                ("reason", 50), ("notes", 30)]
PAIR_INPUT = {"signature_changed", "consistent_before", "label", "reason", "notes"}
LINK_COLUMNS = [("order", 7), ("card", 8), ("split", 7), ("repo", 14), ("fragment_id", 50),
                ("entity", 45), ("basis", 20), ("link", 8), ("notes", 30)]
LINK_INPUT = {"link", "notes"}
META_COLUMNS = ["pair_id", "order", "split", "repo", "commit", "parent", "change_class",
                "fragment_kind", "fragment_path", "doc_touched", "reference"]
YELLOW = PatternFill("solid", fgColor="FFF2CC")

def _write(path: Path, title: str, columns, inputs, rows, binary: set[str]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = title
    ws.append([c for c, _ in columns])
    for n, (name, width) in enumerate(columns, 1):
        cell = ws.cell(row=1, column=n)
        cell.font = Font(bold=True)
        ws.column_dimensions[cell.column_letter].width = width

    for row in rows:
        ws.append([row.get(c, "") for c, _ in columns])
    for r in range(2, ws.max_row + 1):
        card = ws.cell(row=r, column=2)
        card.hyperlink = card.value
        card.value = "open"
        card.font = Font(color="0563C1", underline="single")
        for n, (name, _) in enumerate(columns, 1):
            if name in inputs:
                ws.cell(row=r, column=n).fill = YELLOW
    validation = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
    ws.add_data_validation(validation)
    for n, (name, _) in enumerate(columns, 1):
        if name in binary:
            letter = ws.cell(row=1, column=n).column_letter
            validation.add(f"{letter}2:{letter}{max(ws.max_row, 2)}")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(path)

def write_pairs(path: Path, pairs: list[Pair]) -> None:
    rows = [{"order": p.order, "card": f"cards_{p.split}.html#p{p.order:04d}", "split": p.split,
             "repo": p.repo, "entity_old": p.entity_old, "entity_new": p.entity_new,
             "event": p.event, "edge_type": p.edge_type, "fragment_id": p.fragment_id,
             "signature_changed": p.signature_changed} for p in pairs]
    _write(path, "pairs", PAIR_COLUMNS, PAIR_INPUT, rows,
           {"signature_changed", "consistent_before", "label"})

def write_meta(path: Path, pairs: list[Pair]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=META_COLUMNS)
        writer.writeheader()

        for p in pairs:
            writer.writerow({c: getattr(p, c) for c in META_COLUMNS})

def write_links(path: Path, links: list[LinkCandidate]) -> None:
    rows = [{"order": x.order, "card": f"links_{x.split}.html#l{x.order:04d}", "split": x.split,
             "repo": x.repo, "fragment_id": x.fragment_id, "entity": x.entity,
             "basis": "mention" if x.basis.startswith("mention") else "random"} for x in links]
    _write(path, "links", LINK_COLUMNS, LINK_INPUT, rows, {"link"})

def write_second(path: Path, rows: list[dict]) -> None:
    columns = [c for c in PAIR_COLUMNS if c[0] not in ("signature_changed",)]
    cleaned = [{k: v for k, v in r.items() if k not in ("consistent_before", "label", "reason", "notes")}
               for r in rows]
    for r, src in zip(cleaned, rows):
        r["card"] = src["card_link"]
    _write(path, "second", columns, {"consistent_before", "label", "reason", "notes"}, cleaned,
           {"consistent_before", "label"})

def read_sheet(path: Path) -> list[dict]:
    ws = load_workbook(path).active
    header = [c.value for c in ws[1]]
    rows = []
    for r in range(2, ws.max_row + 1):
        values = [ws.cell(row=r, column=n).value for n in range(1, len(header) + 1)]
        row = dict(zip(header, values))
        card = ws.cell(row=r, column=header.index("card") + 1) if "card" in header else None
        row["card_link"] = card.hyperlink.target if card is not None and card.hyperlink else ""
        rows.append(row)
    return rows