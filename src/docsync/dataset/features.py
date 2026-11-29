from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from ..diff import ast_diff
from ..progress import Ticker
from ..semantic import Encoder, lexical_sign, link_weight, normalized_code, snippet_entity
from ..semantic.rule import measure
from .spec import DatasetSpec

PAIR_COLUMNS = ["order", "split", "repo", "pair_id", "event", "change_class", "signature_changed",
                "group", "sigma", "lam", "lam_reason", "unchanged", "delta", "s_old", "s_new", "delta_s",
                "label"]
LINK_COLUMNS = ["order", "split", "repo", "fragment_id", "entity", "basis", "mention", "w", "link"]

def slug(encoder: Encoder) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", encoder.model_id)

def features_path(spec: DatasetSpec, encoder: Encoder, kind: str) -> Path:
    return spec.labels_dir / f"{kind}_features__{slug(encoder)}.csv"

def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"{path} not found; run docsync dataset check first")
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def _pool(spec: DatasetSpec) -> dict:
    return json.loads((spec.labels_dir / "pool.json").read_text(encoding="utf-8"))

def pair_features(spec: DatasetSpec, encoder: Encoder, splits: tuple[str, ...], log=print) -> Path:
    labeled = {int(r["order"]): r for r in _read_csv(spec.labels_dir / "pairs_labeled.csv")}
    pairs = [p for p in _pool(spec)["pairs"] if p["split"] in splits and p["order"] in labeled]
    log(f"pairs: {len(pairs)} labeled in {', '.join(splits)}")
    prepared = []
    ticker = Ticker("structural and lexical signs", total=len(pairs))
    for p in pairs:
        old_text, old_fp = normalized_code(p["old_code"], p["kind"])
        new_text, new_fp = normalized_code(p["new_code"], p["kind"])
        unchanged = old_fp is not None and old_fp == new_fp
        sigma, lam, why = 0, 0, []
        if not unchanged and p["change_class"] != "cosmetic":
            sigma = ast_diff.compare(old_text, new_text, own_level=1).sigma
        old_entity, new_entity = snippet_entity(p["old_code"], p["kind"]), snippet_entity(p["new_code"], p["kind"])
        if not unchanged and old_entity is not None and new_entity is not None:
            lam, why = lexical_sign(old_entity, new_entity, p["fragment_text"])
        prepared.append((p, old_text, new_text, unchanged, sigma, lam, "; ".join(why)))
        ticker.tick()
    ticker.done()
    codes = [text for _, old, new, unchanged, *_ in prepared if not unchanged for text in (old, new)]
    encoder.prefetch(codes, [item[0]["fragment_text"] for item in prepared], log=log)
    rows = []
    for p, old_text, new_text, unchanged, sigma, lam, why in prepared:
        row = labeled[p["order"]]
        delta = s_old = s_new = delta_s = 0.0
        if not unchanged:
            delta, s_old, s_new, delta_s = (round(x, 6) for x in measure(old_text, new_text, p["fragment_text"], encoder))
        rows.append({"order": p["order"], "split": p["split"], "repo": p["repo"], "pair_id": p["pair_id"],
                     "event": p["event"], "change_class": p["change_class"],
                     "signature_changed": row["signature_changed"], "group": row["group"],
                     "sigma": sigma, "lam": lam, "lam_reason": why, "unchanged": int(unchanged),
                     "delta": delta, "s_old": s_old, "s_new": s_new, "delta_s": delta_s, "label": row["label"]})
    path = features_path(spec, encoder, "pairs")
    if path.is_file():
        rows += [r for r in _read_csv(path) if r["split"] not in splits]
    _write_csv(path, PAIR_COLUMNS, sorted(rows, key=lambda r: int(r["order"])))
    log(f"saved {path} ({len(rows)} pairs)")
    return path

def link_features(spec: DatasetSpec, encoder: Encoder, log=print) -> Path:
    labeled = {int(r["order"]): int(r["link"]) for r in _read_csv(spec.labels_dir / "links_labeled.csv")}
    links = [x for x in _pool(spec)["links"] if int(x["order"]) in labeled]
    log(f"links: {len(links)} labeled")
    codes = {x["link_id"]: normalized_code(x["entity_code"], x["entity_kind"])[0] for x in links}
    encoder.prefetch(sorted(set(codes.values())), sorted({x["fragment_text"] for x in links}), log=log)
    rows = []
    for x in links:
        w = round(link_weight(encoder.code(codes[x["link_id"]]), encoder.text(x["fragment_text"])), 6)
        mention = int(x["basis"].startswith("mention"))
        rows.append({"order": int(x["order"]), "split": x["split"], "repo": x["repo"],
                     "fragment_id": x["fragment_id"], "entity": x["entity"], "basis": x["basis"],
                     "mention": mention, "w": w, "link": labeled[int(x["order"])]})
    path = features_path(spec, encoder, "links")
    _write_csv(path, LINK_COLUMNS, sorted(rows, key=lambda r: r["order"]))
    log(f"saved {path} ({len(rows)} links)")
    return path

def read_features(path: Path) -> list[dict]:
    return _read_csv(path)