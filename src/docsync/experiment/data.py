from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..dataset.features import features_path
from ..dataset.spec import DatasetSpec
from ..semantic.encoder import Encoder

GROUPS = ("(a)", "(b)", "(c)", "(d)")

@dataclass
class Pair:
    order: int
    split: str
    repo: str
    commit: str
    parent: str
    entity_old: str
    entity_new: str
    kind: str
    event: str
    change_class: str
    fragment_id: str
    fragment_kind: str
    fragment_path: str
    fragment_title: str
    fragment_text: str
    old_code: str

    new_code: str
    label: int
    group: str
    reference: str
    features: dict = field(default_factory=dict)

    @property
    def target(self) -> str:
        return f"{self.repo}@{self.commit[:10]}:{self.fragment_id}"

    @property
    def unit(self) -> str:
        return f"{self.repo}@{self.commit[:10]}:{self.entity_new}"

@dataclass
class Target:
    key: str
    pairs: list[Pair]

    @property
    def first(self) -> Pair:
        return self.pairs[0]

    @property
    def label(self) -> int:
        return max(p.label for p in self.pairs)

    @property
    def reference(self) -> str:
        return next((p.reference for p in self.pairs if p.label == 1 and p.reference.strip()), "")

    @property

    def units(self) -> list[str]:
        return sorted({p.unit for p in self.pairs})

def experiment_dir(spec: DatasetSpec) -> Path:
    path = spec.labels_dir / "experiment"
    path.mkdir(parents=True, exist_ok=True)
    return path

def _csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"{path} not found")
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

def load_pairs(spec: DatasetSpec, encoder: Encoder, split: str) -> list[Pair]:
    pool = json.loads((spec.labels_dir / "pool.json").read_text(encoding="utf-8"))["pairs"]
    labels = {int(r["order"]): r for r in _csv(spec.labels_dir / "pairs_labeled.csv")}
    path = features_path(spec, encoder, "pairs")
    features = {int(r["order"]): r for r in _csv(path) if r["split"] == split}
    if not features:
        raise SystemExit(f"no {split} features in {path}; run docsync dataset features --split {split}")
    pairs = []
    for p in pool:
        row = labels.get(p["order"])
        if p["split"] != split or row is None or row["label"] not in ("0", "1") or p["order"] not in features:
            continue
        pairs.append(Pair(p["order"], split, p["repo"], p["commit"], p["parent"], p["entity_old"], p["entity_new"],
                          p["kind"], p["event"], p["change_class"], p["fragment_id"], p["fragment_kind"],
                          p["fragment_path"], p["fragment_title"], p["fragment_text"], p["old_code"], p["new_code"],
                          int(row["label"]), row["group"], row.get("reference") or "", features[p["order"]]))
    return sorted(pairs, key=lambda p: p.order)


def targets_of(pairs: list[Pair]) -> list[Target]:
    groups: dict[str, list[Pair]] = defaultdict(list)
    for p in pairs:
        groups[p.target].append(p)
    return [Target(k, v) for k, v in sorted(groups.items(), key=lambda kv: kv[1][0].order)]

def units_of(pairs: list[Pair]) -> list[str]:
    return sorted({p.unit for p in pairs})

def read_jsonl(path: Path) -> dict[str, dict]:
    found = {}
    if path.is_file():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    item = json.loads(line)
                    found[item["key"]] = item
    return found

def append_jsonl(path: Path, item: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(item, ensure_ascii=False) + "\n")