from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict
from pathlib import Path

from .cards import write_cards
from .mine import LinkCandidate, Pair, mine_links, mine_pairs, order_links, order_pairs
from .sheets import read_sheet, write_links, write_meta, write_pairs, write_second
from .spec import DatasetSpec

GROUPS = {(1, 1): "(a)", (1, 0): "(b)", (0, 1): "(c)", (0, 0): "(d)"}

def mine_all(spec: DatasetSpec, force: bool = False, log=print) -> None:
    folder = spec.labels_dir
    if (folder / "pairs.xlsx").exists() and not force:
        raise SystemExit(f"{folder / 'pairs.xlsx'} already exists; use --force to overwrite your labels")
    folder.mkdir(parents=True, exist_ok=True)
    pairs, links = [], []
    for repo in spec.repos:
        log(f"mining {repo.name} ({repo.split})")
        pairs += mine_pairs(spec, repo, log)
        if repo.split == "cal":
            links += mine_links(spec, repo)
    pairs = order_pairs(pairs, spec.seed, spec.quotas.get("pilot", 10))
    links = order_links(links, spec.seed)
    (folder / "pool.json").write_text(json.dumps({"pairs": [asdict(p) for p in pairs],
                                                  "links": [asdict(x) for x in links]},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    write_pairs(folder / "pairs.xlsx", pairs)

    write_meta(folder / "meta.csv", pairs)
    write_links(folder / "links.xlsx", links)
    write_cards(folder, pairs, links)
    counts = {s: sum(1 for p in pairs if p.split == s) for s in ("pilot", "cal", "test")}
    log(f"pairs: {counts}; link candidates: {len(links)}; files in {folder}")

def load_pool(spec: DatasetSpec) -> tuple[list[Pair], list[LinkCandidate]]:
    data = json.loads((spec.labels_dir / "pool.json").read_text(encoding="utf-8"))
    return [Pair(**p) for p in data["pairs"]], [LinkCandidate(**x) for x in data["links"]]

def kappa(first: list[int], second: list[int]) -> float:
    n = len(first)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in zip(first, second) if a == b) / n
    p1 = sum(first) / n
    p2 = sum(second) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)

def landis_koch(value: float) -> str:
    for bound, name in ((0.0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"),
                        (0.8, "substantial"), (1.01, "almost perfect")):
        if value <= bound:
            return name
    return "almost perfect"

def _int(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))

    except (TypeError, ValueError):
        return -1

def check(spec: DatasetSpec, log=print) -> int:
    folder = spec.labels_dir
    with open(folder / "meta.csv", encoding="utf-8") as fh:
        by_order = {int(r["order"]): r for r in csv.DictReader(fh)}
    rows = read_sheet(folder / "pairs.xlsx")
    errors, out = [], []
    stats: dict[str, dict[str, int]] = {}
    for row in rows:
        order = int(row["order"])
        split = row["split"]
        s = stats.setdefault(split, {"total": 0, "labeled": 0, "excluded": 0,
                                     "(a)": 0, "(b)": 0, "(c)": 0, "(d)": 0})
        s["total"] += 1
        sig, before, label = (_int(row.get(k)) for k in ("signature_changed", "consistent_before", "label"))
        if before is None and label is None:
            continue
        if sig not in (0, 1):
            errors.append(f"#{order}: signature_changed must be 0 or 1")
        if before not in (0, 1):
            errors.append(f"#{order}: consistent_before must be 0 or 1")
            continue
        if before == 0:
            s["excluded"] += 1
            continue
        if label not in (0, 1):
            errors.append(f"#{order}: label must be 0 or 1")
            continue
        s["labeled"] += 1
        group = GROUPS[(sig, label)]

        s[group] += 1
        m = by_order[order]
        out.append({"pair_id": m["pair_id"], "order": order, "split": split, "repo": row["repo"],
                    "commit": m["commit"], "entity_old": row["entity_old"], "entity_new": row["entity_new"],
                    "event": row["event"], "edge_type": row["edge_type"], "fragment_id": row["fragment_id"],
                    "signature_changed": sig, "label": label, "group": group,
                    "reason": row.get("reason") or "", "reference": m["reference"] if label == 1 else ""})
    with open(folder / "pairs_labeled.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out[0]) if out else ["pair_id"])
        writer.writeheader()
        writer.writerows(out)
    log(f"{'split':<6} {'total':>6} {'labeled':>8} {'excluded':>9} {'(a)':>5} {'(b)':>5} {'(c)':>5} {'(d)':>5}")
    for split in ("pilot", "cal", "test"):
        s = stats.get(split)
        if s:
            log(f"{split:<6} {s['total']:>6} {s['labeled']:>8} {s['excluded']:>9} "
                f"{s['(a)']:>5} {s['(b)']:>5} {s['(c)']:>5} {s['(d)']:>5}")
    q = spec.quotas
    cal = stats.get("cal", {}).get("labeled", 0)
    test_groups = [stats.get("test", {}).get(g, 0) for g in ("(a)", "(b)", "(c)", "(d)")]
    log(f"\nquota cal: {cal}/{q.get('cal', 80)}; test per group: "
        f"{test_groups} / {q.get('test_per_group', 30)} each")
    _check_links(folder, log)
    _check_second(folder, rows, log)
    for e in errors:
        log(f"ERROR {e}")
    log(f"\nsaved {folder / 'pairs_labeled.csv'} ({len(out)} labeled pairs)")
    return 1 if errors else 0

def _check_links(folder: Path, log) -> None:
    path = folder / "links.xlsx"
    if not path.exists():

        return
    rows = read_sheet(path)
    done = [r for r in rows if _int(r.get("link")) in (0, 1)]
    with open(folder / "links_labeled.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["order", "split", "repo", "fragment_id", "entity", "basis", "link"])
        writer.writeheader()
        for r in done:
            writer.writerow({k: r.get(k) for k in writer.fieldnames} | {"link": _int(r["link"])})
    positives = sum(1 for r in done if _int(r["link"]) == 1)
    log(f"links: {len(done)}/{len(rows)} labeled ({positives} with link=1); quota 100")

def _check_second(folder: Path, rows: list[dict], log) -> None:
    path = folder / "second.xlsx"
    if not path.exists():
        return
    first = {int(r["order"]): r for r in rows}
    a, b, before_diff = [], [], 0
    for r in read_sheet(path):
        order = int(r["order"])
        l1, l2 = _int(first[order].get("label")), _int(r.get("label"))
        c1, c2 = _int(first[order].get("consistent_before")), _int(r.get("consistent_before"))
        if c2 is None and l2 is None:
            continue
        if c1 != c2:
            before_diff += 1
            continue
        if c1 == 1 and l1 in (0, 1) and l2 in (0, 1):
            a.append(l1)
            b.append(l2)
    if a:
        k = kappa(a, b)
        agree = sum(1 for x, y in zip(a, b) if x == y)

        log(f"second annotation: {len(a)} pairs, agreement {agree}/{len(a)}, "
            f"kappa = {k:.3f} ({landis_koch(k)}); consistent_before disagreements: {before_diff}")

def make_second(spec: DatasetSpec, n: int, log=print) -> None:
    folder = spec.labels_dir
    rows = [r for r in read_sheet(folder / "pairs.xlsx")
            if r["split"] in ("cal", "test") and _int(r.get("consistent_before")) == 1
            and _int(r.get("label")) in (0, 1)]
    rng = random.Random(spec.seed + 1)
    positives = [r for r in rows if _int(r.get("label")) == 1]
    negatives = [r for r in rows if _int(r.get("label")) == 0]
    k_pos = min(len(positives), n // 2)
    k_neg = min(len(negatives), n - k_pos)
    k_pos = min(len(positives), n - k_neg)
    chosen = rng.sample(positives, k_pos) + rng.sample(negatives, k_neg)
    chosen.sort(key=lambda r: int(r["order"]))
    path = folder / "second.xlsx"
    if path.exists():
        raise SystemExit(f"{path} already exists")
    write_second(path, chosen)
    log(f"{path}: {len(chosen)} pairs for the second annotator (labels hidden)")