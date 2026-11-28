from __future__ import annotations

from pathlib import Path

from ..parsing import Entity, SkipFile, get_adapter, matches, to_posix
from . import ast_diff
from .classify import change_class
from .git_source import collect_versions
from .model import DiffResult, EntityChange, FileVersion

EVENT_ORDER = {"changed": 0, "renamed": 1, "moved": 2, "deleted": 3, "added": 4, "cosmetic": 5}

def _parse_pair(adapter, version: FileVersion, result: DiffResult):
    try:
        old = adapter.parse_source(version.old_source, version.old_path) if version.old_path else []
        new = adapter.parse_source(version.new_source, version.new_path) if version.new_path else []
    except SkipFile as err:
        result.skipped.append(err)
        return [], []
    return old, new

def _diff_text(entity: Entity) -> str:
    if entity.kind == "function":
        return entity.code_text
    return ast_diff.skeleton(entity.code_text)

def _raw(entity: Entity, sources: dict[str, bytes]) -> bytes:
    return sources[entity.path][entity.start_byte:entity.end_byte]

def _words(entity: Entity) -> set[str]:
    return {v for t, v in entity.tokens if t in ("identifier", "string", "integer", "float")} - {entity.name}

def _quick_similarity(a: set[str], b: set[str]) -> float:
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0

def _match_by_tree(old_left: list[Entity], new_left: list[Entity],
                   min_similarity: float, shortlist: int = 3) -> list[tuple[Entity, Entity, float]]:
    candidates = []
    new_words = {n.qualname: _words(n) for n in new_left}
    for old in old_left:
        words = _words(old)
        quick = sorted(((_quick_similarity(words, new_words[n.qualname]), n.qualname, n)
                        for n in new_left if n.kind == old.kind), key=lambda x: (-x[0], x[1]))
        for score, _, new in quick[:shortlist]:
            if score < min_similarity / 2:
                break
            diff = ast_diff.compare(_diff_text(old), _diff_text(new),
                                    ignore={old.name, new.name}, with_script=False)
            if diff.similarity >= min_similarity:
                candidates.append((-diff.similarity, old.qualname, new.qualname, old, new))
    candidates.sort(key=lambda c: c[:3])
    used_old, used_new, pairs = set(), set(), []
    for neg_sim, old_q, new_q, old, new in candidates:
        if old_q in used_old or new_q in used_new:
            continue
        used_old.add(old_q)
        used_new.add(new_q)
        pairs.append((old, new, -neg_sim))
    return pairs

def _pair_change(old: Entity, new: Entity, event: str, similarity: float | None = None,
                 sigma: bool = True) -> EntityChange:
    change = EntityChange(event=event, old=old, new=new, similarity=similarity,
                          trees_equal=(old.fingerprint == new.fingerprint))
    change.change_class = change_class(old, new)
    if event == "changed" and change.trees_equal:
        change.event = "cosmetic"
    if sigma and change.change_class != "cosmetic":
        own_level = 0 if new.kind == "module" else 1
        diff = ast_diff.compare(_diff_text(old), _diff_text(new), own_level=own_level)
        change.sigma, change.reasons = diff.sigma, diff.reasons
    return change

def detect(versions: list[FileVersion], language: str = "python",
           min_similarity: float = 0.5, sigma: bool = True) -> DiffResult:
    adapter = get_adapter(language)
    result = DiffResult()
    old_all: dict[str, Entity] = {}
    new_all: dict[str, Entity] = {}
    old_src: dict[str, bytes] = {}
    new_src: dict[str, bytes] = {}
    for version in versions:
        old, new = _parse_pair(adapter, version, result)
        old_all.update({e.qualname: e for e in old})
        new_all.update({e.qualname: e for e in new})
        if old:
            old_src[to_posix(version.old_path)] = version.old_source
        if new:
            new_src[to_posix(version.new_path)] = version.new_source

    for qualname in sorted(old_all.keys() & new_all.keys()):
        old, new = old_all[qualname], new_all[qualname]
        if _raw(old, old_src) != _raw(new, new_src):
            result.changes.append(_pair_change(old, new, "changed", sigma=sigma))

    old_left = [old_all[q] for q in sorted(old_all.keys() - new_all.keys())]
    new_left = [new_all[q] for q in sorted(new_all.keys() - old_all.keys())]
    for old, new, sim in _match_by_tree(old_left, new_left, min_similarity):
        event = "renamed" if old.name != new.name else "moved"
        result.changes.append(_pair_change(old, new, event, sim, sigma=sigma))
        old_left.remove(old)
        new_left.remove(new)

    result.changes += [EntityChange(event="deleted", old=e, new=None) for e in old_left]
    result.changes += [EntityChange(event="added", old=None, new=e) for e in new_left]
    result.changes.sort(key=lambda c: (EVENT_ORDER[c.event], c.qualname))
    return result

def detect_files(old_file: str | Path, new_file: str | Path, config: dict) -> DiffResult:
    label = to_posix(str(new_file))
    version = FileVersion(old_path=label, new_path=label,
                          old_source=Path(old_file).read_bytes(),
                          new_source=Path(new_file).read_bytes())
    return detect([version], config.get("language", "python"), config["diff"]["min_similarity"])

def detect_git(repo: str | Path, base: str, head: str | None, config: dict,
               staged: bool = False, sigma: bool = True) -> DiffResult:
    adapter = get_adapter(config.get("language", "python"))
    include, exclude = config["files"]["include"], config["files"]["exclude"]

    def keep(path: str) -> bool:
        return (Path(path).suffix in adapter.extensions
                and matches(path, include) and not matches(path, exclude))

    versions = collect_versions(repo, base, head, staged, keep)
    return detect(versions, config.get("language", "python"), config["diff"]["min_similarity"], sigma)