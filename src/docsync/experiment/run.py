from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..context import make_counter
from ..dataset.spec import DatasetSpec, load_spec
from ..generation.client import make_client
from ..generation.prompts import parse_response
from ..verify import hallucination_rate, text_symbols
from ..verify.verifier import known
from ..progress import stage
from ..semantic import Thresholds, make_encoder
from ..semantic.encoder import Encoder
from . import analysis, report
from .b3 import run_b3
from .data import Pair, Target, experiment_dir, load_pairs, read_jsonl, targets_of
from .decide import decisions, refit_matches
from .generate import KINDS, Checkout, run_generation
from .human import agreement, export_sheet, read_sheet
from .judge import candidate_text, run_judge

@dataclass
class Setup:
    spec: DatasetSpec
    config: dict
    encoder: Encoder
    th: Thresholds
    test: list[Pair]
    cal: list[Pair]
    folder: Path

    @property
    def settings(self) -> dict:

        return self.config.get("experiment", {})

    @property
    def targets(self) -> list[Target]:
        return targets_of(self.test)

    def path(self, name: str) -> Path:
        return self.folder / name

    def cache(self, name: str) -> dict:
        return read_jsonl(self.path(name))

def setup(spec_path: str | Path) -> Setup:
    spec = load_spec(spec_path)
    config = spec.config()
    encoder = make_encoder(config, cache=spec.root / "cache" / "vectors.sqlite")
    calibrated = config.get("calibration", {}).get("encoder")
    if calibrated and calibrated != encoder.name:
        raise SystemExit(f"thresholds were calibrated for {calibrated}, encoder is {encoder.name}")
    th = Thresholds.from_config(config)
    return Setup(spec, config, encoder, th, load_pairs(spec, encoder, "test"), load_pairs(spec, encoder, "cal"),
                 experiment_dir(spec))

def status(s: Setup) -> list[str]:
    targets = s.targets
    positive = [t for t in targets if t.label == 1]
    b3, judged = s.cache("b3.jsonl"), s.cache("judge.jsonl")
    ctx, noctx = s.cache("generation_ctx.jsonl"), s.cache("generation_noctx.jsonl")
    spent = sum(x.get("cost", 0) for cache in (b3, ctx, noctx, judged) for x in cache.values())
    return [f"test pairs: {len(s.test)}; fragments: {len(targets)}; positive fragments: {len(positive)}",
            f"B3 decisions:              {len(b3)}/{len(s.test)}",
            f"generation with context:   {len(ctx)}/{len(targets)}",

            f"generation without context: {len(noctx)}/{len(positive)} (positive fragments only)",
            f"judge:                     {len(judged)}/{len(positive)}",
            f"human sheet:               {'exported' if s.path('judge_human.xlsx').is_file() else 'not exported'}",
            f"spent so far: ${spent:.4f}"]

def step_b3(s: Setup, limit: int | None = None) -> dict:
    return run_b3(s.test, make_client(s.config), s.path("b3.jsonl"), limit)

def step_generate(s: Setup, variant: str, limit: int | None = None, repo: str | None = None) -> dict:
    targets = s.targets if variant == "ctx" else [t for t in s.targets if t.label == 1]
    if repo:
        targets = [t for t in targets if t.first.repo == repo]
    return run_generation(targets, s.spec, s.encoder, make_client(s.config), make_counter(s.config), s.config,
                          s.path(f"generation_{variant}.jsonl"), variant == "ctx", limit)

def step_judge(s: Setup, limit: int | None = None) -> dict:
    positive = [t for t in s.targets if t.label == 1]
    return run_judge(positive, s.cache("generation_ctx.jsonl"), s.cache("generation_noctx.jsonl"),
                     make_client(s.config, "judge"), s.path("judge.jsonl"), int(s.settings.get("seed", 42)), limit)

def repaired(s: Setup) -> set[str]:
    path = s.path("repaired.json")
    return set(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else set()

def step_repair(s: Setup) -> dict:
    """Re-parses the saved raw responses; fragments whose text was cut by the old parser are removed from the
    caches and from the judge, so that generate and judge produce them again."""
    kinds = {t.key: KINDS.get(t.first.fragment_kind, t.first.fragment_kind) for t in s.targets}
    affected = set()
    for name in ("generation_ctx.jsonl", "generation_noctx.jsonl"):
        cache = s.cache(name)
        for key, item in cache.items():
            if not item.get("raw") or kinds.get(key) == "api_endpoint" or item.get("new_text") is None:
                continue
            text, _, error = parse_response(kinds.get(key, "docstring"), item["raw"])
            if error is None and text != item["new_text"]:
                affected.add(key)
    for name in ("generation_ctx.jsonl", "generation_noctx.jsonl", "judge.jsonl"):
        cache = s.cache(name)
        kept = [item for key, item in cache.items() if key not in affected]
        s.path(name).write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in kept), encoding="utf-8")
    known = repaired(s) | affected
    s.path("repaired.json").write_text(json.dumps(sorted(known), ensure_ascii=False, indent=1), encoding="utf-8")
    return {"affected": sorted(affected), "repaired_total": len(known)}

def human_export(s: Setup) -> tuple[Path, int]:
    positive = [t for t in s.targets if t.label == 1]
    path = s.path("judge_human.xlsx")
    if path.is_file():
        raise SystemExit(f"{path} exists; grade it or delete it to export a new sample")
    n = export_sheet(positive, s.cache("generation_ctx.jsonl"), s.cache("generation_noctx.jsonl"),
                     s.cache("judge.jsonl"), path, int(s.settings.get("human_items", 40)), int(s.settings.get("seed", 42)))
    return path, n

def judge_check(s: Setup) -> dict | None:
    path = s.path("judge_human.xlsx")
    if not path.is_file():

        return None
    changed = repaired(s)
    rows = [r for r in read_sheet(path) if r["target"] not in changed]
    if not rows:
        return None
    result = agreement(rows, s.cache("judge.jsonl"))
    result["excluded"] = len(read_sheet(path)) - len(rows)
    return result

def hr_baseline(s: Setup) -> dict | None:
    """HR (2.6) of the developer texts (before and after the commit) on the fragments with a reference, against the
    symbols of the code after the commit; cached in hr_baseline.json."""
    path = s.path("hr_baseline.json")
    with_ctx, without_ctx = s.cache("generation_ctx.jsonl"), s.cache("generation_noctx.jsonl")
    targets = [t for t in s.targets if t.label == 1 and t.reference and t.key in with_ctx and t.key in without_ctx]
    if not targets:
        return None
    signature = sorted(t.key for t in targets)
    if path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("targets") == signature:
            return cached["result"]
    stage(f"HR baseline: symbols of {len({(t.first.repo, t.first.commit) for t in targets})} commits ...")
    texts = {"developer text after the commit (reference)": lambda t: t.reference,
             "developer text before the commit": lambda t: t.first.fragment_text,
             "generated with context": lambda t: candidate_text(with_ctx[t.key]),
             "generated without context": lambda t: candidate_text(without_ctx[t.key])}
    values = {name: [] for name in texts}
    unknown: dict[str, int] = {}
    checkout = Checkout(s.spec, s.encoder, s.config, use_context=False)
    try:
        for t in sorted(targets, key=lambda t: (t.first.repo, t.first.commit)):
            ws = checkout.open(t.first.repo, t.first.commit, t.first.parent)[0]
            for name, text_of in texts.items():
                text = text_of(t)
                if text_symbols(text):
                    values[name].append(hallucination_rate(text, ws.symbols))
            for name in text_symbols(candidate_text(with_ctx[t.key])):
                if not known(name, ws.symbols):
                    unknown[name] = unknown.get(name, 0) + 1
    finally:
        checkout.close()
    rows = {name: {"HR": sum(v) / len(v) if v else None, "n": len(v)} for name, v in values.items()}
    top = sorted(unknown.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
    result = {"n": len(targets), "rows": rows, "unknown": top}
    path.write_text(json.dumps({"targets": signature, "result": result}, ensure_ascii=False, indent=1), encoding="utf-8")
    return result

def run_report(s: Setup, figures: bool = True, bert: bool = True) -> tuple[Path, Path, list[Path]]:
    if not refit_matches(s.cal, s.th):
        stage("WARNING: thresholds in config differ from the refit on cal; the frozen ones are used")
    settings = s.settings
    b3_cache = s.cache("b3.jsonl")
    d = decisions(s.test, s.cal, s.th, b3_cache)
    boot, seed, delta = int(settings.get("boot", 10000)), int(settings.get("seed", 42)), float(settings.get("delta", 0.05))
    stage(f"bootstrap with B = {boot} ...")
    result = analysis.analyse(s.test, d, b3_cache, s.cache("generation_ctx.jsonl"), s.cache("generation_noctx.jsonl"),
                              s.cache("judge.jsonl"), judge_check(s), delta, boot, seed,
                              settings.get("bertscore_model", "FacebookAI/roberta-large") if bert else None,
                              int(settings.get("bertscore_layers", 17)), hr_baseline(s))
    result["plots"] = analysis.plot_data(s.test, s.cal, s.th, d)
    models = s.config["models"]
    meta = {"date": date.today().isoformat(), "encoder": s.encoder.model_id, "generator": models["generator"]["model"],
            "judge": models["judge"]["model"], "boot": boot, "seed": seed, "delta": delta}
    result["meta"] = meta
    json_path = analysis.save_json(result, s.path("results.json"))
    md_path = s.path("results.md")
    md_path.write_text(report.markdown(result, meta), encoding="utf-8")
    pictures = report.figures(result, s.path("figures")) if figures else []
    return json_path, md_path, pictures