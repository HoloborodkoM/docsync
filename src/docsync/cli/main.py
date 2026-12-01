from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from ..config import load_config
from ..context import make_counter, open_workspace
from ..dataset import calibrate, check, fetch, link_features, load_spec, make_second, mine_all, pair_features
from ..diff import DiffResult, GitError, detect_files, detect_git
from ..generation import GenerationError, load_run, make_client, open_index, propose, save_run
from ..generation.initial import initial
from ..links import build_graph, to_mermaid
from ..parsing import SkipFile, get_adapter, parse_repository, to_posix
from ..progress import finish
from ..semantic import NotCalibrated, Thresholds, make_encoder, run_check, undocumented
from ..semantic.rule import measure
from ..templates import TARGETS, TEMPLATES
from ..update import Rejected, apply_proposals, commit
from ..update.ci import detect, run_ci
from ..verify import check_documentation

CLASS_NAMES = {"signature": "signature", "body": "body", "cosmetic": "cosmetic", None: "-"}
KIND_NAMES = {"docstring": "Docstring", "readme_section": "README", "api_endpoint": "API"}

def cmd_parse(args: argparse.Namespace) -> int:
    """Parse code entities from a file or directory and display or output them in JSON format.

    This function processes a given path (file or directory) to extract code entities such as functions, classes, and modules. It uses configuration from the repository to determine parsing behavior and outputs the results either in a formatted table or as JSON.

    Parameters:
        args (argparse.Namespace): Parsed command-line arguments containing:
            path (str): The path to a Python file or directory to parse.
            repo (str): The repository root directory containing the .docsync.yaml configuration file.
            json (bool): If True, output the entities as JSON instead of a formatted table.

    Returns:
        int: Exit code indicating success (0) or error conditions.
    """
    target = Path(args.path)
    config = load_config(args.repo)
    if target.is_dir():
        entities, skipped = parse_repository(target, config)
    else:
        adapter = get_adapter(config.get("language", "python"))
        try:
            entities, skipped = adapter.parse_source(target.read_bytes(), to_posix(str(target))), []
        except SkipFile as err:
            entities, skipped = [], [err]
    if args.json:
        data = [asdict(e) | {"fingerprint": e.fingerprint} for e in entities]
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(f"{'Kind':<9} {'Entity':<40} {'Lines':<8} {'Docstring':<10} Parameters")
        for e in entities:
            params = ", ".join(e.param_names) if e.kind == "function" else ""
            doc = "yes" if e.docstring else "no"
            print(f"{e.kind:<9} {e.qualname:<40} {f'{e.start_line}-{e.end_line}':<8} {doc:<10} {params}")
        print(f"\nEntities: {len(entities)}; skipped files: {len(skipped)}")
    for err in skipped:
        print(f"WARNING: {err}", file=sys.stderr)
    return 0

def print_diff(result: DiffResult, json_output: bool, verbose: bool) -> None:
    """Prints a human-readable or JSON-formatted diff of changes in a DiffResult object.

    Parameters:
        result: The DiffResult object containing changes and skipped files to print.
        json_output: If True, prints the changes in JSON format. Otherwise, prints a formatted table.
        verbose: If True and not printing JSON, includes additional reason details for each change.

    Returns:
        None
    """
    if json_output:
        data = [{"event": c.event, "kind": c.kind,
                 "old": c.old.qualname if c.old else None,
                 "new": c.new.qualname if c.new else None,
                 "change_class": c.change_class, "sigma": c.sigma,
                 "trees_equal": c.trees_equal, "similarity": c.similarity,
                 "reasons": c.reasons} for c in result.changes]
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(f"{'Event':<10} {'Entity':<45} {'Class':<10} {'σ':<2} {'Sim.':<6} Reason for σ")
        for c in result.changes:
            name = c.qualname
            if c.event in ("renamed", "moved"):
                name = f"{c.old.qualname} -> {c.new.qualname}"
            sim = f"{c.similarity:.2f}" if c.similarity is not None else ""
            reason = c.reasons[0] if c.reasons else ""
            print(f"{c.event:<10} {name:<45} {CLASS_NAMES[c.change_class]:<10} "
                  f"{c.sigma:<2} {sim:<6} {reason}")
            if verbose:
                for extra in c.reasons[1:]:
                    print(f"{'':<78}{extra}")
        print(f"\nChanges: {len(result.changes)}; skipped files: {len(result.skipped)}")
    for err in result.skipped:
        print(f"WARNING: {err}", file=sys.stderr)

def cmd_diff(args: argparse.Namespace) -> int:
    """Compare two files and display the differences detected by the diff engine.

    This function loads the configuration for the repository, detects changes between the specified old and new files using the configured settings, and prints the results in either JSON format or a human-readable format depending on the arguments.

    Parameters:
        args (argparse.Namespace): Command-line arguments containing:
            - repo (str): Path to the repository root.
            - old (str): Path to the old file.
            - new (str): Path to the new file.
            - json (bool): If True, output results in JSON format.
            - verbose (bool): If True, include additional details in the output.

    Returns:
        int: Exit code indicating success (0).
    """
    config = load_config(args.repo)
    print_diff(detect_files(args.old, args.new, config), args.json, args.verbose)
    return 0

def cmd_changes(args: argparse.Namespace) -> int:
    """Show changes between Git tree versions.

    This command compares the repository state between two Git references (base and head) and displays the detected changes in a human-readable or JSON format. It uses the configuration loaded from the repository to determine which files to include or exclude and applies similarity thresholds for change detection.

    Parameters:
        args: An argparse.Namespace object containing the following attributes:
              - repo: Path to the Git repository root.
              - base: Base Git reference (e.g., commit hash or branch name).
              - head: Head Git reference (e.g., commit hash or branch name); if None, uses the working tree.
              - staged: If True, compares only staged changes.
              - json: If True, output is formatted as JSON.
              - verbose: If True, include additional details for each change.

    Returns:
        int: Exit code indicating success (0) or failure (2) due to Git errors.
    """
    config = load_config(args.repo)
    try:
        result = detect_git(args.repo, args.base, args.head, config, staged=args.staged)
    except GitError as err:
        print(f"Git ERROR: {err}", file=sys.stderr)
        return 2
    print_diff(result, args.json, args.verbose)
    return 0

def cmd_graph(args: argparse.Namespace) -> int:
    """Build and display the code-documentation link graph.

    This command constructs a graph that links documentation fragments to code entities,
    showing how documentation specifies or describes code elements. The graph can be
    displayed in various formats or saved to a file.

    Parameters:
        args: Command-line arguments namespace containing:
            path: The root path of the project (default: current directory)
            save: If True, save the graph to .docsync/graph.json
            mermaid: If True, print the graph as Mermaid diagram code
            json: If True, print the graph as JSON

    Returns:
        int: Exit code (0 for success)
    """
    root = Path(args.path)
    graph, skipped = build_graph(root, load_config(root))
    if args.save:
        graph.save(root / ".docsync" / "graph.json")
    if args.mermaid:
        print(to_mermaid(graph))
    elif args.json:
        print(json.dumps(graph.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"{'Kind':<10} {'Fragment':<55} {'Lines':<8}")
        for f in graph.fragments.values():
            print(f"{KIND_NAMES[f.kind]:<10} {f.id:<55} {f'{f.start_line}-{f.end_line}':<8}")
        print(f"\n{'Type':<11} {'Fragment -> entity':<75} {'w':<6} Basis")
        for e in graph.edges:
            weight = "" if e.weight is None else f"{e.weight:.2f}"
            print(f"{e.type:<11} {e.fragment + ' -> ' + e.entity:<75} {weight:<6} {e.basis}")
        counts = {t: sum(1 for e in graph.edges if e.type == t)
                  for t in ("documents", "specifies", "describes")}
        print(f"\nFragments: {len(graph.fragments)}; entities: {len(graph.entities)}; "
              f"edges: {len(graph.edges)} {counts}")
    for err in skipped:
        print(f"WARNING: {err}", file=sys.stderr)
    return 0

def dataset_encoder(spec, name: str | None):
    return make_encoder(spec.config(), name=name, cache=spec.root / "cache" / "vectors.sqlite")

def cmd_dataset(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    if args.action == "fetch":
        fetch(spec)
    elif args.action == "mine":
        mine_all(spec, force=args.force)
    elif args.action == "check":
        return check(spec)
    elif args.action == "second":
        make_second(spec, args.n)
    elif args.action == "features":
        encoder = dataset_encoder(spec, args.encoder)
        splits = ("cal", "test") if args.split == "all" else (args.split,)
        if args.split in ("cal", "all"):
            link_features(spec, encoder)
        pair_features(spec, encoder, splits)
    return 0

def cmd_calibrate(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    calibrate(spec, dataset_encoder(spec, args.encoder), structural=not args.no_structural,
              lexical=not args.no_lexical, save=args.save)
    return 0

def cmd_experiment(args: argparse.Namespace) -> int:
    from .. import experiment
    s = experiment.setup(args.spec)
    if args.action == "status":
        print("\n".join(experiment.status(s)))
    elif args.action == "b3":
        experiment.step_b3(s, args.limit)
        finish()
        print("\n".join(experiment.status(s)))
    elif args.action == "generate":
        for variant in ("ctx", "noctx") if args.variant == "both" else (args.variant,):
            experiment.step_generate(s, variant, args.limit, args.repo)
            finish()
        print("\n".join(experiment.status(s)))
    elif args.action == "judge":
        experiment.step_judge(s, args.limit)
        finish()
        print("\n".join(experiment.status(s)))
    elif args.action == "repair":
        result = experiment.step_repair(s)
        for key in result["affected"]:
            print(f"cut by the old parser, removed: {key}")
        print(f"\nremoved {len(result['affected'])} fragments; run docsync experiment generate --variant both "
              "and docsync experiment judge to produce them again")
        print("\n".join(experiment.status(s)))
    elif args.action == "human":
        path, n = experiment.human_export(s)
        print(f"exported {n} items to {path}; fill the columns correspondence, completeness, clarity (1-5), "
              "save, then run docsync experiment report")
    else:
        json_path, md_path, pictures = experiment.run_report(s, figures=not args.no_figures, bert=not args.no_bert)
        finish()
        print(md_path.read_text(encoding="utf-8"))
        print(f"saved {json_path}\nsaved {md_path}")
        for picture in pictures:
            print(f"saved {picture}")
    return 0

SAMPLE_OLD = "def best_score(scores):\n    return max(scores)"
SAMPLE_NEW = "def best_score(scores):\n    return min(scores)"
SAMPLE_DOC = "Return the highest score from the list."

def cmd_encoder(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    encoder = make_encoder(config, root=args.repo, name=args.encoder)
    print(f"model:     {encoder.name}")
    print(f"revision:  {encoder.revision or 'not pinned (latest)'}")
    for package in ("numpy", "torch", "transformers", "sentence-transformers"):
        try:
            version = md.version(package)
        except md.PackageNotFoundError:
            version = "not installed"
        print(f"{package + ':':<22} {version}")
    started = time.perf_counter()
    delta, s_old, s_new, delta_s = measure(SAMPLE_OLD, SAMPLE_NEW, SAMPLE_DOC, encoder)
    elapsed = time.perf_counter() - started
    if hasattr(encoder, "dimension"):
        print(f"dimension: {encoder.dimension}; device: {encoder.device}")
    try:
        from huggingface_hub import model_info
        print(f"hub commit: {model_info(encoder.name, revision=encoder.revision).sha}")
    except Exception:
        print("hub commit: unavailable (offline or not a hub model)")
    print(f"\nsample: return max(scores) -> return min(scores); doc: '{SAMPLE_DOC}'")
    print(f"Δ = {delta:.4f}   S_old = {s_old:.4f}   S_new = {s_new:.4f}   ΔS = {delta_s:.4f}")
    print(f"time: {elapsed:.2f} s (first call includes model loading); new vectors: {encoder.calls}")
    return 0

def models(config: dict, repo: str, fast: bool = False):
    if fast:
        return None, None
    th = Thresholds.from_config(config)
    calibrated = config.get("calibration", {}).get("encoder")
    encoder = make_encoder(config, root=repo)
    if calibrated and calibrated != encoder.name:
        print(f"WARNING: thresholds were calibrated for {calibrated}, encoder is {encoder.name}", file=sys.stderr)
    return encoder, th

def cmd_check(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    try:
        encoder, th = models(config, args.repo, args.fast)
    except NotCalibrated as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    try:
        reports, result = run_check(args.repo, args.base, args.head, args.staged, config, encoder, th)
        finish()
    except GitError as err:
        print(f"Git ERROR: {err}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps([r.to_dict() for r in reports], ensure_ascii=False, indent=2))
    else:
        print(f"{'d':<2} {'Entity':<42} {'Fragment':<45} {'Δ':>7} {'ΔS':>8} {'σ':>2} {'λ':>2} Channel")
        for r in reports:
            d = r.decision
            delta_s = "" if d.delta_s is None else f"{d.delta_s:.4f}"
            print(f"{d.d:<2} {r.entity_new:<42} {r.fragment_id:<45} {d.delta:>7.4f} {delta_s:>8} "
                  f"{d.sigma:>2} {d.lam:>2} {d.channel}")

            if args.verbose:
                print(f"{'':<3}{r.event}, {r.edge_type} ({r.basis}); {d.explain(th)}")
        updates = sum(r.decision.d for r in reports)
        rule = (f"thresholds: τΔ={th.tau_delta:.4f} τS={th.tau_s:.4f} τσ={th.tau_sigma:.4f}" if th else
                f"fast mode: λ only, σ=1 without λ is a warning ({sum(r.decision.channel == 'sigma_only' for r in reports)})")
        print(f"\nPairs: {len(reports)}; need update: {updates}; {rule}")
        missing = undocumented(result)
        if missing:
            print(f"Undocumented new entities: {', '.join(missing)}")
    for err in result.skipped:
        print(f"WARNING: {err}", file=sys.stderr)
    return 1 if any(r.decision.d for r in reports) else 0

def cmd_check_docs(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    try:
        report = check_documentation(args.repo, args.base, args.head, args.staged, config)
        finish()
    except GitError as err:
        print(f"Git ERROR: {err}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"changed": report.changed, "issues": [i.to_dict() for i in report.issues]},
                         ensure_ascii=False, indent=2))
    else:
        for i in report.issues:
            print(f"{i.level.upper():<8} {i.path}:{i.line} {i.fragment_id} [{i.check}] {i.message}")
        print(f"\nChanged fragments: {len(report.changed)}; errors: {len(report.errors)}; "
              f"warnings: {len(report.warnings)}")
    return 1 if report.errors else 0

def cmd_index(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    encoder = make_encoder(config, root=args.repo)
    ws = open_workspace(args.repo, config)
    started = time.perf_counter()
    index, stats = open_index(args.repo, ws, encoder, config, log=print)
    finish()
    print(f"collection: {index.collection} ({index.path})")
    print(f"entries: {stats['entries']}; updated: {stats['updated']}; unchanged: {stats['unchanged']}; "
          f"removed: {stats['removed']}; time: {time.perf_counter() - started:.1f} s")
    index.close()
    return 0

def cmd_generator(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    client = make_client(config, args.role)
    messages = [{"role": "system", "content": "Reply with the single word OK."},
                {"role": "user", "content": "Connection test."}]
    try:
        completion = client.complete(messages)
    except GenerationError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    print(f"base url:  {client.base_url}")
    print(f"model:     {completion.model}; provider: {completion.provider or 'not reported'}")
    print(f"answer:    {completion.text.strip()[:80]}")
    print(f"tokens:    prompt {completion.prompt_tokens}, completion {completion.completion_tokens}; "
          f"cost: ${client.cost(completion):.6f}; time: {completion.seconds:.2f} s")
    return 0

STATUS_MARK = {"ok": "ok", "unresolved": "unres", "failed": "FAIL", "skipped_budget": "skip", "dry_run": "dry",
               "rejected": "rej", "manual": "manual"}

def cmd_propose(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    if args.no_context:
        config.setdefault("context", {})["enabled"] = False
    try:
        th = Thresholds.from_config(config)
    except NotCalibrated as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    encoder = make_encoder(config, root=args.repo)
    client = make_client(config)
    counter = make_counter(config)
    pr_text = Path(args.pr_file).read_text(encoding="utf-8") if args.pr_file else ""
    try:
        run = propose(args.repo, args.base, args.head, args.staged, config, encoder, th, client, counter,
                      dry_run=args.dry_run, pr_text=pr_text, log=print if args.verbose else None,
                      rejected=Rejected.for_repo(args.repo))
    except GitError as err:
        print(f"Git ERROR: {err}", file=sys.stderr)
        return 2
    meta = {"mode": "sync", "model": client.model, "base_url": client.base_url,
            "provider": client.settings.get("provider"), "temperature": client.temperature, "tokens": counter.label,
            "encoder": encoder.model_id, "context": config.get("context", {}).get("enabled", True),
            "base": args.base, "head": args.head}
    out = save_run(run, Path(args.repo) / ".docsync" / "proposals.json", meta)
    finish()
    print_run(run, args, out)
    return 1 if run.proposals else 0

def print_run(run, args: argparse.Namespace, out: Path) -> None:
    if args.json:
        print(json.dumps([p.to_dict() for p in run.proposals], ensure_ascii=False, indent=2))
    else:
        print(f"{'Status':<6} {'Fragment':<48} {'Channels':<20} {'State':<9} {'Try':>3} {'Tokens':>7} "
              f"{'Ctx':>5} {'Cost $':>9}")
        for p in run.proposals:
            tokens = p.prompt_tokens + p.completion_tokens
            state = "new" if p.create else (p.origin or "-")
            print(f"{STATUS_MARK[p.status]:<6} {p.fragment_id:<48} {','.join(p.channels):<20} {state:<9} "
                  f"{p.attempts:>3} {tokens:>7} {p.context_tokens:>5} {p.cost:>9.6f}")
            if args.verbose:
                for line in p.errors:
                    print(f"{'':<7}error: {line}")
                if p.errors and p.new_text is None and p.raw:
                    print("\n".join(f"{'':<7}> {ln}" for ln in p.raw.strip().splitlines()[:12]))
                for line in p.warnings:
                    print(f"{'':<7}warning: {line}")
                if p.new_text is not None:
                    print("\n".join(f"{'':<7}| {ln}" for ln in p.new_text.splitlines()))
                if p.fields is not None:
                    print(f"{'':<7}| {json.dumps(p.fields, ensure_ascii=False)}")
        if args.show_prompt and run.proposals and run.proposals[0].messages:
            print("\n--- prompt of the first proposal ---")
            for message in run.proposals[0].messages:
                print(f"[{message['role']}]\n{message['content']}\n")
        t = run.totals
        print(f"\nProposals: {t['proposals']} (ok {t['ok']}, unresolved {t['unresolved']}, failed {t['failed']}, "
              f"skipped {t['skipped_budget']}, rejected {t['rejected']}, manual {t['manual']}; "
              f"authored {t['authored']}); tokens: {t['prompt_tokens']} + {t['completion_tokens']}; "
              f"cost: ${t['cost']:.6f}; saved {out}")
        if run.undocumented:
            print(f"Undocumented new entities (drafts only with docsync init): {', '.join(run.undocumented)}")
        if run.proposals:
            print("Next: docsync apply (review with --dry-run), docsync reject FRAGMENT_ID")

def cmd_init(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    if args.no_context:
        config.setdefault("context", {})["enabled"] = False
    encoder = make_encoder(config, root=args.repo)
    client = make_client(config)
    counter = make_counter(config)
    run = initial(args.repo, config, encoder, client, counter, dry_run=args.dry_run, limit=args.limit,
                  only=args.only, log=print if args.verbose else None)
    meta = {"mode": "init", "model": client.model, "base_url": client.base_url, "tokens": counter.label,
            "encoder": encoder.model_id, "context": config.get("context", {}).get("enabled", True)}
    out = save_run(run, Path(args.repo) / ".docsync" / "proposals.json", meta)
    finish()
    print_run(run, args, out)
    return 1 if run.proposals else 0

def cmd_apply(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    path = Path(args.file or Path(args.repo) / ".docsync" / "proposals.json")
    if not path.is_file():
        print(f"ERROR: {path} not found; run docsync propose or docsync init first", file=sys.stderr)
        return 2
    data = load_run(path)
    if data.get("meta", {}).get("head"):
        print("ERROR: proposals were made for a commit (--head); apply them in that checkout or in CI", file=sys.stderr)
        return 2
    result = apply_proposals(args.repo, data["proposals"], config, only=args.only,
                             include_authored=args.include_authored, write=not args.dry_run)
    if args.dry_run or args.patch:
        patch = result.patch()
        if args.patch:
            Path(args.patch).write_text(patch, encoding="utf-8")
            print(f"patch saved to {args.patch}")
        else:
            print(patch, end="")
    for fragment_id in result.applied:
        print(f"{'would apply' if args.dry_run else 'applied':<12} {fragment_id}")
    for fragment_id, reason in result.skipped:
        print(f"{'skipped':<12} {fragment_id}: {reason}")
    if args.commit and not args.dry_run:
        sha = commit(args.repo, result, config)
        print(f"commit: {sha}" if sha else "nothing to commit")
    print(f"\nApplied: {len(result.applied)}; skipped: {len(result.skipped)}; files: {len(result.files)}")
    return 0

def cmd_reject(args: argparse.Namespace) -> int:
    path = Path(args.repo) / ".docsync" / "proposals.json"
    if not path.is_file():
        print(f"ERROR: {path} not found", file=sys.stderr)
        return 2
    proposals = load_run(path)["proposals"]
    chosen = proposals if args.all else [p for p in proposals if p["fragment_id"] in set(args.fragment)]
    if not chosen:
        print("ERROR: no such proposal; see docsync propose output", file=sys.stderr)
        return 2
    store = Rejected.for_repo(args.repo)
    for p in chosen:
        store.add(p.get("keys") or [])
        print(f"rejected {p['fragment_id']} (keys: {', '.join(p.get('keys') or [])})")
    store.save()
    print(f"\nRejected keys stored: {len(store.keys)} in {store.path}")
    return 0

def generator_available(config: dict) -> bool:
    generator = config["models"]["generator"]
    local = "localhost" in generator.get("base_url", "") or "127.0.0.1" in generator.get("base_url", "")
    return local or bool(os.environ.get(generator.get("api_key_env") or "OPENROUTER_API_KEY"))

def cmd_ci(args: argparse.Namespace) -> int:
    config = load_config(args.repo)
    ctx = detect(platform=args.platform, base=args.base, head=args.head)
    generate = not args.no_generate and generator_available(config)

    def make_models(full: bool):
        if args.fast and not full:
            return None, None, None, None
        encoder, th = models(config, args.repo)
        if not full:
            return encoder, th, None, None
        return encoder, th, make_client(config), make_counter(config)

    try:
        report, body, published = run_ci(args.repo, config, ctx, generate, make_models, publish=not args.no_publish,
                                         out=Path(args.repo) / ".docsync" / "report.md")
        finish()
    except (GitError, NotCalibrated) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    print(body)
    print(f"platform: {ctx.platform}; base {report.base[:10]} head {report.head[:10]}; fork: {ctx.fork}; "
          f"published: {published or 'no'}")
    errors = [i for i in report.docs if i["level"] == "error"]
    needs = [r for r in report.pairs if r.get("d") == 1]
    return 1 if args.strict and (errors or needs) else 0

def cmd_template(args: argparse.Namespace) -> int:
    text = TEMPLATES[args.name]
    if args.write:
        target = Path(args.repo) / TARGETS[args.name]
        if target.exists() and not args.force:
            print(f"ERROR: {target} exists; use --force to overwrite", file=sys.stderr)
            return 2
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        print(f"written {target}")
    else:
        print(text, end="")
    return 0

DESCRIPTION = ("docsync: consistency control and synchronization of source code and technical documentation.\n"
               "Help for a single command: docsync COMMAND --help")

EXAMPLES = """examples:
  docsync parse examples/scores.py
  docsync diff examples/changes/scores_v1.py examples/changes/scores_v2.py -v
  docsync changes --base HEAD
  docsync changes --base HEAD --staged
  docsync changes --base HEAD~1 --head HEAD
  docsync graph examples/project
  docsync graph examples/project --mermaid
  docsync dataset check
  docsync encoder
  docsync dataset features --split cal
  docsync calibrate --save
  docsync experiment status
  docsync experiment report
  docsync check --base HEAD -v
  docsync index
  docsync generator
  docsync propose --base HEAD --dry-run --show-prompt
  docsync propose --base HEAD~1 --head HEAD -v
  docsync apply --dry-run
  docsync apply
  docsync reject "readme:README.md#section"
  docsync check-docs --staged
  docsync check --staged --fast
  docsync init --limit 5 -v
  docsync ci --platform local --base HEAD~1
  docsync template pre-commit --write
"""

def utf8_streams() -> None:
    """Windows pipes (pre-commit, CI, `| Out-File`) default to cp1251, which has no Δ, σ, λ."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if hasattr(stream, "reconfigure") and encoding != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")

def fix_ca_bundle() -> None:
    for name in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        value = os.environ.get(name)
        if value and not os.path.isfile(value):
            try:
                import certifi
                os.environ[name] = certifi.where()
            except ImportError:
                os.environ.pop(name)

class CommandsHelp(argparse.RawDescriptionHelpFormatter):
    def __init__(self, prog: str):
        super().__init__(prog, max_help_position=18)
        self._action_max_length = 16

def main(argv: list[str] | None = None) -> int:
    utf8_streams()
    fix_ca_bundle()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    fmt = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(prog="docsync", description=DESCRIPTION, epilog=EXAMPLES,
                                     formatter_class=CommandsHelp)
    sub = parser.add_subparsers(dest="command", required=True, title="commands", metavar="COMMAND")

    p = sub.add_parser("parse", help="extract code entities from a file or directory",
                       description="Lists functions, classes and modules found by the parser.",
                       epilog="example:\n  docsync parse examples/scores.py --json", formatter_class=fmt)
    p.add_argument("path", help=".py file or directory")
    p.add_argument("--repo", default=".", help="repository root with .docsync.yaml (default: current directory)")
    p.add_argument("--json", action="store_true", help="all entity fields as JSON")
    p.set_defaults(func=cmd_parse)

    p = sub.add_parser("diff", help="compare two versions of a file",
                       description="Change events, change class and structural sign σ between two files.",
                       epilog="example:\n  docsync diff old.py new.py -v", formatter_class=fmt)
    p.add_argument("old", help="old version of the file")
    p.add_argument("new", help="new version of the file")
    p.add_argument("--repo", default=".", help="repository root with .docsync.yaml")
    p.add_argument("--json", action="store_true", help="output as JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="show all reasons for σ")
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("changes", help="entity changes between Git versions",
                       description="Same as diff, but the versions are taken from Git.",
                       epilog=("modes:\n"
                               "  --base HEAD                  last commit <-> files on disk\n"
                               "  --base HEAD --staged         last commit <-> git add (pre-commit)\n"
                               "  --base HEAD~1 --head HEAD    two commits (CI)"),
                       formatter_class=fmt)
    p.add_argument("--base", default="HEAD", help="old version: commit, branch or tag (default: HEAD)")
    p.add_argument("--head", default=None, help="new version; if omitted, files on disk are used")
    p.add_argument("--staged", action="store_true", help="new version is the staged changes (git add)")
    p.add_argument("--repo", default=".", help="Git repository root")
    p.add_argument("--json", action="store_true", help="output as JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="show all reasons for σ")
    p.set_defaults(func=cmd_changes)

    p = sub.add_parser("graph", help="build the code-documentation link graph",
                       description="Documentation fragments and documents / specifies / describes edges.",
                       epilog="examples:\n  docsync graph examples/project\n  docsync graph examples/project --mermaid",
                       formatter_class=fmt)
    p.add_argument("path", nargs="?", default=".", help="project root (default: current directory)")
    p.add_argument("--json", action="store_true", help="graph as JSON")
    p.add_argument("--mermaid", action="store_true", help="mermaid diagram code (for figures)")
    p.add_argument("--save", action="store_true", help="save the graph to .docsync/graph.json")
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("dataset", help="build and check the labeled dataset",
                       description="Dataset for calibration and the experiment (pairs and links).",
                       epilog=("actions:\n"
                               "  fetch    clone repositories listed in the spec and check out pinned commits\n"
                               "  mine     extract candidate pairs and links, write pairs.xlsx, links.xlsx, cards\n"
                               "  check    validate labels, count groups, compute kappa, export CSV\n"
                               "  second   make second.xlsx with hidden labels for the second annotator\n"
                               "  features compute σ, Δ, S, ΔS for labeled pairs and w for labeled links"),
                       formatter_class=fmt)
    p.add_argument("action", choices=["fetch", "mine", "check", "second", "features"], help="what to do")
    p.add_argument("--spec", default="data/dataset.yaml", help="dataset spec (default: data/dataset.yaml)")
    p.add_argument("--force", action="store_true", help="mine: overwrite existing pairs.xlsx")
    p.add_argument("--n", type=int, default=40, help="second: number of pairs (default: 40)")
    p.add_argument("--split", choices=["cal", "test", "all"], default="cal",
                   help="features: which split to compute (default: cal)")
    p.add_argument("--encoder", default=None, help="features: encoder name (default: from config)")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("encoder", help="check the encoder: versions, dimension, sample measures",
                       description="Loads the encoder from the config and computes Δ, S and ΔS on a sample.",
                       epilog="examples:\n  docsync encoder\n  docsync encoder --encoder hash", formatter_class=fmt)
    p.add_argument("--repo", default=".", help="repository root with .docsync.yaml")
    p.add_argument("--encoder", default=None, help="encoder name (default: from config)")
    p.set_defaults(func=cmd_encoder)

    p = sub.add_parser("calibrate", help="calibrate tau_link and Θ = (τΔ, τS, τσ) on the cal split",
                       description=("Step 1: tau_link by link F1. Step 2: Θ by mean F1 over cal repositories (2.22);"
                                    " prints all rule variants for the ablation."),
                       epilog=("requires:\n  docsync dataset check\n  docsync dataset features --split cal\n"
                               "examples:\n  docsync calibrate\n  docsync calibrate --save\n"
                               "  docsync calibrate --no-lexical"), formatter_class=fmt)
    p.add_argument("--spec", default="data/dataset.yaml", help="dataset spec (default: data/dataset.yaml)")
    p.add_argument("--encoder", default=None, help="encoder name (default: from config)")
    p.add_argument("--no-structural", action="store_true", help="ablation: without the structural channel")
    p.add_argument("--no-lexical", action="store_true", help="ablation: without the lexical channel")
    p.add_argument("--save", action="store_true", help="write thresholds to config/thresholds.yaml")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("experiment", help="experiment on the test split: baselines, generation, judge, report",
                       description=("Experiment of 2.2 on the test split with the frozen thresholds: B0-B3, the system "
                                    "and its ablations, generation with and without context, LLM judge, human check, "
                                    "bootstrap intervals, McNemar test, hypotheses H1-H3. Results are cached and the "
                                    "commands can be interrupted and repeated."),
                       epilog=("order:\n  docsync experiment status\n  docsync experiment b3\n"
                               "  docsync experiment generate --variant both\n  docsync experiment judge\n"
                               "  docsync experiment human\n  docsync experiment report\n"
                               "examples:\n  docsync experiment generate --limit 5      (try a few first)\n"
                               "  docsync experiment generate --repo httpx"), formatter_class=fmt)
    p.add_argument("action", choices=["status", "b3", "generate", "judge", "repair", "human", "report"],
                   help="what to do")
    p.add_argument("--spec", default="data/dataset.yaml", help="dataset spec (default: data/dataset.yaml)")
    p.add_argument("--limit", type=int, default=None, help="at most this many new model calls")
    p.add_argument("--variant", choices=["ctx", "noctx", "both"], default="both",
                   help="generate: with context, without context (positive fragments only) or both")
    p.add_argument("--repo", default=None, help="generate: only this repository")
    p.add_argument("--no-figures", action="store_true", help="report: do not draw the figures")
    p.add_argument("--no-bert", action="store_true", help="report: skip BERTScore (no model download)")
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("check", help="decide which documentation fragments need an update (algorithm 2.1)",
                       description="Changes between Git versions, links of the base version, decision rule (2.21).",
                       epilog=("modes:\n"
                               "  --base HEAD                  last commit <-> files on disk\n"
                               "  --base HEAD --staged         last commit <-> git add (pre-commit)\n"
                               "  --base HEAD~1 --head HEAD    two commits (CI)\n"
                               "exit code: 0 no updates, 1 updates needed, 2 error"),
                       formatter_class=fmt)
    p.add_argument("--base", default="HEAD", help="old version (default: HEAD)")
    p.add_argument("--head", default=None, help="new version; if omitted, files on disk are used")
    p.add_argument("--staged", action="store_true", help="new version is the staged changes (git add)")
    p.add_argument("--repo", default=".", help="Git repository root")
    p.add_argument("--fast", action="store_true", help="λ and σ only, without loading the encoder (pre-commit); σ=1 without λ is a warning")
    p.add_argument("--json", action="store_true", help="output as JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="explain every decision")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("check-docs", help="check changed documentation fragments against the code (UC2)",
                       description=("Direction documentation -> code (2.5.2, table 2.17): symbols, parameters, "
                                    "return type, API operation, README mentions. Code is never changed."),
                       epilog=("examples:\n  docsync check-docs --staged          (pre-commit)\n"
                               "  docsync check-docs --base HEAD~1 --head HEAD\n"
                               "exit code: 0 no errors, 1 errors found (warnings do not fail), 2 error"),
                       formatter_class=fmt)
    p.add_argument("--base", default="HEAD", help="old version (default: HEAD)")
    p.add_argument("--head", default=None, help="new version; if omitted, files on disk are used")
    p.add_argument("--staged", action="store_true", help="new version is the staged changes (git add)")
    p.add_argument("--repo", default=".", help="Git repository root")
    p.add_argument("--json", action="store_true", help="output as JSON")
    p.set_defaults(func=cmd_check_docs)

    p = sub.add_parser("index", help="build or update the context index (Qdrant, local mode)",
                       description="Indexes code blocks, documentation fragments and commits; only changed entries are re-encoded.",
                       epilog="example:\n  docsync index --repo .", formatter_class=fmt)
    p.add_argument("--repo", default=".", help="repository root")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("generator", help="check the connection to the generator or the judge",
                       description="Sends a one-word request and prints model, provider, tokens, cost and time.",
                       epilog="examples:\n  docsync generator\n  docsync generator --role judge", formatter_class=fmt)
    p.add_argument("--repo", default=".", help="repository root with .docsync.yaml")
    p.add_argument("--role", choices=["generator", "judge"], default="generator", help="which model to test")
    p.set_defaults(func=cmd_generator)

    p = sub.add_parser("propose", help="generate update proposals for fragments with d = 1",
                       description=("Algorithm 2.1 for every pair, grouping by fragment, ordering, context selection "
                                    "within the token budget, generation and verification with up to r_max retries."),
                       epilog=("examples:\n  docsync propose --base HEAD --dry-run --show-prompt\n"
                               "  docsync propose --base HEAD~1 --head HEAD -v\n"
                               "  docsync propose --base HEAD --no-context    (ablation without RAG)\n"
                               "exit code: 0 nothing to update, 1 proposals made, 2 error"),
                       formatter_class=fmt)
    p.add_argument("--base", default="HEAD", help="old version (default: HEAD)")
    p.add_argument("--head", default=None, help="new version; if omitted, files on disk are used")
    p.add_argument("--staged", action="store_true", help="new version is the staged changes (git add)")
    p.add_argument("--repo", default=".", help="Git repository root")
    p.add_argument("--pr-file", default=None, help="file with the pull request description (context priority 4)")
    p.add_argument("--no-context", action="store_true", help="ablation: generate without retrieved context")
    p.add_argument("--dry-run", action="store_true", help="build prompts without calling the model")
    p.add_argument("--show-prompt", action="store_true", help="print the prompt of the first proposal")
    p.add_argument("--json", action="store_true", help="output as JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="show texts, errors and warnings")
    p.set_defaults(func=cmd_propose)

    p = sub.add_parser("apply", help="apply proposals from .docsync/proposals.json to the files",
                       description=("Update module (2.5.3): ok proposals of generated fragments are applied together; "
                                    "authored and unresolved ones only when listed with --only."),
                       epilog=("examples:\n  docsync apply --dry-run\n  docsync apply\n"
                               "  docsync apply --only \"docstring:shop.scores.is_passed\"\n"
                               "  docsync apply --commit        (commit with the Co-authored-by trailer)"),
                       formatter_class=fmt)
    p.add_argument("--repo", default=".", help="repository root")
    p.add_argument("--file", default=None, help="proposals file (default: .docsync/proposals.json)")
    p.add_argument("--only", nargs="+", default=None, metavar="FRAGMENT_ID", help="apply only these fragments")
    p.add_argument("--include-authored", action="store_true", help="also apply proposals for authored fragments")
    p.add_argument("--dry-run", action="store_true", help="print the patch without writing files")
    p.add_argument("--patch", default=None, help="save the patch to this file")
    p.add_argument("--commit", action="store_true", help="commit the applied changes")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("reject", help="reject proposals so that they are not repeated",
                       description="Stores the keys of the proposals (hashes of e_new and of the fragment text).",
                       epilog="examples:\n  docsync reject \"readme:README.md#section\"\n  docsync reject --all",
                       formatter_class=fmt)
    p.add_argument("fragment", nargs="*", help="fragment ids from the last propose run")
    p.add_argument("--all", action="store_true", help="reject all proposals of the last run")
    p.add_argument("--repo", default=".", help="repository root")
    p.set_defaults(func=cmd_reject)

    p = sub.add_parser("init", help="draft docstrings for entities without documentation (UC3)",
                       description="Initial generation (FR4.3): public functions and classes without a docstring.",
                       epilog=("examples:\n  docsync init --dry-run --limit 3\n  docsync init --limit 5 -v\n"
                               "  docsync init --only shop.scores.median"), formatter_class=fmt)
    p.add_argument("--repo", default=".", help="repository root")
    p.add_argument("--limit", type=int, default=None, help="at most this many drafts")
    p.add_argument("--only", nargs="+", default=None, help="entities or files to document")

    p.add_argument("--no-context", action="store_true", help="generate without retrieved context")
    p.add_argument("--dry-run", action="store_true", help="build prompts without calling the model")
    p.add_argument("--json", action="store_true", help="output as JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="show texts, errors and warnings")
    p.set_defaults(func=cmd_init, show_prompt=False)

    p = sub.add_parser("ci", help="run docsync in CI: checks, proposals, publication in the pull request",
                       description=("Algorithm 2.2 in CI (table 2.12): UC2 checks, UC1 proposals, suggestions on "
                                    "changed lines, a report comment with patches; forks get the check-only mode."),
                       epilog=("examples:\n  docsync ci                              (GitHub Actions / GitLab CI)\n"
                               "  docsync ci --platform local --base HEAD~1   (try it locally)\n"
                               "exit code: 0 by default (does not block review, NFR5.1); with --strict 1 if "
                               "updates or errors"), formatter_class=fmt)
    p.add_argument("--repo", default=".", help="repository root")
    p.add_argument("--platform", choices=["auto", "github", "gitlab", "local"], default="auto",
                   help="CI platform (default: detected from the environment)")
    p.add_argument("--base", default=None, help="override the base commit")
    p.add_argument("--head", default=None, help="override the head commit")
    p.add_argument("--no-generate", action="store_true", help="check only, without the language model")
    p.add_argument("--fast", action="store_true", help="with --no-generate: λ and σ only, without the encoder")
    p.add_argument("--no-publish", action="store_true", help="do not post comments, only print the report")
    p.add_argument("--strict", action="store_true", help="fail the job if updates or errors are found")
    p.set_defaults(func=cmd_ci)

    p = sub.add_parser("template", help="print or write integration templates",
                       description="Templates for pre-commit, GitHub Actions and GitLab CI (table 2.12).",
                       epilog="examples:\n  docsync template github\n  docsync template pre-commit --write",
                       formatter_class=fmt)
    p.add_argument("name", choices=sorted(TEMPLATES), help="which template")
    p.add_argument("--repo", default=".", help="repository root for --write")
    p.add_argument("--write", action="store_true", help="write the file to its usual place")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")
    p.set_defaults(func=cmd_template)

    args = parser.parse_args(argv)
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())