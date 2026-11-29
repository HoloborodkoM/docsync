from __future__ import annotations

from pathlib import Path

from .data import GROUPS
from .decide import ABLATIONS, APPROACHES, SYSTEM
from .judge import CRITERIA

NAMES = {"B0": "B0 never update", "B1": "B1 signature changed", "B2": "B2 regenerate on any change",
         "B3": "B3 LLM on raw diff", SYSTEM: "system (λ, Δ, ΔS, σ)"}

def _f(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and value != value:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)

def _ci(pair) -> str:
    return f"[{_f(pair[0])}; {_f(pair[1])}]"

def _mark(ok: bool) -> str:
    return "yes" if ok else "no"

def markdown(r: dict, meta: dict) -> str:
    h1, h2, h3, tq = r["H1"], r["H2"], r["H3"], r["text"]
    out = ["# Experiment on the test split", "",
           f"Date: {meta['date']}. Encoder: {meta['encoder']}. Generator: {meta['generator']}. Judge: {meta['judge']}.",
           f"Pairs: {r['pairs']}; fragments: {r['fragments']}; positives: {h1['positives']}; "
           f"B3 answers: {r['b3_answered']}; bootstrap B = {meta['boot']}, seed {meta['seed']}, δ = {meta['delta']}.", "",
           "## Detection of the need for an update (H1)", "",
           "| Approach | P | R | F1 | FPR | TP | FP | FN | TN |", "|---|---|---|---|---|---|---|---|---|"]

    for k in (*APPROACHES, *ABLATIONS):
        s = h1["table"][k]
        out.append(f"| {NAMES.get(k, 'ablation: ' + k)} | {_f(s['P'])} | {_f(s['R'])} | {_f(s['F1'])} | {_f(s['FPR'])} "
                   f"| {s['TP']} | {s['FP']} | {s['FN']} | {s['TN']} |")
    out += ["", "| Approach | " + " | ".join(f"{g} {'recall' if g in ('(a)', '(c)') else 'FPR'}" for g in GROUPS) + " |",
            "|---|" + "---|" * len(GROUPS)]
    for k, groups in h1["groups"].items():
        cells = [f"{_f(g['value'])} ({g['hits']}/{g['n']})" if g else "-" for g in (groups[x] for x in GROUPS)]
        out.append(f"| {NAMES.get(k, 'ablation: ' + k)} | " + " | ".join(cells) + " |")
    out += ["", "| Kind of documentation | Pairs | " + " | ".join(f"F1 {k}" for k in ("B1", "B2", "B3", "system")) + " |",
            "|---|---|---|---|---|---|"]
    for kind, row in h1["kinds"].items():
        out.append(f"| {kind} | {row[SYSTEM]['n']} | "
                   + " | ".join(_f(row[k]["F1"]) for k in ("B1", "B2", "B3", SYSTEM)) + " |")
    out += ["", f"Intervals of the F1 difference (system - k), level {h1['level'] * 100:.2f}%:"]
    out += [f"- {k}: {_ci(v)}" for k, v in h1["f1_diff"].items()]
    out += ["", "McNemar test, system against B1 (exact, two-sided):"]
    out += [f"- group {g}: only the system correct {m['a_only']}, only B1 correct {m['b_only']}, p = {_f(m['p'], 4)}"
            for g, m in h1["mcnemar"].items()]
    out += _checks(h1)
    out += ["", "## Review load and resources (H2)", "",
            f"Changed entities with documentation N_ch = {h2['units']}; fragments: {h2['fragments']}. "
            "Embedding cost is 0: the encoder runs locally.", "",
            "| Approach | Proposals | W | Tokens | Cost, $ | Time, s |", "|---|---|---|---|---|---|"]
    for k, row in h2["table"].items():
        miss = f" ({row['missing_generations']} not generated)" if row["missing_generations"] else ""
        out.append(f"| {NAMES[k]} | {row['proposals']}{miss} | {_f(row['W'], 1)} | {row['tokens']} | "
                   f"{_f(row['cost'], 4)} | {_f(row['seconds'], 0)} |")
    out += ["", f"Relative reduction θ (2.13), level {h2['level'] * 100:.2f}%:"]
    out += [f"- {name}: θ = {_f(v['theta'], 1)}%, interval {_ci(v['interval'])}" for name, v in h2["reductions"].items()]
    out += _checks(h2)
    out += ["", "## Actuality of the documentation (H3)", "",
            f"Generated text counts as consistent when the verifier accepts it"
            f"{' and the judge gives correspondence 4-5' if h3['judge_used'] else ' (the judge is not used: its agreement with the human check is not established)'}.",
            "", "| Approach | A |", "|---|---|"]
    out += [f"| {NAMES[k]} | {_f(v)} |" for k, v in h3["A"].items()]
    out += ["", f"Intervals of the A difference (system - k), level {h3['level'] * 100:.2f}%:"]

    out += [f"- {k}: {_ci(v)}" for k, v in h3["diff"].items()]
    out += _checks(h3)
    out += ["", "## Quality of the generated text", "",
            f"Positive fragments generated in both configurations: {tq['positives']}; with a reference text "
            f"(BERTScore, BLEU, ROUGE-L): {tq['references']}.", "",
            "| Configuration | BERTScore F | BLEU | ROUGE-L | " + " | ".join(f"judge {c}" for c in CRITERIA)
            + " | verifier ok | PA | HR |", "|---|" + "---|" * (8 + len(CRITERIA) - 2)]
    for name in ("with context", "without context (no RAG)"):
        row = tq[name]
        out.append(f"| {name} | {_f(row['BERTScore F'])} | {_f(row['BLEU'])} | {_f(row['ROUGE-L'])} | "
                   + " | ".join(_f(row[f'judge {c}'], 2) for c in CRITERIA)
                   + f" | {_f(row['ok share'])} | {_f(row['PA'])} | {_f(row['HR'])} |")
    out += ["", "| Approach | PA | HR |", "|---|---|---|"]
    out += [f"| {NAMES[k]} | {_f(v['PA'])} | {_f(v['HR'])} |" for k, v in tq["by approach"].items()]
    jc = r.get("judge_check")
    out += ["", "## Agreement of the judge with the human check", ""]
    if jc:
        excluded = jc.get("excluded", 0)
        note = f" ({excluded} excluded: their text was regenerated after grading)" if excluded else ""
        out += [f"Graded items: {jc['n']}{note}.", "", "| Criterion | Spearman | κ (4-5 acceptable) |", "|---|---|---|"]
        out += [f"| {c} | {_f(jc[c]['spearman'])} | {_f(jc[c]['kappa'])} |" for c in (*CRITERIA, "mean")]
        out += ["", f"The judge is {'reliable (κ > 0.6)' if jc['reliable'] else 'not reliable: its grades are reference only'}."]
    else:
        out.append("Not done: run docsync experiment human, grade the sheet, then run docsync experiment report again.")
    return "\n".join(out) + "\n"

def _checks(h: dict) -> list[str]:
    lines = ["", "Criterion:"]
    lines += [f"- {name}: {_mark(ok)}" for name, ok in h["checks"].items()]
    lines.append(f"- verdict: **{h['verdict']}**")
    return lines

def figures(r: dict, folder: Path) -> list[Path]:
    try:

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise SystemExit('matplotlib is not installed; run pip install -e ".[experiment]"') from err
    folder.mkdir(parents=True, exist_ok=True)
    names = ["B0", "B1", "B2", "B3", SYSTEM]
    labels = ["B0", "B1", "B2", "B3", "система"]
    cyrillic = {"(a)": "(а)", "(b)": "(б)", "(c)": "(в)", "(d)": "(г)"}
    saved = []

    def save(fig, name):
        path = folder / name
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        saved.append(path)

    t = r["H1"]["table"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = range(len(names))
    for offset, metric in ((-0.25, "P"), (0, "R"), (0.25, "F1")):
        ax.bar([i + offset for i in x], [t[k][metric] for k in names], width=0.25, label=metric)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("значення")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "detection.png")
    g = r["H1"]["groups"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    compared = ["B1", "B2", "B3", SYSTEM]

    for j, group in enumerate(GROUPS):
        values = [(g[k][group] or {}).get("value") or 0 for k in compared]
        ax.bar([i + (j - 1.5) * 0.2 for i in range(len(compared))], values, width=0.2,
               label=f"{cyrillic[group]} {'повнота' if group in ('(a)', '(c)') else 'FPR'}")
    ax.set_xticks(range(len(compared)), ["B1", "B2", "B3", "система"])
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "groups.png")
    e = r["H2"]["table"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.4))
    left.bar(["B1", "B2", "B3", "система"], [e[k]["W"] for k in compared])
    left.set_ylabel("W, пропозицій на 100 сутностей")
    right.bar(["B1", "B2", "B3", "система"], [e[k]["cost"] for k in compared])
    right.set_ylabel("C, $")
    for a in (left, right):
        a.grid(axis="y", alpha=0.3)
    save(fig, "efficiency.png")
    a = r["H3"]["A"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(labels, [a[k] for k in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("A, актуальність")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "actuality.png")
    return saved