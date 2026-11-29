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
    out += ["", "Ablations: F1 difference (full system - ablation), 95% interval (exploratory, no hypothesis):"]
    out += [f"- {k}: {_ci(v)}{' (significant)' if v[0] > 0 or v[1] < 0 else ' (not significant)'}"
            for k, v in h1["ablation_diff"].items()]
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
    hb = r.get("hr_baseline")
    if hb:
        out += ["", f"HR baseline on the same {hb['n']} positive fragments with a reference (symbols of the code "
                    "after the commit):", "", "| Text | HR | fragments with symbols |", "|---|---|---|"]
        out += [f"| {name} | {_f(row['HR'])} | {row['n']} |" for name, row in hb["rows"].items()]
        out += ["", "Most frequent names that HR counts as unknown in the generated texts: "
                + ", ".join(f"`{n}` ({c})" for n, c in hb["unknown"])]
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
    labels = ["B0", "B1", "B2", "B3", "Система"]
    compared, short = ["B1", "B2", "B3", SYSTEM], ["B1", "B2", "B3", "Система"]
    ablation = dict(zip(ABLATIONS, ["без структурної", "без лексичної", "без AST-diff"]))
    saved = []

    def save(fig, name):
        path = folder / name
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        saved.append(path)

    def tidy(ax):
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    t = r["H1"]["table"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = range(len(names))
    for offset, metric in ((-0.25, "P"), (0, "R"), (0.25, "F1")):
        bars = ax.bar([i + offset for i in x], [t[k][metric] for k in names], width=0.25, label=metric)
        if metric == "F1":
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)

    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Значення (більше - краще)")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    tidy(ax)
    save(fig, "detection.png")

    g = r["H1"]["groups"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
    panels = ((left, ("(a)", "(c)"), "Повнота (більше - краще)",
               {"(a)": "(а) зміна сигнатури", "(c)": "(в) зміна поведінки"}),
              (right, ("(b)", "(d)"), "FPR (менше - краще)",
               {"(b)": "(б) сигнатура без потреби", "(d)": "(г) інші зміни"}))
    for ax, pair, title, legend in panels:
        for j, group in enumerate(pair):
            cells = [g[k][group] or {} for k in compared]
            bars = ax.bar([i + (j - 0.5) * 0.38 for i in range(len(compared))],
                          [c.get("value") or 0 for c in cells], width=0.38, label=legend[group])
            ax.bar_label(bars, labels=[f"{c.get('hits', 0)}/{c.get('n', 0)}" for c in cells], fontsize=6, padding=1,
                         rotation=90)
        ax.set_xticks(range(len(compared)), short)
        ax.set_ylabel(title)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
        tidy(ax)
    save(fig, "groups.png")

    e = r["H2"]["table"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.4))
    bars = left.bar(short, [e[k]["W"] for k in compared])
    left.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)

    left.set_ylabel("W на 100 сутностей (менше - краще)")
    bars = right.bar(short, [e[k]["cost"] for k in compared])
    right.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    right.set_ylabel("C, $ (менше - краще)")
    for a in (left, right):
        a.margins(y=0.12)
        tidy(a)
    save(fig, "efficiency.png")

    a = r["H3"]["A"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(labels, [a[k] for k in names])
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("A (більше - краще)")
    tidy(ax)
    save(fig, "actuality.png")

    h1 = r["H1"]
    rows = [(k, f"проти {k}", h1["f1_diff"][k]) for k in ("B1", "B2", "B3")]
    rows += [(k, f"проти «{ablation[k]}»", h1["ablation_diff"][k]) for k in ABLATIONS if k in h1.get("ablation_diff", {})]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (k, label, (low, high)) in enumerate(reversed(rows)):
        point = t[SYSTEM]["F1"] - t[k]["F1"]
        color = "tab:blue" if k in ("B1", "B2", "B3") else "tab:orange"
        ax.plot([low, high], [i, i], color=color, linewidth=2)
        ax.plot([point], [i], "o", color=color)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(rows)), [label for _, label, _ in reversed(rows)], fontsize=8)
    ax.set_xlabel("F1 системи проти підходів (праворуч від нуля система краща)")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "f1_diff.png")


    fig, ax = plt.subplots(figsize=(6, 4.4))
    grid = [i / 1000 for i in range(1, 1001)]
    for f in (0.2, 0.4, 0.6):
        points = [(p, f * p / (2 * p - f)) for p in grid if 2 * p > f and f * p / (2 * p - f) <= 1]
        ax.plot([q[1] for q in points], [q[0] for q in points], color="grey", linewidth=0.6, linestyle="--")
        ax.annotate(f"F1 = {f}", (1.0, f / (2 - f)), fontsize=7, color="grey", ha="right", va="bottom")
    marks = [(k, lab, "tab:blue") for k, lab in zip(names[1:], labels[1:])]
    marks += [(k, ablation[k], "tab:orange") for k in ABLATIONS]
    for k, lab, color in marks:
        ax.plot(t[k]["R"], t[k]["P"], "o", color=color)
        ax.annotate(lab, (t[k]["R"], t[k]["P"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("R, повнота")
    ax.set_ylabel("P, точність")
    ax.grid(alpha=0.3)
    save(fig, "precision_recall.png")

    kinds = {kind: row for kind, row in h1.get("kinds", {}).items() if row[SYSTEM]["TP"] + row[SYSTEM]["FN"] > 0}
    if kinds:
        titles = {"docstring": "докстрінги", "readme_section": "розділи README", "api_endpoint": "опис API"}
        fig, ax = plt.subplots(figsize=(7, 3.4))
        width = 0.8 / len(compared)
        for j, k in enumerate(compared):
            bars = ax.bar([i + (j - (len(compared) - 1) / 2) * width for i in range(len(kinds))],
                          [row[k]["F1"] for row in kinds.values()], width=width, label=short[j])
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        ax.set_xticks(range(len(kinds)), [f"{titles.get(kind, kind)} ({row[SYSTEM]['n']} пар)"
                                          for kind, row in kinds.items()])
        ax.set_ylabel("F1 (більше - краще)")
        ax.set_ylim(0, max(row[k]["F1"] for row in kinds.values() for k in compared) * 1.3 + 0.01)

        ax.legend(ncol=4, fontsize=8)
        tidy(ax)
        save(fig, "kinds.png")

    hb = r.get("hr_baseline")
    if hb:
        titles = ["Текст розробника\nпісля коміту", "Текст розробника\nдо коміту", "Згенерований\nз контекстом",
                  "Згенерований\nбез контексту"]
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        values = [row["HR"] or 0 for row in hb["rows"].values()]
        bars = ax.bar(titles, values, color=["tab:grey", "tab:grey", "tab:blue", "tab:blue"])
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.set_ylabel("HR (менше - краще)")
        ax.margins(y=0.15)
        ax.tick_params(axis="x", labelsize=8)
        tidy(ax)
        save(fig, "hr_baseline.png")

    e_cost = r["H2"]["table"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for k, lab in zip(compared, short):
        ax.plot(e_cost[k]["cost"], t[k]["F1"], "o", color="tab:orange" if k == SYSTEM else "tab:blue")
        ax.annotate(lab, (e_cost[k]["cost"], t[k]["F1"]), fontsize=8, xytext=(5, 3), textcoords="offset points")
    ax.set_xlabel("C, $ (менше - краще)")
    ax.set_ylabel("F1 (більше - краще)")
    ax.set_xlim(0, max(e_cost[k]["cost"] for k in compared) * 1.2)
    ax.set_ylim(0, max(t[k]["F1"] for k in compared) * 1.25)
    ax.grid(alpha=0.3)
    save(fig, "cost_f1.png")

    plots = r.get("plots")
    if not plots:
        return saved
    repos = plots["repos"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    width = 0.8 / len(compared)
    for j, k in enumerate(compared):
        bars = ax.bar([i + (j - (len(compared) - 1) / 2) * width for i in range(len(repos))],
                      [row[k] for row in repos.values()], width=width, label=short[j])
        ax.bar_label(bars, fmt="%.2f", fontsize=6, padding=2)
    ax.set_xticks(range(len(repos)), [f"{name}\n{row['positives']} з {row['n']}" for name, row in repos.items()],
                  fontsize=8)
    ax.set_ylabel("F1 (більше - краще)")
    ax.set_ylim(0, max(row[k] for row in repos.values() for k in compared) * 1.3 + 0.01)
    ax.legend(ncol=4, fontsize=8)
    tidy(ax)
    save(fig, "repos.png")


    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, split, name in zip(axes, ("cal", "test"), ("Калібрувальна", "Тестова")):
        (tp, fn), (fp, tn) = plots["confusion"][split]
        ax.imshow([[tp, fn], [fp, tn]], cmap="Blues")
        for (i, j), v in {(0, 0): tp, (0, 1): fn, (1, 0): fp, (1, 1): tn}.items():
            ax.text(j, i, str(v), ha="center", va="center", fontsize=11,
                    color="white" if v > max(tp, fn, fp, tn) / 2 else "black")
        ax.set_xticks([0, 1], ["d = 1", "d = 0"])
        ax.set_yticks([0, 1], ["ℓ = 1", "ℓ = 0"])
        ax.set_xlabel(f"Рішення системи ({name})")
    axes[0].set_ylabel("Мітка")
    save(fig, "confusion.png")

    th = plots["thresholds"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, split, name in zip(axes, ("cal", "test"), ("Калібрувальна", "Тестова")):
        pts = plots[split]
        rows = [i for i in range(len(pts["label"])) if not pts["unchanged"][i]]
        styles = ((lambda i: pts["label"][i] == 0, "tab:grey", ".", "ℓ = 0"),
                  (lambda i: pts["label"][i] == 1 and pts["group"][i] != "(c)", "tab:red", "o", "ℓ = 1"),
                  (lambda i: pts["label"][i] == 1 and pts["group"][i] == "(c)", "tab:purple", "^", "ℓ = 1, група (в)"))
        for test_of, color, marker, label in styles:
            chosen = [i for i in rows if test_of(i)]
            ax.scatter([pts["delta"][i] for i in chosen], [pts["delta_s"][i] for i in chosen], s=12 if marker != "." else 6,
                       c=color, marker=marker, label=label, alpha=0.8 if marker != "." else 0.4)
        ax.axvline(th["tau_delta"], color="black", linewidth=0.8, linestyle="--")
        ax.axhline(th["tau_s"], color="black", linewidth=0.8, linestyle="--")
        ax.axhline(th["tau_sigma"], color="black", linewidth=0.8, linestyle=":")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_xlabel(f"Δ ({name})")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("ΔS")
    axes[1].legend(fontsize=7, loc="lower right")
    save(fig, "measures.png")

    sf = plots["surface"]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    image = ax.imshow(sf["f1"], origin="lower", aspect="auto", cmap="viridis",
                      extent=(sf["tau_delta"][0], sf["tau_delta"][-1], sf["tau_s"][0], sf["tau_s"][-1]))
    fig.colorbar(image, ax=ax, label="F1 на калібрувальній вибірці")
    ax.plot(th["tau_delta"], th["tau_s"], "x", color="red", markersize=9, markeredgewidth=2)
    ax.set_xlabel("τΔ")
    ax.set_ylabel("τS")
    save(fig, "surface.png")

    sv = plots.get("sensitivity")
    if sv:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(sv["factor"], sv["cal"], "o-", markersize=3, label="калібрувальна")
        ax.plot(sv["factor"], sv["test"], "s-", markersize=3, label="тестова")
        ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Множник порогів τΔ, τS, τσ (1 - відкалібровані)")
        ax.set_ylabel("F1 системи (більше - краще)")
        ax.set_ylim(0, max(sv["cal"] + sv["test"]) * 1.2 + 0.01)
        ax.legend(fontsize=8)
        tidy(ax)
        save(fig, "sensitivity.png")

    jc = r.get("judge_check") or {}
    if jc.get("points"):
        from collections import Counter
        titles = {"correspondence": "Відповідність", "completeness": "Повнота", "clarity": "Зрозумілість"}
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharey=True)
        for ax, (criterion, points) in zip(axes, jc["points"].items()):
            counts = Counter((h, j) for h, j in points)
            ax.scatter([h for h, _ in counts], [j for _, j in counts], s=[30 * n for n in counts.values()], alpha=0.6)
            for (h, j), n in counts.items():
                ax.annotate(str(n), (h, j), ha="center", va="center", fontsize=7)
            ax.plot([1, 5], [1, 5], color="grey", linewidth=0.8, linestyle="--")
            ax.set_xlim(0.5, 5.5)
            ax.set_ylim(0.5, 5.5)
            ax.set_xticks(range(1, 6))
            ax.set_yticks(range(1, 6))
            ax.set_xlabel(f"Людина: {titles.get(criterion, criterion)}")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Суддя")
        save(fig, "judge_human.png")

    return saved