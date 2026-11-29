# Experiment on the test split

Date: 2026-11-29. Encoder: Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3. Generator: qwen/qwen3-coder-30b-a3b-instruct. Judge: openai/gpt-oss-20b.
Pairs: 1045; fragments: 1020; positives: 60; B3 answers: 1045; bootstrap B = 10000, seed 42, δ = 0.05.

## Detection of the need for an update (H1)

| Approach | P | R | F1 | FPR | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|
| B0 never update | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 60 | 985 |
| B1 signature changed | 0.099 | 0.800 | 0.176 | 0.443 | 48 | 436 | 12 | 549 |
| B2 regenerate on any change | 0.057 | 1.000 | 0.109 | 1.000 | 60 | 985 | 0 | 0 |
| B3 LLM on raw diff | 0.136 | 0.950 | 0.238 | 0.366 | 57 | 361 | 3 | 624 |
| system (λ, Δ, ΔS, σ) | 0.290 | 0.600 | 0.391 | 0.089 | 36 | 88 | 24 | 897 |
| ablation: without structural sign | 0.351 | 0.567 | 0.433 | 0.064 | 34 | 63 | 26 | 922 |
| ablation: without lexical sign | 0.214 | 0.300 | 0.250 | 0.067 | 18 | 66 | 42 | 919 |
| ablation: without AST-diff | 0.333 | 0.600 | 0.429 | 0.073 | 36 | 72 | 24 | 913 |

| Approach | (a) recall | (b) FPR | (c) recall | (d) FPR |
|---|---|---|---|---|
| B1 signature changed | 1.000 (48/48) | 1.000 (427/427) | 0.000 (0/12) | 0.016 (9/558) |
| B2 regenerate on any change | 1.000 (48/48) | 1.000 (427/427) | 1.000 (12/12) | 1.000 (558/558) |
| B3 LLM on raw diff | 0.958 (46/48) | 0.452 (193/427) | 0.917 (11/12) | 0.301 (168/558) |
| system (λ, Δ, ΔS, σ) | 0.708 (34/48) | 0.138 (59/427) | 0.167 (2/12) | 0.052 (29/558) |
| ablation: without structural sign | 0.688 (33/48) | 0.112 (48/427) | 0.083 (1/12) | 0.027 (15/558) |
| ablation: without lexical sign | 0.333 (16/48) | 0.080 (34/427) | 0.167 (2/12) | 0.057 (32/558) |
| ablation: without AST-diff | 0.708 (34/48) | 0.117 (50/427) | 0.167 (2/12) | 0.039 (22/558) |

| Kind of documentation | Pairs | F1 B1 | F1 B2 | F1 B3 | F1 system |
|---|---|---|---|---|---|
| api_endpoint | 11 | 0.000 | 0.000 | 0.000 | 0.000 |
| docstring | 680 | 0.175 | 0.103 | 0.196 | 0.495 |
| readme_section | 354 | 0.182 | 0.122 | 0.362 | 0.268 |

Intervals of the F1 difference (system - k), level 99.00%:
- B1: [0.122; 0.305]
- B2: [0.176; 0.383]
- B3: [0.048; 0.253]

Ablations: F1 difference (full system - ablation), 95% interval (exploratory, no hypothesis):
- without structural sign: [-0.076; -0.004] (significant)
- without lexical sign: [0.056; 0.228] (significant)
- without AST-diff: [-0.074; -0.002] (significant)

McNemar test, system against B1 (exact, two-sided):
- group (b): only the system correct 368, only B1 correct 0, p = 0.0000
- group (c): only the system correct 2, only B1 correct 0, p = 0.5000

Criterion:
- F1 system - B1 lower bound > 0: yes
- F1 system - B2 lower bound > 0: yes
- F1 system - B3 lower bound > 0: yes
- recall (c) system > B1: yes
- FPR (b) system < B1: yes
- verdict: **confirmed**

## Review load and resources (H2)

Changed entities with documentation N_ch = 846; fragments: 1020. Embedding cost is 0: the encoder runs locally.

| Approach | Proposals | W | Tokens | Cost, $ | Time, s |
|---|---|---|---|---|---|
| B1 signature changed | 470 | 55.6 | 1402371 | 0.1166 | 2345 |
| B2 regenerate on any change | 1020 | 120.6 | 3195413 | 0.2613 | 4998 |
| B3 LLM on raw diff | 405 | 47.9 | 1493102 | 0.1185 | 2527 |
| system (λ, Δ, ΔS, σ) | 119 | 14.1 | 496727 | 0.0428 | 1021 |

Relative reduction θ (2.13), level 98.75%:
- W vs B2: θ = 88.3%, interval [85.060; 91.403]
- W vs B3: θ = 70.6%, interval [61.924; 78.184]
- C vs B2: θ = 83.6%, interval [77.864; 88.920]
- C vs B3: θ = 63.9%, interval [50.421; 75.732]

Criterion:
- θ_W vs B2 lower bound > 0: yes
- θ_W vs B3 lower bound > 0: yes
- θ_C vs B2 lower bound > 0: yes
- θ_C vs B3 lower bound > 0: yes
- recall of the system >= 1 - δ (0.95): no
- verdict: **partially confirmed**

## Actuality of the documentation (H3)

Generated text counts as consistent when the verifier accepts it (the judge is not used: its agreement with the human check is not established).

| Approach | A |
|---|---|
| B0 never update | 0.935 |
| B1 signature changed | 0.957 |
| B2 regenerate on any change | 0.957 |
| B3 LLM on raw diff | 0.974 |
| system (λ, Δ, ΔS, σ) | 0.949 |

Intervals of the A difference (system - k), level 98.33%:
- B0: [-0.005; 0.034]
- B1: [-0.020; 0.004]
- B2: [-0.024; 0.006]

Criterion:
- A system - B0 lower bound > 0: no
- A system - B1 lower bound > 0: no
- A system - B2 lower bound > -δ (-0.05): yes
- verdict: **partially confirmed**

## Quality of the generated text

Positive fragments generated in both configurations: 56; with a reference text (BERTScore, BLEU, ROUGE-L): 40.

| Configuration | BERTScore F | BLEU | ROUGE-L | judge correspondence | judge completeness | judge clarity | verifier ok | PA | HR |
|---|---|---|---|---|---|---|---|---|---|
| with context | 0.971 | 0.781 | 0.857 | 4.36 | 4.18 | 4.75 | 0.964 | 1.000 | 0.176 |
| without context (no RAG) | 0.972 | 0.781 | 0.869 | 4.21 | 4.04 | 4.57 | 0.964 | 1.000 | 0.181 |

| Approach | PA | HR |
|---|---|---|
| B1 signature changed | 1.000 | 0.262 |
| B2 regenerate on any change | 1.000 | 0.236 |
| B3 LLM on raw diff | 1.000 | 0.281 |
| system (λ, Δ, ΔS, σ) | 1.000 | 0.189 |

HR baseline on the same 40 positive fragments with a reference (symbols of the code after the commit):

| Text | HR | fragments with symbols |
|---|---|---|
| developer text after the commit (reference) | 0.182 | 22 |
| developer text before the commit | 0.195 | 20 |
| generated with context | 0.173 | 20 |
| generated without context | 0.174 | 20 |

Most frequent names that HR counts as unknown in the generated texts: `DELETE` (3), `GET` (3), `HEAD` (3), `OPTIONS` (3), `PATCH` (3), `POST` (3), `PUT` (3), `is_verified` (2), `Header` (1), `Traceback` (1), `brotli` (1), `deflate` (1)

## Agreement of the judge with the human check

Graded items: 33 (7 excluded: their text was regenerated after grading).

| Criterion | Spearman | κ (4-5 acceptable) |
|---|---|---|
| correspondence | 0.506 | 0.313 |
| completeness | 0.558 | 0.368 |
| clarity | 0.212 | -0.042 |
| mean | 0.534 | 0.313 |

The judge is not reliable: its grades are reference only.
