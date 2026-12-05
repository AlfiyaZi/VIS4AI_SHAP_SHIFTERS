# Phase I — Pair B (Human-Only Analysis Notebook)

**Team SHAP_SHIFTERS | Pair B: Alfiia Ziganshina**

Same problem and data as Pair A (`shared/data/`: 30,248 stays, 16,773 patients), own analysis. No generative AI for analysis, code or visualization design. Black box: inputs and outputs only.

This directory contains Pair B's analytical workspace for Phase I:
1. **`pairB.ipynb`**: The analysis notebook: overview → per-stay drill-down for RQ3, RQ4 and RQ1 / RQ5.
2. **`scripts/`**: Exploration scripts and the shared loader `common.py`.
3. **`figures/`**: The key figures used in the midpoint video.

---

## Quickstart

```bash
jupyter lab phase1/pair_B_human_only/pairB.ipynb
```
Scripts are run from the repo root, e.g. `python phase1/pair_B_human_only/scripts/01_hubs.py`.

---

## Research Questions

Team RQs: [`phase1/README.md`](../README.md).

| RQ | Pair B's part | Notebook section |
|---|---|---|
| RQ1 / RQ5 | Why rare pathways are never predicted | 6 |
| RQ2 | Distance gap = stability, not confidence | 3 |
| RQ3 | What each model matches on (lift over random) | 1 |
| RQ4 | Neighbours replaced per stay after one edit; who is fragile; does the prediction change | 2–5 |

## Our Angle

- **Why this differs from Pair A:** Pair A shows *what* happens, as averages. We drill down *per stay*: for whom and under which inputs it happens.
- **Overview view:** matching profile, lift over random neighbours per input field (Fig. 1).
- **Drill-down views:** neighbours replaced per stay after one edit (Fig. 2); crowding vs. flips (Fig. 3); fragile stays in the input UMAP and fragile vs. stable fields (Fig. 4a / 4b); prediction change (Fig. 5); same-pathway neighbours for rare pathways (Fig. 6).
- **What would confirm / disprove it:** confirmed if fragility concentrates in an input-defined group (for Model B: emergency admissions with unknown specialty) and the rare-pathway signal is present but outvoted. Disproved if flips were uniform across stays or the neighbours of rare stays were at random level (true for kidney, not for eye / neuro in Model A).

## Narrowed and Dropped

| Idea | Decision | Why |
|---|---|---|
| Raw match shares (B1) | narrowed to lift over random | raw shares hide chance agreement |
| "Model B ignores the numbers" (B2) | narrowed: one example card → all stays (Fig. 1b); "ignores" → "weighs less" | one case is not evidence |
| A–B overlap by specialty (B5) | dropped | duplicates Pair A's A-vs-B disagreement |
| Same patient across stays (B6) | dropped | answers no team RQ |
| Anti-hubs | dropped, one line kept in section 7 | no pattern |
| Hubs (B7) | kept as negative result | negative results are reported |
