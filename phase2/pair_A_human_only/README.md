# Phase II - Pair A (Human-Only)

Julian Bakan, Ahmad Hasan.

Pair A switched from AI-aided (Phase I) to **human-only** for Phase II. Here we open the model representations in `shared/data/` and `shared/data_cache/phase2_model_internals.npz` (30,248 repeat stays, 16,773 patients) to explain why the two 10-NN models behave the way they do.

## Research questions

Team questions: [`README.md`](../../README.md). Black box open: Model A (127-D tabular features) and Model B (768-D `Bio_ClinicalBERT` embeddings).

| Question | What Pair A checks in Phase II & key results | Final outcome | Section |
|---|---|---|---|
| Q1: What Makes Two Patients Similar? | Cosine cones (`0.350` A vs. `0.9949` B), WordPiece splits (`84` tokens; `>7`/`>8` -> 2 tokens), UMAP + 768-D K-Means clusters (`Specialty=Unknown`, `Payer=Unknown`, `admission_source`, `diabetesMed`), and under-50 vs. 80+ age heatmap (Model A splits `0.483` vs. `0.178`; Model B is flat `0.9953` vs. `0.9949`) | Patient similarity is representation-dependent: Model A encodes explicit tabular traits (including age and sex), while Model B packs stays into a narrow template cone dominated by administrative/missing fields | 2 |
| Q2: What Happens When We Change The Inputs? | 7 controlled text edits on 50 `A1C=None` stays vs. median 10-NN distance (`0.00060`): `Specialty -> Unknown` (`1.67x`), `Payer -> Unknown` (`1.41x`), and 2-token `A1C -> >8` (`1.29x`) / `>7` (`1.21x`) cross it while `Sex swap` (`0.19x`) stays inside; `shap` token masking flags `:` (`0.060`), `,` (`0.057`), and routine tokens | Feature dominance emerges across serialization, tokenization, and pooling: shared punctuation/boilerplate holds the `0.9949` cone together, while administrative edits and 2-token A1C shifts push past typical 10-NN distance | 3 |
| Q3: Can We Trust Neighbour Consensus? | Accuracy by 10-NN vote share (`0.527` to `0.776` A; `0.515` to `0.765` B) and patient-grouped `LogisticRegression` linear probes recovering rare signal (`0.393` A / `0.350` B macro recall, `0.409` / `0.343` Kidney, `0.519` / `0.321` Eye/Neuro vs. `0.000` in 10-NN) | Neighbour consensus does not guarantee clinical reliability: `>= 8/10` agreement helps on common stays but can still fail, and unweighted 10-NN voting drowns out rare pathways (`2.5%` Kidney, `1.9%` Eye/Neuro) even though linear signal exists in both spaces | 4 |
| Q4: Do Different Neighbours Lead to Different Predictions? | Prediction disagreement binned by 10-NN overlap (`22.4%` mean overlap yields `19.6%` different predictions; `0.222` disagreement / `77.8%` agreement even at `0/10` overlap) | Class imbalance outweighs representational differences: `66.4%` Uncomplicated base rate and outcome mixing inside clusters cause both models to amplify majority-class predictions (`85.7%` A / `84.4%` B Other) despite mostly different neighbours | 5 |

## Files and how to run

- `phase2_analysis.ipynb`: Phase II analysis notebook (run from the repo root with the `.venv` environment).

```bash
pip install shap
jupyter lab phase2/pair_A_human_only/phase2_analysis.ipynb
```
