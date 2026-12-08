# Phase II - Pair A (Human-Only)

Julian Bakan, Ahmad Hasan.

Pair A switched from AI-aided (Phase I) to **human-only** for Phase II. Here we open the model representations in `shared/data/` and `shared/data_cache/phase2_model_internals.npz` (30,248 repeat stays, 16,773 patients) to explain why the two 10-NN models behave the way they do.

## Research questions

Team questions: [`README.md`](../../README.md). Black box open: Model A (127-D tabular features) and Model B (768-D `Bio_ClinicalBERT` embeddings).

| Question | What Pair A checks in Phase II | Section |
|---|---|---|
| Q1: What Makes Two Patients Similar? | Cosine cones, WordPiece splits, UMAP + 768-D K-Means clusters (missing/admin fields), and an under 50 vs. 80+ age heatmap (Model A splits by age, Model B is flat) | 2 |
| Q2: What Happens When We Change The Inputs? | 7 controlled text edits on 50 `A1C=None` stays vs. median 10-NN distance, plus `shap` token masking on an example stay | 3 |
| Q3: Can We Trust Neighbour Consensus? | Accuracy by 10-NN vote share and patient-grouped `LogisticRegression` linear probes showing rare-pathway signal is drowned out by majority voting | 4 |
| Q4: Do Different Neighbours Lead to Different Predictions? | Prediction disagreement binned by 10-NN overlap (22.4% overlap still gives 80.4% identical predictions because outcomes mix inside clusters) | 5 |

## Files and how to run

- `phase2_analysis.ipynb`: Phase II analysis notebook (run from the repo root with the `.venv` environment).

```bash
pip install shap
jupyter lab phase2/pair_A_human_only/phase2_analysis.ipynb
```
