# Phase II – What did the models learn?

Black box open: we look inside the models (vectors, layers, neurons, per-field contributions) to explain the behaviour found in Phase I.

- **Models:** Model A (127-D standardised numeric + one-hot categorical features, cosine KNN) and Model B (Bio_ClinicalBERT, 768-D mean-pooled embedding, cosine KNN); both return the 10 nearest stays of other patients and vote on the next pathway.
- **Questions:** the same four questions as in Phase I (team [README](../README.md#research-questions)), now answered from the inside.
- **Rule:** each pair uses at least two explanation techniques and compares or combines them.

## Roles (pairs switch after Phase I)

| Pair | Members | Phase II mode | Folder |
|---|---|---|---|
| **Pair A** | Julian Bakan, Ahmad Hasan | Human-only | [pair_A_human_only/](pair_A_human_only/) |
| **Pair B** | Alfiia Ziganshina (Aqeel Jajja dropped out and did not take part) | AI-aided | [pair_B_ai_aided/](pair_B_ai_aided/) |

AI use of Pair B is recorded in [../ai-interactions/phase2_ai_log.md](../ai-interactions/phase2_ai_log.md).

## Questions and techniques

| # | Question | Phase I finding to explain | Pair B (AI-aided) | Pair A (human-only) |
|---|---|---|---|---|
| **Q1** | What makes two patients similar? | A matches sex strongly; B matches administrative fields (`specialty`, `payer`, `admission_source`) most strongly | Exact per-field decomposition of Model A's cosine; field-level Shapley values on the same 300 pairs for A and B; layer-wise explained variance showing administrative dominance emerges *before* transformer layers (Input through Layer 12: `Specialty` ~30–35%, `Admission source` ~23%, `Admission type` ~19%, `Payer` ~12–16%); stronger contextual propagation of administrative edits across unchanged tokens; neuron-level selectivity in Model B | Random-pair cosine histograms (`0.350` A vs. `0.9949` B cone) and WordPiece tokenizer check (`84` tokens; `>7`/`>8` split into 2 tokens); UMAP + 768-D K-Means (`C0–C5` split on `Specialty=Unknown`, `Payer=Unknown`, `admission_source`, `diabetesMed`); under-50 vs. 80+ cosine heatmap (`0.483` vs. `0.178` A; flat `0.9953` vs. `0.9949` B) |
| **Q2** | What happens when we change the inputs? | Sex swap replaces most of A's neighbours, HbA1c edit most of B's; emergency stays with unknown specialty are the most fragile | Edit shift vs. distance to the 10th neighbour; age text-serialization sensitivity (`[20-30]`, natural language, `20s`, `25` before vs. after transformer + mean pooling); ICE / PDP; walk-through of one stay before / after the HbA1c edit; cumulative dimension ablation (`dim 557` ~72% of cosine score on an example pair yet `2.4%` neighbours replaced; `67%` retained with `68/768` dims left) | 7 controlled text edits on 50 `A1C=None` stays vs. median 10-NN distance (`0.00060`): `Specialty -> Unknown` (`1.67x`), `Payer -> Unknown` (`1.41x`), and 2-token `A1C -> >8` (`1.29x`) / `>7` (`1.21x`) cross it while `Sex swap` (`0.19x`) stays inside; `shap.Explainer` token masking flags `:` (`0.060`), `,` (`0.057`), and routine tokens |
| **Q3** | Can we trust neighbour consensus? | Only votes of 8/10 or more beat the `66.4%` majority baseline, yet `80%+` (and even `10/10`) vote share can still make wrong predictions | Outcome probes per layer; trained classifiers as reference; fine-tuning Model B on the next pathway (two runs) | Accuracy by vote share (`0.527` to `0.776` A; `0.515` to `0.765` B from `0.5` to `1.0`) paired with balanced `LogisticRegression` linear probes on a patient-grouped 80/20 split (`0.393` A / `0.350` B macro recall, `0.409` / `0.343` Kidney, `0.519` / `0.321` Eye/Neuro vs. `0.000` in 10-NN) |
| **Q4** | Do different neighbours lead to different predictions? | Same `63.0%` accuracy vs. `66.4%` majority baseline, `22.4%` neighbour overlap, `~20%` disagreement, `85.7%` A / `84.4%` B predictions concentrated in `Other`, near-zero rare recall (`0%` Kidney, `0.18%` A / `0%` B Eye/Neuro) | Model A vs. Model B side by side: neighbour overlap, agreement groups, UMAP of the same stays in both spaces; KNN vote per layer | Prediction disagreement binned by `ab_neighbor_overlap`: despite `22.4%` mean overlap, predictions differ on only `19.6%` of stays (`0.222` disagreement / `77.8%` agreement even at `0/10` overlap) because pathways mix inside clusters and majority voting defaults to `Uncomplicated / Other` |

Pair A's notebook: [`phase2_analysis.ipynb`](pair_A_human_only/phase2_analysis.ipynb).
Pair B's notebooks: [`pairB_phase2_modelB.ipynb`](pair_B_ai_aided/pairB_phase2_modelB.ipynb), [`pairB_phase2_modelA_vs_B.ipynb`](pair_B_ai_aided/pairB_phase2_modelA_vs_B.ipynb); interactive dashboard: [`pair_B_ai_aided/dashboard/`](pair_B_ai_aided/dashboard/).

## Pair comparison

- **Similarities:** Both pairs organized around the same four questions (`Q1–Q4`), independently confirmed that Model B embeddings are dominated by administrative/template features and insensitive to age, showed that high cosine similarity / neighbour consensus does not ensure reliable rare-pathway retrieval, and concluded that class imbalance (`66.4%` Uncomplicated) outweighs representational differences so different neighbour lists still produce similar majority predictions.
- **Differences:** Pair A (human-only) focused on compact, targeted interpretability tests (cosine geometry, 768-D K-Means, age heatmap, controlled edits vs. `shap`, patient-grouped linear probes, and overlap-binned disagreement) matching Phase I plots, whereas Pair B (AI-aided) explored broader internal mechanisms across all 13 transformer layers (per-field decomposition, layer probes, Grad-CAM, ICE/PDP, LIME, age serialization, neuron selectivity/ablation, fine-tuning, and a 5-view Dash app).

## Where AI helped vs. where human intervention was essential (Phase II)

- **AI helped most:** Proposing and implementing internal-analysis experiments, supporting interactive dashboard and scientific-plot development, generating competing hypotheses (dimensional redundancy, tokenization, contextual propagation, pooling), and adapting controlled counterfactual tests iteratively.
- **Human intervention was essential:** Redirecting analysis from repeatedly confirming feature dominance toward explaining underlying mechanisms, challenging single-cause explanations (tokenization, serialization, or isolated neurons), catching overclaims and correlation-vs-causation slips, and prioritizing overlooked drivers such as class imbalance.
