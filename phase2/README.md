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
| **Q1** | What makes two patients similar? | A matches sex strongly; B matches administrative fields (specialty, payer, admission source) most strongly | Exact per-field decomposition of Model A's cosine; field-level Shapley values on the same 300 pairs for A and B; variance share per field; neuron-level selectivity in Model B | *to be added by Pair A* |
| **Q2** | What happens when we change the inputs? | Sex swap replaces most of A's neighbours, HbA1c edit most of B's; emergency stays with unknown specialty are the most fragile | Edit shift vs. distance to the 10th neighbour; ICE / PDP; walk-through of one stay before / after the HbA1c edit; ablation of Model B's dominant neuron | *to be added by Pair A* |
| **Q3** | Can we trust neighbour consensus? | Only votes of 8/10 or more beat the majority baseline; even 10/10 votes can be wrong | Outcome probes per layer; trained classifiers as reference; fine-tuning Model B on the next pathway (two runs) | *to be added by Pair A* |
| **Q4** | Do different neighbours lead to different predictions? | Same accuracy (63.0 %), ~20 % disagreement, 0 % recall for Kidney and Eye/Neuro | Model A vs. Model B side by side: neighbour overlap, agreement groups, UMAP of the same stays in both spaces; KNN vote per layer | *to be added by Pair A* |

Pair B's notebooks: [`pairB_phase2_modelB.ipynb`](pair_B_ai_aided/pairB_phase2_modelB.ipynb), [`pairB_phase2_modelA_vs_B.ipynb`](pair_B_ai_aided/pairB_phase2_modelA_vs_B.ipynb); interactive dashboard: [`pair_B_ai_aided/dashboard/`](pair_B_ai_aided/dashboard/).

## Pair comparison

*To be written together after both pairs have finished:* did the pairs take the same or different directions, which techniques agree or disagree, and how AI use changed the breadth and depth of the investigation.
