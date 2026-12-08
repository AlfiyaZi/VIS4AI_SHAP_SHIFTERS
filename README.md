# VIS4AI_SHAP_SHIFTERS

Team **SHAP Shifters**, AI and Visualization Lab WS26 (JKU Linz, Visual Data Science Lab).

## Task and Models

**Task:** Patient-similarity retrieval for clinical-trial cohort matching. Given a diabetes encounter, a $k$-nearest-neighbor model ($k = 10$) returns the most similar patients. A neighbor set is considered clinically congruent when it shares the patient's later complication pathway (*Kidney / Renal*, *Cardiovascular*, *Eye / Neurological*, or *Uncomplicated / Other*).

| Model | Representation | Description |
|---|---|---|
| **Model A** | Count / Clinical-Feature KNN | Standardized numeric features (vitals, labs, stays) + one-hot categorical features (127-D) |
| **Model B** | [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) KNN | 768-D mean-pooled embeddings over serialized authentic encounter records |

**Dataset:** [UCI Diabetes 130-US Hospitals 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI ID 296). Filtered strictly to repeat-admission patients ($N=30,248$ encounters across $16,773$ unique patients), with ground truth defined as the subsequent admission's primary ICD-9 diagnosis pathway.

---

## Research Questions

The same four questions as in the Phase I presentation, answered from the outside in Phase I and from the inside in Phase II.

| # | Question | Phase I – how do the models behave? (black box closed) | Phase II – what did the models learn? (black box open) | Final outcome (Phase I + Phase II) |
|---|---|---|---|---|
| **Q1** | **What makes two patients similar?** | Which input fields the 10 neighbours share with the patient, compared with random patients. Model A matches sex and numeric age/clinical fields strongly; Model B matches administrative fields (specialty, payer, admission source) most strongly; neither matches race. | Which fields and layers shape each model's space: exact per-field cosine decomposition (A), field-level Shapley values, layer-wise variance share, and neuron selectivity (B, Pair B); cosine cones (`0.350` A vs. `0.9949` B), WordPiece splits, UMAP + 768-D K-Means (`Specialty=Unknown` / `Payer=Unknown` islands), and under-50 vs. 80+ age heatmaps (`0.483` vs. `0.178` A; `0.9953` vs. `0.9949` B) (Pair A). | Similarity is representation-dependent: Model A encodes explicit tabular traits (including age and sex), whereas Model B compresses all stays into a narrow cone where administrative/template features dominate across multiple stages. |
| **Q2** | **What happens when we change the inputs?** | Neighbours replaced after one edit (sex swap `8.86` A / `4.15` B, age +20 y `5.42` / `5.11`, HbA1c to `>8` `4.36` / `8.22`). For about two thirds of stays the whole neighbourhood is replaced; predictions change on 13–21 %. | How far an edit moves a stay vs. 10th-neighbour distance (`0.00060` in B), token-level SHAP (`:` `0.060`, `,` `0.057`, routine tokens), ICE/PDP, layer displacement, age-serialization checks, and neuron ablation (`dim 557` accounts for ~72% of cosine score on an example pair yet only `2.4%` of neighbours replaced). | Input dominance emerges across serialization, tokenization, and transformer pooling; no single dimension controls retrieval (67% of neighbours remain after removing 700/768 dims), and edits like `Specialty -> Unknown` or 2-token `A1C >7/>8` cross typical neighbourhood distances. |
| **Q3** | **Can we trust neighbour consensus?** | Vote share vs. correctness: accuracy rises above the `66.4%` majority baseline only when `>= 8/10` neighbours agree (`68.2%`–`77.6%`), yet even `10/10` votes can be wrong; for Model B the distance gap signals stability, not confidence. | Whether the representations carry outcome signal at all: patient-grouped linear probes recover rare pathways (`0.393` A / `0.350` B macro recall, `0.409` / `0.343` Kidney, `0.519` / `0.321` Eye/Neuro vs. `0.000` in 10-NN, Pair A); layer outcome probes, supervised classifiers, and fine-tuning (Pair B). | Consensus is not clinical reliability: high vote share helps on common stays, while unweighted 10-NN voting drowns out rare outcomes (`2.5%` Kidney, `1.9%` Eye/Neuro) even though linear/outcome signal exists in both representations. |
| **Q4** | **Do different neighbours lead to different predictions?** | Both models reach `63.0%` accuracy vs. `66.4%` majority baseline (`0%` recall for Kidney and Eye/Neuro) and share only `22.4%` of neighbours, yet disagree on only `19.6%` of predictions. Retrieved neighbours match the later pathway barely above random (`54.1%` A / `53.9%` B vs. `52.6%` random). | Overlap-binned disagreement (`0.222` disagreement / `77.8%` agreement even at `0/10` overlap, Pair A); Model A vs. Model B side by side, UMAP of the same stays, and KNN voting across layers (Pair B). | Mostly no: class imbalance (`66.4%` Uncomplicated) and outcome mixing across clusters outweigh representational differences, so different neighbour sets amplify majority-class predictions (`~85%` predicted Other). |

Details and figures: Phase I [Pair A](phase1/pair_A_ai_aided/), [Pair B](phase1/pair_B_human_only/); Phase II [Pair A](phase2/pair_A_human_only/), [Pair B](phase2/pair_B_ai_aided/).

---

## Study Structure & 2x2 Protocol

The two pairs switch roles between Phase I and Phase II as mandated by the course protocol:

| Pair | Members | Phase I | Phase II |
|---|---|---|---|
| **Pair A** | Julian Bakan, Ahmad Hasan | **AI-aided** (linked visual dashboard) | Human-only |
| **Pair B** | Alfiia Ziganshina, Aqeel Jajja* | **Human-only** (independent manual VIS by Alfiia) | AI-aided |

*\*Note: Aqeel Jajja remained inactive throughout Phase I and made zero contributions (0 commits across the repository).*

```
shared/                              Common static data contract
  01_prepare_baseline_data.py        Precomputation script (UCI download -> shared/data/)
  02_phase1_shared_baseline.ipynb    Minimal verification contract (no dashboard code)
  data/                              Static artifacts (Parquet + CSV + JSON)
    cohort_encounters.parquet        Encounter metadata, vitals, next pathway, UMAP (X, Y)
    retrieval_results.parquet        k=10 neighbor IDs, agreements, predicted pathways
    counterfactual_flips.parquet     Neighbor flips under Sex swap, Age shift, HbA1c elevation
    baseline_metrics.json            Cohort benchmarks (A vs. B vs. Majority vs. Random)
phase1/
  pair_A_ai_aided/                   Pair A (AI-aided) visual analytics workspace
    dataset_and_models_guide.ipynb   Comprehensive 28-cell interactive guide & behavioral audit
    run_dashboard.py                 Interactive Dash studio launcher (4 modules, Dual-Mode Story + Studio)
    dashboard/                       Layout, callbacks, and figure builders
    test_dashboard.py                Headless automated test suite (14 tests)
  pair_B_human_only/                 Pair B (Human-only) visual analytics workspace
    README.md                        Step-by-step instructions for Pair B (pure Pandas)
phase2/
  pair_A_human_only/
  pair_B_ai_aided/
ai-interactions/                     GenAI interaction log (Course deliverable)
  phase1_ai_log.md                   Pair A important prompts, decisions, and case studies
ai_reflection_midpoint.md            Phase I GenAI reflection report (Course deliverable)
docs/                                Course notes, decision logs, and audit reviews
environment.yml
team-info.json                       Required by course
workload.json                        Required by course
```

*Note: Large cached downloads (`data_cache/`) and raw binaries are git-ignored.*

---

## Setup & Quickstart

```bash
# 1. Create environment
conda env create -f environment.yml
conda activate shap_shifters

# 2. Explore Pair A interactive dataset, models & behavioral audit guide
jupyter lab phase1/pair_A_ai_aided/dataset_and_models_guide.ipynb

# 3. Launch Pair A Interactive Studio (Dash)
python phase1/pair_A_ai_aided/run_dashboard.py
```