# VIS4AI_SHAP_SHIFTERS

Team **SHAP Shifters**, AI and Visualization Lab WS26 (JKU Linz, Visual Data Science Lab).

## Task and Models

**Task:** Predicting a diabetes patient's next-visit diagnosis pathway by retrieving the 10 most similar stays from *other* patients ($k = 10$) and taking their majority vote (*Uncomplicated / Other* 66.4%, *Cardiovascular* 29.3%, *Kidney / Renal* 2.5%, *Eye / Neurological* 1.9%). Each prediction outputs the 10 nearest neighbors, similarity distances, predicted next-visit diagnosis, and vote share.

| Model | Representation | Description |
|---|---|---|
| **Model A** | 127-D Structured Feature + KNN | `5` standardized numeric features + `122` one-hot categorical features (`127-D`), cosine KNN |
| **Model B** | [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) + KNN | Fixed clinical text template → WordPiece tokenization → 12 transformer layers → mean pooling (`768-D`), cosine KNN |

**Dataset:** [UCI Diabetes 130-US Hospitals 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI ID 296). `101,766` original hospital encounters filtered strictly to patients with at least 2 visits (final visit excluded as input), yielding $N=30,248$ repeat stays across $16,773$ unique patients, with ground truth defined as the subsequent admission's primary ICD-9 diagnosis pathway.

---

## Research Questions

The same four questions as in the Phase I presentation, answered from the outside in Phase I and from the inside in Phase II.

| # | Question | Phase I – how do the models behave? (black box closed) | Phase II – what did the models learn? (black box open) | Final outcome (Phase I + Phase II) |
|---|---|---|---|---|
| **Q1** | **What makes two patients similar?** | Which input fields the 10 neighbours share with the patient, compared with random patients. Model A matches sex and numeric age/clinical fields strongly; Model B matches administrative fields (`specialty`, `payer`, `admission_source`) most strongly; neither matches race. | Exact per-field cosine decomposition (A), field-level Shapley values, layer-wise explained variance showing administrative dominance emerges *before* transformer processing (Input through Layer 12: `Specialty` ~30–35%, `Admission source` ~23%, `Admission type` ~19%, `Payer` ~12–16% vs. `Age` ~5–7%, `HbA1c` ~4–5%, `Gender` ~1%), stronger contextual propagation of administrative edits across unchanged tokens, and neuron selectivity (Pair B); cosine cones (`0.350` A vs. `0.9949` B — ~99% similarity between all patients), WordPiece splits, UMAP + 768-D K-Means (`Specialty=Unknown` / `Payer=Unknown` islands), and under-50 vs. 80+ age heatmaps (`0.483` vs. `0.178` A; `0.9953` vs. `0.9949` B) (Pair A). | **Patient similarity is representation-dependent:** Model A uses explicit tabular encoding (including age and sex), whereas Model B compresses stays into a contextual embedding cone where administrative/template features dominate already at the input layer and propagate across layers. |
| **Q2** | **What happens when we change the inputs?** | Neighbours replaced after one edit (sex swap `8.86` A / `4.15` B, age +20 y `5.42` / `5.11`, HbA1c to `>8` `4.36` / `8.22`). For about two thirds of stays the whole neighbourhood is replaced; predictions change on 13–21 %. | Edit shift vs. 10th-neighbour distance (`0.00060` in B), controlled text edits (`Specialty -> Unknown` `1.67x`, `Payer -> Unknown` `1.41x`, 2-token `A1C -> >8` `1.29x` / `>7` `1.21x` vs. `Sex swap` `0.19x`) and token-level SHAP (`:` `0.060`, `,` `0.057`, routine tokens) (Pair A); text-serialization tests (age `[20-30]`, natural language, `20s`, `25` reversing sensitivity before vs. after transformer + mean pooling), layer displacement, ICE/PDP, and cumulative dimension ablation (`dim 557` carries ~72% of cosine score on an example pair yet only `2.4%` of neighbours replaced; `67%` of original neighbours remain after removing `700/768` dimensions) (Pair B). | **Feature dominance emerges across multiple stages** (text serialization, tokenization, pretrained token geometry, contextual propagation, mean pooling) **and embedding information is distributed and redundant** — no single dimension controls retrieval. |
| **Q3** | **Can we trust neighbour consensus?** | Vote share vs. correctness: accuracy rises above the `66.4%` majority baseline only when `>= 8/10` (`>= 80%`) neighbours agree (`68.2%`–`77.6%`), yet **80%+ (and even 10/10) vote share can still make wrong predictions**; for Model B the distance gap signals stability, not confidence. | Initial feature dominance + severe class imbalance (`66.4%` Other vs. `2.5%` Kidney, `1.9%` Eye/Neuro) explain why unweighted 10-NN consensus fails on rare outcomes even though outcome signal exists in both spaces: patient-grouped balanced `LogisticRegression` probes recover rare pathways (`0.393` A / `0.350` B macro recall, `0.409` / `0.343` Kidney, `0.519` / `0.321` Eye/Neuro vs. `0.000` in 10-NN, Pair A); layer outcome probes, supervised classifiers, and fine-tuning (Pair B). | **Neighbour consensus does not guarantee clinical reliability:** high similarity and vote agreement do not imply similar future outcomes, and unweighted 10-NN voting drowns out rare pathways despite recoverable linear signal. |
| **Q4** | **Do different neighbours lead to different predictions?** | Both models reach `63.0%` accuracy vs. `66.4%` majority baseline (`~0%` recall on rare pathways: `0%` Kidney, `0.18%` A / `0%` B Eye/Neuro; `80–91%` of every confusion-matrix row predicted as `Other`) and share only `22.4%` of neighbours, yet disagree on only `19.6%` of predictions (`54.1%` A / `53.9%` B same-pathway neighbours vs. `52.6%` random). | KNN voting substantially amplifies common classes (`Other` rises from `66.4%` actual to `85.7%` Model A / `84.4%` Model B predictions; `Cardiovascular` drops from `29.3%` to `14.3%` A / `15.6%` B; `Kidney` and `Eye/Neuro` round to `0.0%`); overlap-binned disagreement stays low (`0.222` disagreement / `77.8%` agreement even at `0/10` overlap, Pair A); side-by-side UMAP and KNN voting across layers (Pair B). | **Class imbalance outweighs many representational differences:** despite retrieving mostly different neighbours, both models produce similar predictions and strongly amplify majority-class dominance. |

Details and figures: Phase I [Pair A](phase1/pair_A_ai_aided/), [Pair B](phase1/pair_B_human_only/); Phase II [Pair A](phase2/pair_A_human_only/), [Pair B](phase2/pair_B_ai_aided/).

## Key Conclusions

- **Patient similarity is representation-dependent:** Model A uses explicit feature encoding, whereas Model B distributes feature information across a contextual embedding space.
- **Feature dominance emerges across multiple processing stages:** text serialization, tokenization, pretrained token geometry, contextual propagation, and mean pooling collectively shape feature sensitivity.
- **Embedding information is distributed and redundant:** no single dimension explains overall retrieval behavior, even when one dimension dominates raw cosine scores.
- **Neighbour consensus does not guarantee clinical reliability:** high similarity and vote agreement do not necessarily imply similar future clinical outcomes.
- **Class imbalance outweighs many representational differences:** despite retrieving different neighbours, both models produce similar predictions and substantially amplify majority-class dominance.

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
  README.md                          Phase II overview, Q1–Q4 comparison, and AI-vs-human summary
  pair_A_human_only/                 Pair A (Human-only) Phase II analysis
    phase2_analysis.ipynb            Targeted interpretability notebook (geometry, edits/SHAP, probes, overlap)
  pair_B_ai_aided/                   Pair B (AI-aided) Phase II analysis & 5-view Dash app
    pairB_phase2_modelB.ipynb        Model B layer, Shapley, IG, Grad-CAM, ICE/PDP, LIME, neuron & fine-tuning audit
    pairB_phase2_modelA_vs_B.ipynb   Model A vs. Model B representation and outcome comparison
    dashboard/                       Interactive 5-view Phase II Dash app
ai-interactions/                     GenAI interaction logs (Course deliverable)
  phase1_ai_log.md                   Pair A Phase I prompts, decisions, and case studies
  phase2_ai_log.md                   Pair B Phase II prompts and decisions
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