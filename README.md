# VIS4AI_SHAP_SHIFTERS

Team **SHAP Shifters**, AI and Visualization Lab WS26 (JKU Linz, Visual Data Science Lab).

## Task and Models

**Task:** Patient-similarity retrieval for clinical-trial cohort matching. Given a diabetes encounter, a $k$-nearest-neighbour model ($k = 10$) returns the most similar patients. A neighbour set is considered clinically congruent when it shares the patient's later complication pathway (*Kidney / Renal*, *Cardiovascular*, *Eye / Neurological*, or *Uncomplicated / Other*).

| Model | Representation | Description |
|---|---|---|
| **Model A** | Count / Clinical-Feature KNN | Standardized numeric features (vitals, labs, stays) + one-hot categorical features (127-D) |
| **Model B** | [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) KNN | 768-D mean-pooled embeddings over serialized authentic encounter records |

**Dataset:** [UCI Diabetes 130-US Hospitals 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI ID 296). Filtered strictly to repeat-admission patients ($N=30,248$ encounters across $16,773$ unique patients), with ground truth defined as the subsequent admission's primary ICD-9 diagnosis pathway.

---

## Research Questions

Across **Phase I (How do the models behave? — black box closed)** and **Phase II (What did the models learn? — black box open)**, our investigation answers four core questions:

1. **Q1: What Makes Two Patients Similar?** — Which demographic, clinical, and administrative features drive 10-NN similarity in Phase I, and how are stays organized inside Model A (127-D tabular features) and Model B (768-D embeddings) in Phase II?
2. **Q2: What Happens When We Change The Inputs?** — How do neighbour sets and internal representations shift under controlled edits (`sex_swap`, `age_shift`, `A1C` changes, specialty/payer edits) and token-level attributions?
3. **Q3: Can We Trust Neighbour Consensus?** — When does 10-NN vote agreement reflect real accuracy, why does consensus fail on rare complication pathways (*Kidney / Renal*, *Eye / Neurological*), and can a linear probe recover that signal?
4. **Q4: Do Different Neighbours Lead to Different Predictions?** — Why do Model A and Model B share only 22.4% of retrieved neighbours on average while still predicting the same next pathway on most encounters?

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
