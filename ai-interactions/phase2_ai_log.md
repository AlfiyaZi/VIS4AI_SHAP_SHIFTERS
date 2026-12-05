# Phase II – AI interaction log

Phase II roles: **Pair A human-only** (Julian Bakan, Ahmad Hasan), **Pair B AI-aided** (Alfiia Ziganshina; Aqeel Jajja dropped out and did not take part in Phase II).

## Pair B (AI-aided): Model B and Model A explained from the inside

**Tool:** Claude Code (Claude Opus), used as a collaborator for planning, code, figures and text. Branch `feature/phase2-pair-b-ai-aided`. All numbers in the notebook come from executed code; captions were checked against the printed outputs.

**Design ownership:** all design decisions in Pair B (questions, which techniques and views to keep, what goes into the notebooks and the dashboard) were made by Alfiia Ziganshina. The AI proposed options and implemented them; the tables below show what was accepted, refined or rejected.

### Important prompts

| # | Prompt (Pair B) | What the AI did |
|---|---|---|
| P1 | "Build the solution for Phase II in a feature branch." | Read the course slides (Lab 02, Lab 03, Lectures 03–05) and the repo; found no Phase II material (no embeddings, no model weights). Proposed a plan: one Phase II question per Phase I finding, with techniques from Lectures 04/05. |
| P2 | "Do Model B first." / "We explained A and B in Phase I; overlap is meant, compare at the end." | Scoped to Model B; chose a field-level Shapley game that also works for Model A, so the final comparison uses the same method. |
| P3 | "Phase II: visualise how the model works inside, how it classifies." | Added two views: per-layer projection (Lecture 03) and a one-stay walk-through record → tokens → vector → neighbours → vote (explaining by example, Lecture 05). |
| P4 | "Look at last year's lectures and methods like SHAP and others we can use to see what happens inside the model's layers and how it classifies." | Read Lectures 04–07; mapped each method (PDP/ICE, LIME, SHAP, saliency, Grad-CAM, examples, prototypes, network dissection) to what was already used; added a classifier per layer, Grad-CAM for text and ICE/PDP. Skipped LIME (overlaps with Shapley). |
| P5 | "Add LIME also, I want to look." | Added LIME for text with template words as features, two targets (vote, similarity) and the lecture's two weaknesses measured (fidelity, stability). |
| P6 | "Match the colours and style" (of Pair A's Phase I dashboard). | Read Pair A's `data_layer.py` / `figures.py`; moved their palettes and look into one `apply_style()` used by every Phase II figure. |
| P7 | "Go deeper inside the model; show we train the model to see changes." | Fine-tuned a copy on the next pathway (patient split 80/20) and measured the Model B quantities at 11 checkpoints; UMAP per checkpoint. |
| P8 | "Do the model A too." | Applied the same techniques to Model A (reproduction, exact per-field decomposition, variance share, the same Shapley game on the same 300 pairs, ICE/PDP on the same 300 stays, UMAP of the same 6,000 stays), added trained classifiers as a reference for how much outcome signal exists, and wrote the A vs B comparison notebook. |
| P9 | "Maybe train more, I have 1–3 hours." / "Restart with full balancing." | Proposed a second fine-tuning run (2 epochs, faster head). After 450 steps the head was still at chance; the AI traced it to the weak class weights (1/√frequency), recommended stopping, and restarted with full balancing. Head reached 0.38 macro recall; KNN vote unchanged. |
| P10 | "Nothing at neuron level, can we add something?" | Added a neuron-level analysis of Model B (step 19): share of each neuron in the similarity, per layer; which neuron encodes which field (η²); ablation of the dominant neurons with neighbours, accuracy and HbA1c fragility re-measured. |
| P11 | "How to make Model B show patients by clinical state?" / "Run it, just to confirm the hypothesis." | Proposed five ways to steer Model B; ran the two cheapest without retraining (step 20): linear erasure of the admission fields and pooling over clinical tokens only. |


### Suggestions: accepted, refined, rejected

| Step | AI suggestion | Outcome | Why |
|---|---|---|---|
| Reproduction | Re-embed all 30,248 stays and check Phase I is reproduced before explaining anything | Accepted | 9.97 of 10 neighbours reproduced, median d10 0.00060 vs. 0.00060 |
| Device | Run Bio_ClinicalBERT on the Apple GPU (MPS) | **Rejected (AI error)** | Crashed on macOS 14; switched to CPU, as in Phase I |
| Field spans | Regex to find each field's value in the text | **Refined (AI error)** | First version silently missed "Max Glucose" (label "A1C" contains a digit); caught by checking all 30,248 texts |
| Concept probes | Linear probe per layer for each field and the outcome | **Refined** | Every input field scored ~1.0 in every layer: trivially true, because the fields are in the text. Added variance share per field to measure how strongly a field shapes the distances |
| Shapley game | Mask fields by deleting them | **Rejected by the AI itself** | Deleted fields give unrealistic texts; used an interventional game instead (take field values from another real stay), so every coalition is a valid record. Efficiency check: error ≤ 4 × 10⁻⁷ |
| Walk-through vote | Majority vote with alphabetical tie-break | **Refined (AI error)** | Differed from Phase I's rule (tie → best-ranked neighbour); after the fix the prediction matches Phase I |
| Layer projection | Colour the outcome by drawing classes in order | **Refined twice (AI error)** | First version hid the rare pathways under the majority class, the second exaggerated them with larger dots; final version draws points in random order so the visible mix matches the real proportions |
| Fig. 2 caption | "Below a ratio of 1 few neighbours change, above it nearly all" | **Corrected (AI over-claim)** | The plot shows a steady rise, not a jump; caption rewritten to match the figure |
| Fig. 8 caption | "The layers squeeze the space (d10 0.003 → 0.0006)" | **Corrected (AI over-simplification)** | The plot shows a fall to 0.0003 at layer 11 and a rise in layer 12; caption now describes both |
| Grad-CAM per field | Rank fields by Grad-CAM share | **Refined** | Mass grows with the number of tokens (age = 5 tokens); stated as a caveat instead of a ranking |
| LIME for the vote | Report LIME word weights for the classification | **Refined** | Surrogate fit R² 0.25 and stability 0.34 for the vote: reported as unreliable (LIME weakness from Lecture 04); similarity target (R² 0.88) used instead |
| Restyle | Helvetica Neue as the figure font | **Corrected (AI error)** | Font lacked ① and →, which rendered as boxes; switched to Arial (Pair A's fallback) and plain step numbers |
| Fine-tuning code | Inline expression for the tie-break | **Refined before running** | Hard-to-read one-liner replaced by a tested helper |
| Fine-tuning caption | "specialty 5–7 %", "macro recall 0.26" | **Corrected (AI slip)** | Checked against the saved metrics: 5.5–7.8 % and 0.265 |
| Fig. 3 caption | Causal explanations for two outliers (admission type, insulin) | **Removed (AI speculation)** | Not checked against data; replaced by the observation only |
| Fig. 5 (outcome probe) | "The outcome is barely decodable and fades with depth (0.11 → 0.04 above chance)" | **Corrected (AI error, found by the AI's own cross-check)** | The probe was too weak (8,400 stays, standardised features, 300 iterations). A stronger probe on all train stays gives 0.14–0.17 above chance at **every** layer; both lines are now shown |
| Fine-tuning conclusion | "The 15 fields carry very little information about the next pathway" | **Corrected (AI over-claim)** | Classifiers trained on the outcome reach 0.37–0.39 macro recall (chance 0.25) on Model A's vector and on Model B's frozen embedding; the fine-tuned head stayed at chance because one epoch was not enough. New reading: weak signal, present, lost by the cosine vote |
| A vs B groups | "Emergency + unknown specialty" defined by admission *type* | **Refined (AI inconsistency)** | Step 5 used admission *source* = Emergency Room; aligned to that definition |
| Model A Shapley | Same game as Model B, 200 permutations (cheap model) | Accepted | Efficiency error < 3·10⁻⁷; same 300 pairs as Model B, so the costs are directly comparable |
| Fine-tuning run 2 | First retry changed only epochs and learning rates | **Refined (AI misdiagnosis)** | The head stayed at chance; the real cause was the class weighting. Stopped after 450 steps and restarted with full balancing: head 0.38 (= classifier on the frozen embedding), KNN vote still 0.26. Confirms the corrected reading; fine-tuning adds nothing |
| Neuron level | Hypothesis: the one dominant neuron (557, 72 % of the random-pair cosine) causes Model B's tiny distances and its fragility | **Tested, rejected by the data** | Removing it (or the top 10, or centring / standardising all neurons) multiplies the distances by 3–200, but keeps 89–97 % of the neighbours, macro recall 0.265 and ~8 replaced neighbours per HbA1c edit. The neuron sets the scale only; fragility comes from the crowding of the field-encoding neurons |
| Clinical steering | Hypothesis: Model B matches by admission details because of how it reads the record, so changing the representation should shift matching to the clinical fields | **Confirmed for matching, not for the outcome** | Admission-field lift 0.61 → 0.22 (erased) / 0.44 (clinical pooling); clinical lift 0.25 → 0.34 / 0.33 (age 0.36 → 0.57 / 0.59). Vote macro recall unchanged (0.258 / 0.262 vs 0.265) and HbA1c edits now replace ~10 of 10 neighbours: better clinical matching, same outcome ceiling |

### Failure patterns observed

1. **Plausible but unverified explanations.** The AI wrote causal reasons into captions that no computation supported (Fig. 3) and described a plot more cleanly than it looked (Fig. 2).
2. **Silent technical failures.** A parser that dropped one of 15 fields without an error; a tie-break rule that differed from Phase I. Both only surfaced through explicit checks.
3. **Visual encodings that mislead.** Over-plotting decided which class was visible; the first two fixes swung from hiding to exaggerating the rare classes.
4. **Conclusions resting on one weak measurement.** A single under-powered probe and a one-epoch fine-tune were read as "no signal"; a stronger reference model reversed the conclusion. Negative results need a strong baseline.
5. **Methods that are "correct" but uninformative.** Probes for input fields are trivially perfect; the AI had to re-frame the question (how strongly, not whether).

### Best practices that worked

* Reproduce the model and the Phase I numbers **before** explaining it.
* Build checks into every technique (Shapley efficiency, IG completeness, Phase I cross-check of the walk-through).
* Look at every figure; write captions only from printed numbers.
* Use the same explanation game, the same pairs and the same stays for Model A and Model B so the comparison is fair.
* Before claiming "the information is not there", train a model whose only job is to find it.

## Pair A (human-only)

No generative AI except code completion and documentation lookup (to be filled in by Pair A).
