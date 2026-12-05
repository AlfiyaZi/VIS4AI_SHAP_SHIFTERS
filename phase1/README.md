# Phase I plan – How do the models behave?

Black box closed: we look only at what goes in and what comes out.

- **Input:** one patient admission (age, sex, race, HbA1c, glucose, length of stay, lab / medication / diagnosis counts, insulin, …).
- **Output:** the k = 10 neighbors, plus what we derive from them: predicted pathway (majority vote), neighbor agreement (the model's "confidence"), the neighbors' demographics, and how many neighbors change when we edit the input.
- **Not allowed in Phase I:** embeddings, layers, attention, weights (`shared/data_cache/phase2_model_internals.npz` stays closed until Phase II).

## Step 0 – fix the shared pipeline (before any analysis)

See [../docs/baseline_review.md](../docs/baseline_review.md) for details.

- [x] Remove the generated "clinical presentation" sentence; serialize only real UCI fields.
- [x] Missing `torch` / `transformers` or a failed download raise an error (no fallback encoder, no synthetic cohort); write the encoder name and data source into the outputs.
- [x] Use all repeat-admission patients, not a 384-patient sample; report class sizes per pathway.
- [x] Tighten the ICD-9 pathway mapping; label = real next admission only.
- [x] Add baselines: majority class and random neighbors.

## Research questions

The four questions of the Phase I presentation (team README). The earlier draft numbering RQ1–RQ5 maps as shown.

| # | Question | Earlier RQ | Pattern type (Lab 02) | Main visualizations |
|---|---|---|---|---|
| Q1 | What makes two patients similar? | RQ3 | Bias | Share of neighbours with the same value per field vs. random neighbours, A vs. B |
| Q2 | What happens when we change the inputs? | RQ4 | Perturbations, counterfactuals | Neighbour-flip distributions for sex, age and HbA1c edits; fragile stays in the input UMAP |
| Q3 | Can we trust neighbour consensus? | RQ2 | Confidence | Vote share vs. correct / incorrect; distance gap vs. accuracy |
| Q4 | Do different neighbours lead to different predictions? | RQ1, RQ5 | Errors | Confusion matrices vs. majority baseline; A vs. B disagreement; same-pathway neighbours per pathway, incl. the rare ones |

Rules: every finding cites a figure or number the notebook actually produces; show the data behind each pattern; put the explanation on the figure; answer every question, including negative results.

## Who does what

- **All four (one meeting):** agree on the questions, data and starting visualization; assign Pair A and Pair B in the [README](../README.md).
- **Pair A – AI-aided** ([pair_A_ai_aided/](pair_A_ai_aided/)): the same questions with richer interaction (e.g. a linked dashboard: select patients in the UMAP and see their neighbors and features). Log prompts and accepted / rejected suggestions in [../ai-interactions/phase1_ai_log.md](../ai-interactions/phase1_ai_log.md).
- **Pair B – human-only** ([pair_B_human_only/](pair_B_human_only/)): own code from the shared outputs, not a copy of Pair A's notebook.
- **End of phase:** compare insights, visualization choices, speed vs. verification effort and confidence in [../ai_reflection_midpoint.md](../ai_reflection_midpoint.md).

## Timeline to the midpoint

| When | What |
|---|---|
| 28.10 23:59 | Moodle task-selection entry |
| 29.10 – 01.11 | Fix the pipeline; group meeting; assign pairs |
| 02.11 – 06.11 | Pairs work separately; book a Feedback 1 slot (05./06.11) |
| 07.11 – 10.11 | In-depth follow-ups; AI log; pair comparison; record the video |
| **11.11 23:59** | Submit code of both pairs, Phase I AI log, video ≤ 5 min (problem → what each pair did and found → key figures → Phase II plan) |
