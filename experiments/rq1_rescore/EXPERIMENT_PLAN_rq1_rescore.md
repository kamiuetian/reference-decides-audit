# Experiment plan: RQ1 attribution and test-start re-scoring; item-recency check of the positive control (KuaiRec)

Committed before any measure below is computed. Requested by referee report v10 (M1-M3).

## Part 1: re-scoring the frozen lists
- **Lists.** For each of the ten seeds, the archived BC, EV (`iql_tabular`) and Prior-only (`iql_prior_ablation`) models are reloaded and each user's top-10 recomputed with `dense_reference.rescore_arm`; **integrity:** the recomputed lists must equal the archived `top_items` for every user, or the arm is not reported. A fourth list, **Retrieval**, ranks each user's unseen pool items by the candidate generator's merged score (no learned model).
- **References.** `R_ID` with the pipeline's state (last three training items) and with a test-start state (last three training-plus-validation items); `R_cat` (category multi-hot, EXPERIMENT_PLAN_cat_reference.md) with both states; the caption references `mml12`, `bgezh` with both states; the permuted placebo of `R_ID` with the pipeline state.
- **Measures.** Conf (Definition 1 with each list's own scores), C_b (BC's scores for every list), R_tau. Integrity: EV - BC Conf under `R_ID` with the pipeline state must reproduce the archived +0.0132 to 1e-6.
- **Contrasts** (shared seed-and-user bootstrap, 10,000 draws): EV - BC, Prior-only - BC, EV - Prior-only, Retrieval - BC, on the three measures, under every reference.
- **Reporting rules.**
  - *Attribution:* the share of EV - BC that Prior-only - BC and Retrieval - BC reproduce is reported per measure. If Retrieval - BC is at least as large as EV - BC on two of three measures, the paper attributes the RQ1 effect to replacing BC's ranking with the pool's engagement-oriented ranking, not to value learning.
  - *Direction:* for each reference and state, the RQ1 direction is reported as positive, negative or mixed (signs of intervals excluding zero on the three measures); the paper reports the RQ1 effect as a range over references and states, not as one signed number.

## Part 2: item recency in the test-start positive control
- With histories, seen items, popularity counts and the SVD from training plus validation interactions (as in EXPERIMENT_PLAN_positive_control_v2.md), the AG test (negatives matched on upload week and popularity, `validity_hard.age_pop_auc`) for the SVD-64 control, the MF score, `R_ID`, `mml12`, `bgezh`.
- **Rule.** The test-start verdict is *robust to item recency* if the SVD-64 control's AG lower bound exceeds 0.55 and every reference's AG lower bound is at most 0.55. If the control fails AG, the paper states that the test-start control's advantage is partly item recency and scopes the RQ2 verdict accordingly.

## Execution
Kaggle kernel `muhammadkamrancs/salsarec-kuairec-rq1-rescore-v1`; module `rq1_rescore.py`.
