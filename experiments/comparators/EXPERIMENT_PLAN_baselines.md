# Experiment plan: stronger comparators for the per-user gate

Status: pre-registered. Committed before any value of the new arms is computed on real data.
Date: 2026-12-08. Builds on `EXPERIMENT_PLAN_dense_reference.md` (Part B) and `EXPERIMENT_PLAN_common_score.md`. Their gate decisions are reused unchanged.

## Motivation (referee issues M3/M4)
The per-user gate (PU) has so far been compared only with global mixing weights over the same two scorers (IQL, BC). A referee will ask three questions:
1. Does a trivial per-user rule do as well?
2. Does a standard semantic re-ranker reach lower conflict at the same accuracy?
3. Does per-user control still help on top of the most accurate ranker we have?

## Setting (unchanged)
- Frozen models, candidates, splits and seeds as in Part B (10 seeds).
- Reference R_ID (state3, all-MiniLM-L6-v2).
- Measures as in the common-score plan:
  - own-score conflict (Definition 1 with each arm's own scores);
  - C_q (common learned score q);
  - C_b (common BC score b);
  - R_τ (rank-only).
- Violation of a measure: the arm's value exceeds BC's value for the same user by more than 1e-12.

**Integrity check.** For PU, G-conf, G-acc, BC and IQL, per-arm mean own-score conflict and NDCG@10 must match the archived `partB_arm_summary.csv` to 1e-9. If they do not, nothing is reported.

## New arms
1. **PU-bin (binary per-user fallback).**
   - Per user, use the α_max list if its own-score conflict is ≤ that of the user's BC list; otherwise use the BC list.
   - α_max is the Part B value.
   - This is the gate restricted to α ∈ {0, α_max}.
2. **Cal (calibration-style semantic re-ranker).**
   - Scores: s_λ = (1−λ)·q̂ + λ·â over the user's eligible candidates.
   - q̂ is the min–max-normalized IQL score. â is the min–max-normalized reference a_{u,i} (similarity to the user's recent-history state, the same quantity the conflict measures use).
   - λ is taken from the same 0.05 grid as α.
   - **Cal-acc** (primary): λ whose mean validation NDCG@10 is closest to PU's validation NDCG@10. Ties go to the larger λ, which favors the comparator.
   - **Cal-conf** (secondary): smallest λ whose mean validation R_τ is ≤ BC's. If no λ qualifies, λ = 1.
   - Own-score conflict of Cal uses f = s_λ. Because s_λ contains â, it is reported but not used in any contrast. Only the shared measures C_q, C_b, R_τ compare Cal with PU.
   - Note: this is a profile-interpolation re-ranker in embedding space, not the category-KL calibration of Steck (2018). It is the most direct "re-rank toward semantics" control, because it optimizes the very similarity the conflict measures use.
3. **Gate on the strongest ranker (UCB).**
   - UCB is the most accurate published policy on KuaiRec (Table tab:accuracy). The engagement scorer is replaced by UCB, and the gate, the α_max selection rule, G-conf and G-acc are rebuilt with the BC reference unchanged.
   - Arms: UCB (α = 1), PU-UCB, G-conf-UCB, G-acc-UCB.
   - Own-score conflict uses the mixed UCB/BC scores. C_q, C_b and R_τ are shared with all other arms.
   - The same procedure is run on KuaiRand, although UCB is the least accurate policy there.
   - **UCB integrity.** The UCB models were not archived. UCB is refit from the processed training data with the pipeline's `UCBRanker`, which has no randomness. Parameters are chosen deterministically:
     - Candidates are the cross-product of reward_mode ∈ {binary, shaped, explicit} (default weights), lambda_pop ∈ {values found in the run's configuration files, 0.1, 0.05, 0.03, 0.02, 0.015, 0.01, 0.0} and ucb_alpha ∈ {values found, 1.0}.
     - They are tried in that order.
     - The first set whose top-10 lists equal the archived UCB `top_items` for every user of the first seed is taken, and it must then match on every seed.
     - If no set reproduces the archived lists exactly, the UCB family is not reported.
   - This step uses only archived recommendation lists, never test outcomes.

## Primary contrasts
Per dataset, 12 tests, Holm-adjusted; 10,000-draw shared-user bootstrap over seeds and users.

| Family | Contrast | Measures |
|---|---|---|
| F1 | PU − PU-bin | NDCG@10, C_b, R_τ |
| F2 | PU − Cal-acc | C_q, C_b, R_τ |
| F3a | PU-UCB − G-conf-UCB | own conflict, C_b, R_τ |
| F3b | PU-UCB − G-acc-UCB | own conflict, C_b, R_τ |

Secondary (reported, not used for decisions):
- PU − Cal-acc on NDCG@10;
- PU − Cal-conf on all measures;
- PU-UCB − UCB on NDCG@10 and on the shared measures;
- violation rates of every arm under each measure;
- the full Cal λ sweep and UCB α sweep (test means).

## Decision rules for the paper
- **F1.**
  - If PU − PU-bin NDCG@10 is positive with an interval excluding zero (Holm), the graded weight is credited with accuracy beyond the binary rule.
  - Otherwise the paper states that a binary per-user fallback matches the gate, and that the contribution is the per-user reference rule, not the graded weight.
- **F2.**
  - If Cal-acc is lower (better) than PU on at least two of {C_q, C_b, R_τ} with Holm intervals excluding zero, the paper states that a semantic re-ranker achieves lower average conflict at matched accuracy. The gate's distinct property is then restricted to its per-user guarantee, and violation rates are reported.
  - If PU is lower on at least two, the paper states that the gate dominates this re-ranker at matched accuracy.
  - Otherwise the result is reported as mixed.
- **F3.**
  - If PU-UCB − G-acc-UCB on own conflict is negative with the interval excluding zero, per-user control is reported to transfer to the strongest ranker.
  - If α_max = 0 is selected on at least 5 of 10 seeds for a dataset (UCB fails the accuracy rule against BC), F3 is reported but not interpreted for that dataset.

All values are reported regardless of outcome.

## Code
- `comparators.py`: new module. `gate_variants.py`, `dense_reference.py` and `common_score.py` are unchanged.
- Notebook builder: `build_comparators_notebook.py`.
- Tests: `tests/test_comparators.py`.
