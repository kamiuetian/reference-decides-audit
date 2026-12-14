# Experiment plan: popularity-matched history-predictiveness test (V2-pop)

**Status:** pre-registered. Committed before any value of the new tests is computed.
**Date:** 2026-12-08. Addresses referee issue M4 on V2 in `EXPERIMENT_PLAN_real_text_reference.md`.

## Motivation
V2 compared a user's held-out test positives with *random unseen* items. On both platforms, consumption is popularity-skewed, while random unseen items come mostly from the long tail. If popular items are semantically generic, they look *less* similar to a specific history. An AUC below 0.5 could then reflect popularity, not semantics. In addition, the original "positives" are the whole test window (the last 20% of each user's timeline), not the next item.

## What is computed (test split, frozen embeddings, state as in the paper)
For each user, positives are the test items that are unseen in training and have an embedding.

- **Popularity rank.** Items are ranked by training interaction count, with ties broken at random (fixed seed).
- **Popularity-matched negatives.** For each positive, draw max(1, ⌈50/|pos|⌉) items from the items within ±25 popularity ranks of it (a symmetric window, truncated at the ends of the ranking). They must be unseen by the user and not positives.
- *Pre-run amendment, made before any real-data value was computed:* the first draft used 10 quantile bins. The synthetic unit test showed that this leaves popularity imbalanced within the top bin (P2 = 0.59), A shifted ±100-rank window also failed (P2 = 0.66), because positives concentrate at the head of the ranking. The symmetric ±25-rank window passed (P2 = 0.52) and is the rule used. All three rules were evaluated only on synthetic data.

Per-user AUC variants (mean over users, 95% bootstrap CI over users, 2,000 draws):

| ID | Score | Positives | Negatives |
|---|---|---|---|
| **A (primary)** | cos(state3, item) | all test positives | popularity-matched |
| B | cos(state3, item) | first test item only (next item) | popularity-matched |
| C | cos(profile, item) (mean of all training items) | all test positives | popularity-matched |
| R | cos(state3, item) | all test positives | random unseen (re-drawn; comparable to original V2) |
| P1 | log(1 + training count) | all test positives | random unseen (strength of the popularity confound) |
| P2 | log(1 + training count) | all test positives | popularity-matched (matching check; expected ≈ 0.5) |

**References.**
- KuaiRec: minilm_id (R_ID), mml12, bgezh (caption text).
- KuaiRand: minilm_id (R_ID), tags.

## Hypotheses and decision rules
- **H-confound:** P1 > 0.5 and A > R for every reference, i.e. popularity depresses the original V2.
- **Validity (unchanged threshold):** a reference passes V2-pop if the lower 95% bound of A exceeds 0.55.

Reporting rule for the paper:
- If A's interval lies above 0.5 for a reference, "anti-predictive" is withdrawn. The text then states that history similarity is weakly predictive once popularity is controlled, with the value.
- If A's interval includes 0.5 or lies below it, the paper states that history similarity has no predictive value beyond popularity.

All variants are reported regardless. The matching check P2 must lie in [0.45, 0.55]; otherwise the matching is reported as inadequate and A is not interpreted.

No model, list or gate result changes; this concerns only the validity test.

## Code
`pop_matched.py`, notebook builder `build_pop_matched_notebook.py`, tests `tests/test_pop_matched.py`.
