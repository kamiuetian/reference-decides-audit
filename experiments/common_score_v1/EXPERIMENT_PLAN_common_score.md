# Experiment plan: common-score re-analysis of the re-gated policies (Part B)

Status: pre-registered. Committed before any test-split value of the new measures is computed.
Date: 2026-12-08. Follows `EXPERIMENT_PLAN_dense_reference.md` (Part B), whose gate decisions are reused unchanged.

## Motivation (referee issue M1)
Definition 1 computes a list's conflict from *that policy's own* min–max-normalized scores. So BC, PU, G-conf and G-acc are each scored with a different function f. A difference in conflict therefore mixes two things: which items each list contains, and how each policy spreads its scores over them. This plan tests whether the Part B advantage of per-user gating (PU) over global mixing survives when every list is scored with the **same** function, or with a rank measure that ignores score values.

## What is unchanged
The following are reproduced exactly as in Part B under the dense reference R_ID (state3, all-MiniLM-L6-v2):
- the frozen models and the val/test grids;
- the gate, using its own-score conflict;
- the selection of α_max, G-conf and G-acc.

No model, selection rule or list changes.

**Integrity check.** For PU, G-conf, G-acc, BC and IQL, per-arm mean own-score conflict and NDCG@10 must match the archived `partB_arm_summary.csv` to 1e-9. If they do not, no new measure is reported.

## New evaluation measures (test split, top-10 list L chosen by each arm)
- **C_q**: Definition 1 with f = the normalized fused learned score q, shared by all arms.
- **C_b**: Definition 1 with f = the normalized BC score b, shared by all arms.
- **R_τ**: (1 − Kendall τ_b(K − position, a))/2. Rank-only; scores are not used.

For each measure M there is also a per-user violation indicator: M(L_arm) > M(L_BC) + 1e-12. Under these measures PU is *not* guaranteed zero violations; that is part of the test.

## Hypotheses and contrasts
Primary family, per dataset, Holm-adjusted over 6 tests:
- PU − G-conf on {C_q, C_b, R_τ}
- PU − G-acc on {C_q, C_b, R_τ}

The KuaiRand G-conf arm equals IQL (α = 1 on every seed), as before.

- H1 (KuaiRec): PU − G-conf < 0 on C_q and on R_τ, with the 95% shared-user bootstrap interval excluding zero after Holm adjustment.
- H2 (KuaiRec): the same for PU − G-acc.
- KuaiRand is reported with the same family. No directional prediction is made, because own-score conflicts were already indistinguishable there.

Secondary (reported, not used for the decision): PU − BC and PU − IQL on all three measures; violation rates under each measure for PU, G-conf and G-acc.

Statistics: 10 seeds, 10,000-draw shared-user bootstrap (seeds and users resampled jointly), as in Part B.

## Decision rule for the paper
- **H1 holds on both C_q and R_τ:** the per-user control advantage is reported as robust to score shape.
- **H1 holds on only one, or on neither:** the paper restates the control claim as specific to the own-score criterion and reports these results as a limitation.

Either way, all values are reported.

## Code
`common_score.py` (new module; `dense_reference.py` and `gate_variants.py` are unchanged), notebook builder `build_common_score_notebook.py`, tests `tests/test_common_score.py`.
