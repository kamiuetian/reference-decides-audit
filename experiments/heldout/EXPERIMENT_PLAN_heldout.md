# Experiment plan: held-out outcomes for the per-user gate (method track, option 1)

Committed before any measure below is computed. Question: does the per-user gate (PU) improve an outcome it does **not** select on, more than global mixing and more than a gate run on a placebo reference? If it does not, the method track needs option 2 or 3 (see paper/method_v1/METHOD_TRACK_PLAN.md).

## Design
- **No retraining.** Every policy is a per-user choice of mixing weight α on the fine grid FG (0, 0.05, …, 1). The list at a given (seed, user, α) is identical across runs (BC/IQL scores replay-verified), so any outcome can be looked up per (seed, user, α).
- **Arms.** All arms come from the existing runs (`results_robust_*_v1`, `results_placebo_kuairec_v1`):
  - PU: own-score gate on R_ID.
  - G-acc and G-conf: global weights selected on validation.
  - PU-perm and PU-gauss: the own-score gate's α under the permuted and Gaussian placebo references.
  - BC, for reference.
- **Statistics.**
  - Paired contrasts over users, shared-user bootstrap with 10,000 draws (`robust_criterion.contrasts`).
  - Holm adjustment within the primary family.
  - Direction: lower is better for conflict and KL; higher is better for NDCG and liked share.

## Outcomes
**Primary family:** PU vs G-acc and PU vs each placebo gate.
1. **K1, KuaiRec strict NDCG@10.** Positives are test views with watch ratio ≥ 2 (`real_text.strict_test_positives`).
2. **K2, KuaiRec liked share in the fully observed small matrix.** For users in the small matrix, the share of list items with watch ratio ≥ 2 among list items that have a small-matrix label. Users with no labeled list item are excluded; their count is reported.
3. **K3, KuaiRec R_τ under the bge caption reference** (R_text, `BAAI/bge-small-zh-v1.5`, history state as in the main study).
4. **L2a, KuaiRand R_τ under R_tag for the R_ID gate.** PU and G-acc come from the R_ID run, with their lists scored under R_tag. No KuaiRand placebo is available locally, so this outcome is tested against G-acc only.

**Secondary (reported, not decisive):**
- **L1, KuaiRec category calibration (KL).** PU vs PU-perm and PU-gauss. PU vs G-acc is already known (+0.017, worse).
- **K3b, KuaiRec own-score conflict and C_b under bge; R_τ under the multilingual caption reference.**
- **L2b, KuaiRand own-score conflict and C_b under R_tag for the R_ID gate,** and the reverse: the R_tag gate scored under R_ID.
- **Accuracy check: NDCG@10 for every contrast.**

## Decision rule
- **Supported outcome.** A primary outcome is *supported* if all of these hold:
  - PU beats G-acc, Holm-adjusted p < 0.05;
  - PU beats every available placebo gate, Holm-adjusted p < 0.05;
  - PU's NDCG@10 is not lower than G-acc's by more than 1% of G-acc's mean (lower 95% bound of the difference).

  L2a can at most be *partly supported*, because no placebo is available for it.
- **Method claim.** The method claim ("the gate improves an outcome it does not select on") holds if at least one of K1–K3 is supported. If only L2a is partly supported, the result is reported as weak evidence and the track moves to option 2.
- **Failure.** If no primary outcome is supported, the method track does not claim held-out benefits. The negative result goes into the audit paper.

## Execution
- **Local part (L1, L2a, L2b):** `experiments/heldout/heldout_local.py` on the downloaded seed files.
  - Integrity: NDCG@10 at the same (seed, user, α) must agree across the KuaiRand R_ID and R_tag runs to 1e-9.
- **Kaggle part (K1–K3):** a notebook computes the per-(seed, user, α) outcome grids for the ten KuaiRec seeds from the frozen models. Lookups and contrasts are then run locally.
  - Integrity: NDCG@10 at every (seed, user, α) must equal the R_ID run's value to 1e-9.

## Outputs
`experiments/heldout/results_*`, with one decision JSON per part.
