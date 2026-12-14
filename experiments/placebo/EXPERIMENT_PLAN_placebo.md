# Experiment plan: placebo references and fully observed validity

Committed before any placebo or small-matrix measure is computed. The study answers two issues from the v4 independent review.

## Questions
- **R1 (review issue 1).** Is the per-user gate's advantage over global mixing a property of the semantic reference, or of per-user vs. global constraint under *any* reference?
- **R4 (review issue 4).** Is the KuaiRec "anti-predictive" history-similarity result an artifact of exposure? Every logged big-matrix view counts as a positive.

## Part 1: placebo references (KuaiRec and KuaiRand)
- **Placebos** (`placebo.make_placebo`, seed 20261209), both built from the R_ID embedding file of each dataset:
  - `perm`: the R_ID embedding rows permuted across items. Geometry and ties are the same; the item-to-vector mapping is destroyed.
  - `gauss`: i.i.d. N(0,1) vectors of the same shape.
- **Pipeline.** Each placebo is a reference for `robust_criterion.run_seed` with the same frozen models, seeds (101 … 1087), candidate pools, validation rules (α_max reselection, G-conf, G-acc) and no Cal arms.
- **Integrity.** BC and IQL NDCG@10 do not depend on the reference and must equal the archived Part B values to 1e-9.
- **Family P (per placebo, per dataset; Holm within each).** PU − G-conf and PU − G-acc on {own, c_b, r_tau, ndcg@10}. Shared-user bootstrap, 10,000 draws.
- **Comparison.** The real-reference effects of the same contrasts are computed with the same `robust_criterion.contrasts` call on the archived robust-criterion R_ID seed files (results_robust_*_v1/rid).
- **Decision rule** (`placebo.decision`). This uses the conflict contrasts whose real-reference effect is negative.
  - *Reference-agnostic:* every placebo effect excludes 0 and is at least 75% of the real effect. The paper then states that the gate's advantage over global mixing is a property of per-user constraint, not evidence about semantics. The semantic claims rest only on the measurement and validity sections.
  - *Reference-dependent:* every placebo effect either includes 0 or is below 25% of the real effect. The paper then states that the advantage requires an informative reference.
  - *Mixed:* any other outcome. Report per measure.
- **Descriptive (not tested).** Per-arm conflict levels under placebo vs. R_ID; whether any policy is less conflicted under R_ID than under the placebos.

## Part 2: fully observed validity (KuaiRec small matrix)
- **Data.** KuaiRec's small matrix (users × items fully observed) is mapped to processed ids. Items in the user's training history are excluded.
- **Labels.** Liked = watch ratio ≥ 2; rejected = watch ratio < 0.5. Every item was shown to the user, so the label reflects the user's response, not the platform's exposure decision.
- **Measure.** Per-user AUC of history similarity (state3) for liked vs. rejected, for minilm_id (R_ID), mml12 and bgezh. Bootstrap CI over users, 2,000 draws. Confound check: the same AUC for log training popularity.
- **Decision rule.**
  - If all three encoders' CIs lie below 0.5, the anti-predictive statement holds under full observation.
  - If all lie above 0.5, the big-matrix anti-predictive result is attributed to exposure and the statement is withdrawn. The paper then reports that history similarity predicts liking under full observation.
  - Otherwise, report per encoder and restrict claims accordingly.

## Outputs
- Kaggle: `results/<ds>/{perm,gauss}/…` (arm_summary, primary_contrasts, seeds) and `small_matrix_v2.json` (KuaiRec).
- Local, after download: `placebo_decision.json`, from `placebo.decision` applied to the Kaggle contrasts and the R_ID contrasts recomputed from the archived seed files.
