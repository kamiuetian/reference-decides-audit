# Validity hardening of the history-predictiveness result (KuaiRec)

Committed before any measure below is computed. The question: is "caption similarity to recent history is anti-predictive of what users view and like" a property of the data, or an artefact of the pipeline, the history window, item age, or video duration? Requested by independent review v7 (M3).

## References
- `minilm_id` (R_ID).
- `mml12` and `bgezh` (caption references, as in the main study).
- **Positive control `svd64`:** item factors from a rank-64 truncated SVD of the binary training user–item matrix (`scipy.sparse.linalg.svds`, fixed `v0` seed 20261210), scaled by the square root of the singular values. It is built from training interactions only, so it uses no test information.

## Measures
All are per-user AUCs with 2,000-draw user bootstrap 95% intervals, using the existing code in `pop_matched.auc_suite` and `placebo.small_matrix_auc`.
- **R:** test positives vs 50 random unseen items.
- **A:** test positives vs popularity-matched unseen items (±25 popularity ranks).
- **B:** first test item only vs popularity-matched items (gap-free).
- **AG (new):** test positives vs negatives matched on upload week **and** popularity. For each positive, candidates come from the same upload-week bin, take the ±25 nearest by training count, and exclude seen and positive items. Reported with the log-popularity AUC and the upload-day AUC of the matched pairs as balance checks. Run only if `item_daily_features.csv` with `upload_dt` is found in the inputs; otherwise it is reported as unavailable.
- **SM:** the original fully observed small-matrix AUC (liked: watch ratio ≥ 2; rejected: < 0.5).
- **SMD (new):** the duration-stratified small-matrix AUC.
  - Bins: small-matrix items in deciles of `video_duration`.
  - Liked: watch ratio ≥ the bin's 80th percentile. Rejected: ≤ the bin's 20th percentile.
  - Per-user AUC of liked vs rejected, excluding training items.
  - Reported with the log-duration AUC as a balance check.
- **History windows:** the user state is the normalized sum of the last 1, 3, 10, or all training items. R, A, and B are computed for every window. AG, SM, and SMD use window 3, the paper's state.

## Decision rules
- **D1, positive control.** The pipeline detects predictive signal if `svd64` at window 3 has a lower 95% bound > 0.55 on both R and A. If D1 fails, the paper must not claim anti-predictiveness; it may only state that history similarity was not shown to be predictive.
- **D2, caption anti-predictiveness.** For each caption reference (`mml12`, `bgezh`), the anti-predictive claim holds in a condition if the upper 95% bound is < 0.5. The claim is reported as **robust** if it holds for both caption references in all of:
  - R and A at all four windows;
  - AG (if available);
  - SMD.

  Otherwise the paper restricts the claim to the conditions where it holds and names the ones where it fails.
- **D3, category-ID reference (`minilm_id`).** Reported descriptively under the same conditions; no claim depends on it.

## Execution
- Kaggle kernel `muhammadkamrancs/salsarec-kuairec-validity-hard-v1`. Inputs are the same as the real-text study. No model, list, or gate result is touched.
- Local: `validity_hard_decision.json` is computed from the kernel output by `validity_hard.decide`.
