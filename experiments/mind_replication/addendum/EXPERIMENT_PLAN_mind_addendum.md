# Addendum to EXPERIMENT_PLAN_mind_replication.md: negative control and cold-start test (MIND-small)

Committed before any measure below is computed. Requested by referee report v11 (N1, N3). Data, split, evaluated test impressions, user state at the impression, and the AUC definition (clicked vs shown-not-clicked, per impression, averaged per user, 2,000-draw user bootstrap) are unchanged.

## A1. Negative control for Check 3
- **Scores:** the permuted and Gaussian placebos of R_text (seed 20261216, as in the main run), with the same three-item state.
- **Rule:** a reference that clears the 0.55 bound is credited only if both placebo AUCs have 95% intervals that include 0.5 or lie below the reference's lower bound. Otherwise its AUC is attributed to state construction rather than to text content.

## A2. Cold-start test of the collaborative controls
- **Cold share:** the share of test candidates, and of clicked test candidates, with no click in any history before the validation day.
- **Controls** (SVD-64 history similarity, MF score, co-click score B), recomputed on warm candidates only: candidates with at least one pre-validation click, in impressions that keep at least one warm click and one warm non-click.
- **Rule:** the cold-start explanation is *supported* if the cold share among clicked test candidates exceeds 50% and at least one control's warm-only AUC exceeds its all-candidate AUC by at least 0.05. Otherwise it is *not supported*, and the paper says so.

## Execution
Kaggle kernel `muhammadkamrancs/salsarec-mind-addendum-v1`; module `mind_addendum.py`, which imports `mind_replication.py` unchanged.
