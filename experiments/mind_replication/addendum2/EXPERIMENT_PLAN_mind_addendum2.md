# Addendum 2 to EXPERIMENT_PLAN_mind_replication.md: Check 3 on warm candidates (MIND-small)

Committed before any measure below is computed. Motivation: addendum 1 (dbb2fb2) found that 87% of clicked test items have no pre-validation click, and that on warm candidates the collaborative controls rise above the 0.55 bound (MF 0.590 [0.579, 0.601]; co-click 0.575 [0.563, 0.587]). Check 3 can therefore be decided on warm candidates if the references are measured there too. This study was designed after addendum 1's result was known; the rule below is fixed before the reference values are computed.

## Measures
Same impressions, state, and warm-candidate restriction as addendum 1 (candidates with at least one pre-validation click; impressions keeping at least one warm click and one warm non-click). Per-impression AUC, averaged per user, 2,000-draw user bootstrap, for R_text, R_cat, the permuted and Gaussian placebos of R_text, and again the controls (SVD-64 similarity, MF, co-click B).

## Rule (Check 3 on warm candidates)
- At least one control must have a lower 95% bound above 0.55; otherwise the check is inconclusive.
- A reference then **passes** if its lower bound exceeds 0.55 and both placebo intervals include 0.5 or lie below its lower bound; it **fails** if its lower bound is at most 0.55.

## Execution
Kaggle kernel `muhammadkamrancs/salsarec-mind-addendum2-v1`; module `mind_addendum2.py` (imports `mind_replication.py` unchanged).
