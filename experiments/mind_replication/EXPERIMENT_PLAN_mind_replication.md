# Experiment plan: text-rich replication of the audit on MIND-small

Committed before any measure below is computed on MIND. Requested by referee report v10 (M4b): one text-rich replication of the coverage, validity (with a passing positive control) and placebo checks, on a different domain and with a deliberately simple pipeline.

## Data
- MIND-small training release (Kaggle `arashnic/mind-news-dataset`, `MINDsmall_train/{news,behaviors}.tsv`). News items have category, subcategory, title, abstract. Each impression row lists the items shown to a user and which were clicked, so shown-but-not-clicked items are exposure-matched negatives.
- **Split by calendar day of the impression.** Test = last day, validation = the day before, training = earlier days. A user's history is the release's `history` field (clicks before the log window, in order) followed by the user's clicks in earlier impressions, ordered by time.
- **Evaluated impressions:** at least 20 shown items and at least one click; lists have K = 10.

## Pipeline (deliberately simple; nothing is tuned on test)
- **BC analogue `B`** (behaviour-cloning-like): co-click transitions. The score of candidate i is the sum over the user's last five clicks h of log(1 + T[h, i]), plus 0.1 log(1 + training popularity of i). T counts consecutive clicks in histories before the validation day.
- **EV analogue `E`** (engagement): log(1 + clicks on i by all users in the 24 hours before the impression).
- **Mixtures.** g_alpha = (1 - alpha) b_hat + alpha e_hat, with min-max normalisation over the impression's candidates. alpha = 0 is the BC list and alpha = 1 the EV list.
- **Per-user gate.** The largest alpha in {0, .1, .25, .5, .75, 1} ∩ [0, alpha_max] whose own-score Conf is at most that of the alpha = 0 list (tolerance 1e-12).
  - alpha_max is chosen on validation: the highest validation NDCG@10 among values whose validation NDCG@10 is at least 99% of BC's.
- **Global weights** (0.05 grid, chosen on validation):
  - G-conf: the largest alpha whose mean validation Conf is at most BC's.
  - G-acc: the alpha whose validation NDCG@10 is closest to the gate's (ties to the larger).

## References
- `R_text`: all-MiniLM-L6-v2 embeddings of "title. abstract" (no category names). The user state is the normalised sum of the last three clicked items before the impression; a(u, i) is the cosine.
- `R_cat`: multi-hot category plus subcategory vectors, same state.
- `R_ret` (retrieval-derived): the R_text cosine if i is among the 200 nearest items to the state over the whole catalogue, zero otherwise.
- Placebos: R_text embeddings permuted across items (`perm`) and i.i.d. Gaussian (`gauss`), seed 20261216.
- **Training-boundary state:** the same references with the state built only from history before the validation day. Secondary; this replicates the stale-state finding.

## Measures
- **Conflict.** Conf (Definition 1 with the list's own mixed scores), C_b (B's scores), R_tau.
  - These are reimplemented and must equal `rga.eval.semantic.semantic_conflict` (Conf) and `dense_reference.kendall_tau_b` to 1e-12 on a test battery before any MIND number is computed.
- **Accuracy.** NDCG@10 against the impression's clicks.
- **Uncertainty.** Every model is deterministic, so the unit is the user. Per-user means of per-impression values, 10,000-draw user bootstrap, two-sided bootstrap p as in the paper, Holm within each family.

## Checks and decision rules
1. **Coverage (Check 1).** Share of evaluated EV and BC lists on which each reference is constant. Pass if at most 5%.
   - RQ1 analogue: EV − BC on the three measures under R_ret, R_text, R_cat and the placebos. Coverage inflation is reported if the R_ret Conf effect exceeds twice the R_text effect in absolute value or differs in sign.
2. **Category validity (Check 2).** V1, the share of an item's ten nearest neighbours (R_text) in its category, over 3,000 random queries, divided by the chance rate (sum over categories of (n_c − 1)/(N − 1), averaged over queries). Pass if the ratio exceeds 3.
3. **Engagement validity (Check 3).** Per-impression AUC of a score for clicked versus shown-not-clicked items, averaged per user.
   - Positive controls (history-based, collaborative): SVD-64 history similarity (item factors of the pre-validation click matrix, same three-item state), the MF score (user · item factor), and the co-click score B.
   - Context only: log recent popularity (E), log training popularity.
   - Rule: a control passes if its lower 95% bound exceeds 0.55. If at least one control passes, a reference passes if its lower bound exceeds 0.55 and fails otherwise; if no control passes, the check is inconclusive.
   - Reported with the impression-time state (primary) and the training-boundary state.
4. **Anchors (Check 4).** Semantic-only and random top-10 lists from each impression's candidates under R_text, on the three measures.
5. **Placebo (Check 5).** Gate − G-conf and Gate − G-acc on Conf, C_b, R_tau and NDCG@10, under R_text and under each placebo, re-selecting alpha_max, G-conf and G-acc per reference. Rule as in the paper, using the conflict contrasts whose real effect is negative and excludes zero:
   - *reference-agnostic* if every placebo effect excludes zero and is at least 75% of the real effect;
   - *reference-dependent* if every placebo effect includes zero or is below 25%;
   - *mixed* otherwise.
   - Cross-evaluation: placebo-gated lists scored under R_text, with the share of impressions above their BC list.

## Execution
- Kaggle kernel `muhammadkamrancs/salsarec-mind-replication-v1`, CPU; module `mind_replication.py`; one run.
- Outputs: per-check JSON and CSV files and a decision record.
