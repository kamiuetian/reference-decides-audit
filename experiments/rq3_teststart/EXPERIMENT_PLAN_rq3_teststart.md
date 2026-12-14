# Experiment plan: RQ3 with test-start histories; Check 3 on KuaiRand random exposure

Committed before any measure below is computed. Requested by referee report v14 (IEEE Access), concerns A2 and B4.

## Part 1: RQ3 (gate vs. global mixing, placebo references) with test-start histories (KuaiRec and KuaiRand)

**Why.** The archived RQ3 analysis builds the reference from the last three *training* items for both validation and test lists. Under that state the positive control of Check 3 is at chance; with histories ending at the test start it passes (positive-control v2). This part re-runs RQ3 with the state that passes the control.

- **States.** Validation lists use histories ending at the validation start (last three training items; unchanged). Test lists use histories ending at the test start (last three training-plus-validation items, `validity_hard.with_window(sem, train+val, 3)`). Only the reference changes; the frozen BC and IQL scores, candidate pools, seen-item exclusions and the alpha grid are those of the archived runs, so the test lists at a given (seed, user, alpha) are unchanged.
- **References.** KuaiRec: `R_ID`, `R_cat` (category multi-hot, `cat_reference.make_category_embedding`), and the permuted and Gaussian placebos of `R_ID` (`placebo.make_placebo`, seed 20261209, identical to the archived placebos). KuaiRand: `R_ID`, `R_tag`, and the two placebos of `R_ID`.
- **Pipeline.** `rq3_teststart.run_seed_ts`: the archived `robust_criterion.run_seed` with the validation grids built under the validation-start state and the test grids under the test-start state. Same ten seeds, alpha_max reselection, G-conf and G-acc rules; no calibration arms.
- **Integrity.** BC and IQL test NDCG@10 do not depend on the reference and must equal the archived Part B values to 1e-9.
- **Contrasts.** Per reference: PU - G-conf and PU - G-acc on Conf (`own`), C_q, C_b, R_tau and NDCG@10. Shared seed-and-user bootstrap, 10,000 draws; Holm within each reference.
- **Decision rules.**
  - *State robustness of the gate's advantage* (real references): for each conflict measure, the PU - G-conf and PU - G-acc contrasts are compared with the archived pipeline-state contrasts. The advantage is *state-robust* on a measure if the test-start interval excludes zero with the same sign as in the pipeline state; *state-dependent* otherwise. Reported per reference and measure; the paper reports the count.
  - *Placebo test in the test-start state:* `placebo.decision` with the test-start `R_ID` contrasts as the real effect, on own, C_b and R_tau (the archived rule: reference-agnostic if every placebo effect excludes zero and is at least 75% of the real effect; reference-dependent if every placebo effect includes zero or is below 25%; mixed otherwise). The same rule is also reported on C_q (added here because the shared-score measures become primary).
  - *Cross-evaluation (exploratory, as before):* `cross_eval.py` on the test-start seed files.
- **Accuracy.** The test-start state cannot change the frozen models' NDCG; the paper will state that accuracy matching is between frozen models whose lists are not more accurate than random pool items (Supplement S3), and will not describe it as matched predictive quality.
- **Descriptive (both datasets).** Share of test positives whose item has no training interaction (pipeline split), and the same with training plus validation.

## Part 2: Check 3 on KuaiRand's random-exposure log (global temporal cutoff)

**Why.** KuaiRand's random log records items inserted into users' feeds at random, so the comparison items are exposure-matched by design and not chosen by the production recommender. A global cutoff removes the cross-user future-information channel of the per-user split.

- **Data.** `log_random_4_22_to_5_08_1k.csv` (Kaggle copy of KuaiRand-1K), mapped to processed ids through `users.csv` (user_raw) and `items.csv` (item_raw); at least 95% of random-log users must map, else the part is not reported. Label: the pipeline's positive response (click, long view, like, follow, comment, forward or profile enter, and not hate); a user-item pair exposed more than once is positive if any exposure is.
- **Cutoff.** T = the earliest random-log timestamp. History, popularity counts and the SVD are built only from processed interactions with timestamp < T (all users). Items in a user's pre-T history are excluded from that user's pairs.
- **Item sets.** *Warm* (primary): items with at least one positive interaction before T, so the collaborative control can score them. *All mapped* (secondary).
- **Scorers.** Positive controls: SVD-64 history similarity (last three pre-T items) and the MF score (user factor x item factor), both from `positive_control_v2.svd_factors` on pre-T interactions. References: `R_ID` and `R_tag`, state = last three pre-T items. Negative controls: permuted and Gaussian placebos of each reference. Comparator: log(1 + pre-T popularity).
- **Measure.** Per-user AUC of positives against non-positives among that user's random exposures (users with at least one of each), averaged over users; 95% bootstrap intervals over users (10,000 draws, seed 20261212), and for each scorer the paired difference from the popularity AUC on the same users and pairs.
- **Decision rule** (the paper's Check 3, with exposure matched by design; "exceeds popularity on the same pairs" is operationalized as below).
  - A scorer *passes* if its AUC lower bound exceeds 0.5 and the lower bound of its paired difference from popularity exceeds 0.
  - A negative control is *at chance* if its interval contains 0.5.
  - If neither positive control passes on the warm set, Check 3 on KuaiRand is *inconclusive*.
  - Otherwise a reference *passes* if it passes and both of its negative controls are at chance; it *fails* if it does not pass. If it passes but a negative control is not at chance, it is inconclusive.
  - Secondary (descriptive): the same on all mapped items; whether each AUC lower bound exceeds 0.55.

## Execution
- KuaiRec: Kaggle kernel `muhammadkamrancs/salsarec-kuairec-rq3-teststart-v1` (Part 1).
- KuaiRand: Kaggle kernel `muhammadjamalahmed/salsarec-kuairand-rq3-teststart-v1` (Part 2 first, then Part 1), with the dataset `rajandasguptaml/kuairand-1k-sequential-recommendation-logs` added.
- Module `rq3_teststart.py`; builder `build_rq3_teststart_notebook.py`. Both kernels are designed to finish within Kaggle's 12-hour limit with per-seed checkpoints (archived per-seed times: about 340 s per reference on KuaiRec and 75 s on KuaiRand).
