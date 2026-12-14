# Experiment plan: repaired positive control for engagement validity (KuaiRec)

Committed before any measure below is computed. Requested by referee report v9 (N2): the SVD positive control of the validity-hardening study (cd72b5a) failed D1, but it gives 13.6% of items a zero vector, uses a history window that ends at the training boundary, and is a similarity-to-history construction rather than a model score.

## Instrument (unchanged)
`pop_matched.auc_suite`: per-user AUC of a score for held-out positives against 50 random unseen items (R) and against unseen items within +-25 popularity ranks (A); 2,000-draw user bootstrap. **Negative pool (made explicit):** items not in the user's history set (`seen`) and not among the user's held-out positives; in the main split, validation views are not in `seen` and may be drawn as negatives.

## Controls
- `svd64`: item factors of a rank-64 truncated SVD of the binary history matrix; score = cosine of the item with the normalized sum of the last three history items (as in cd72b5a).
- `mf`: model score of the same SVD, user factor . item factor (no history window).

## Variants
- **V-warm (A1):** positives and negatives restricted to items with at least one history interaction (no zero vectors). Controls `svd64`, `mf`; references `minilm_id`, `mml12`, `bgezh` at window 3.
- **V-mf (A1):** `mf` on all items (main split).
- **V-teststart (A2):** history = training plus validation interactions, so the window ends at the test start; `seen`, popularity counts and the SVD are built from training plus validation. Controls `svd64`, `mf`; references `minilm_id`, `mml12`, `bgezh` at window 3.
- **V-holdout, sanity (A2):** within the training period only, 20% of each user's training interactions (users with at least 5) are held out at random (seed 20261215) as pseudo-test positives, and history, `seen`, counts and the SVD use the remaining 80%. Controls `svd64`, `mf`. This variant has no temporal drift and checks whether the instrument can detect signal at all.
- **Completion of cd72b5a (A1):** `bgezh` at the all-history window, AG, SM and SMD, as pre-specified there.

## Decision rules
- **S (sanity).** The instrument is sensitive if, in V-holdout, `svd64` or `mf` has a lower 95% bound > 0.55 on both R and A. If S fails, the paper states that the instrument did not detect a known signal and reports Check 3 as not operable on this data.
- **P (fair control on the real split).** A control passes in a variant if its lower bound is > 0.55 on both R and A. Variants considered: V-warm, V-mf, V-teststart.
  - If a control passes in some variant, the references are judged in that variant: a reference **fails** engagement validity there if its A lower bound is <= 0.55, and **passes** if > 0.55. The paper then reports a decided engagement-validity result for the references (in either direction) and names the variant.
  - If no control passes in any variant, the "untestable in this split" verdict stands and is reported as robust to warm items, a model score, and a window ending at the test start.

## Execution
Two Kaggle kernels on `muhammadkamrancs` (A1: warm, mf, bgezh completion; A2: test-start, holdout), results written after every suite. Local decision: `positive_control_v2.decide`.
