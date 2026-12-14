# Experiment plan: transparent category-overlap reference (KuaiRec)

Committed before any measure under this reference is computed. Requested by referee report v9 (N4) and round 1: rule out that the KuaiRec results under R_ID (MiniLM embeddings of category-ID strings) are tokenizer artifacts.

## Reference
- `R_cat`: each item is the multi-hot vector of its KuaiRec category IDs (`item_features` = `feat=[...]` in the processed `items.csv`), rows in `item_id` order. The pipeline L2-normalizes rows and builds the user state as the normalized sum of the last three training items, so a(u,i) is the cosine (Ochiai) overlap between the item's category set and the user's recent category profile. No language model, no tokenizer. Items with no category get a zero vector (count reported).
- Pipeline: `robust_criterion.run_seed` with the same frozen models, seeds, candidate pools and validation rules (alpha_max reselection, G-conf, G-acc) as the placebo study; no Cal arms. Integrity: BC and IQL NDCG@10 must equal the archived Part B values to 1e-9.

## Measures and decision rules (all on KuaiRec, ten seeds, shared seed-and-user bootstrap, 10,000 draws)
- **Q1, coverage (check 1).** Constant-list share (R_tau undefined) for BC, EV (alpha=1 grid list), Gate (PU), G-conf, G-acc. Pass if <= 5% for every arm; otherwise conflict claims under R_cat are restricted to non-constant lists and reported as partial.
- **Q2, RQ1 under R_cat.** EV - BC on Conf, C_b, R_tau. *Reproduced* if the interval excludes 0 with a positive sign on at least two of three measures; *reversed* if negative on at least two; otherwise *not reproduced*.
- **Q3, RQ3 under R_cat.** Gate - G-conf and Gate - G-acc on Conf, C_b, R_tau, NDCG@10 (`robust_criterion.contrasts`, Holm within the family). The gate's advantage *holds* if the conflict effect is negative with the interval excluding 0 on at least two of three measures for both comparators.
- **Q4, placebo comparison (descriptive).** Q2 and Q3 effects next to the same effects under the permuted and Gaussian placebos (existing placebo seed files).

## Execution
- Kaggle kernel `muhammadkamrancs/salsarec-kuairec-catref-v1`; local analysis `cat_reference_analysis.py` on the downloaded seed files.
