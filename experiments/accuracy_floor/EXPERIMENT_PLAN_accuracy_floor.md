# Experiment plan: accuracy floor and candidate-pool ceiling (KuaiRec, KuaiRand)

Committed before any value below is computed. Requested by referee reports v7 (M7) and v9 (N7): the paper's accuracy numbers (BC NDCG@10 0.049 on KuaiRec, 0.009 on KuaiRand) have no floor or ceiling.

## Setting
Same processed splits, test users (all users with test positives), seeds and per-seed candidate files as the gate runs; the pipeline's own `rga.eval.metrics.ndcg_at_k` and `recall_at_k` at K = 10, binary relevance = the user's test items. Training items (`seen`) are excluded from every list. A user without a candidate pool scores 0 on every pool arm, as in the pipeline.

## Arms (no model from the pipeline is used)
- Within the candidate pool: **Random-pool** (uniform, seeded per seed), **MostPop-pool** (training popularity), **CF-pool** (the candidate generator's CF-channel score), **Retrieval-pool** (the merged candidate score), **MF-pool** (SVD-64 user . item score), **Oracle-pool** (test positives in the pool ranked first: the ceiling any re-ranker of this pool can reach).
- Over all unseen items: **Random-global**, **MostPop-global**, **MF-global** (rank-64 truncated SVD of the binary training matrix, user . item).
- Descriptive pool statistics: mean pool size and the mean share of a user's test positives that are in the pool.

## Reporting (descriptive; no decision rule)
Ten-seed means of NDCG@10 and Recall@10 with 95% user-bootstrap intervals (seed-averaged per-user values, 2,000 draws), added as rows to the accuracy table next to the archived BC, EV and Gate values, and the pool ceiling and positive-in-pool share added to the dataset table. The text states where the pipeline's policies sit between the floor arms and the pool ceiling.

## Execution
Kaggle: KuaiRec on `muhammadkamrancs`, KuaiRand on `muhammadjamalahmed` (where its frozen artifacts live). Module `accuracy_floor.py`.
