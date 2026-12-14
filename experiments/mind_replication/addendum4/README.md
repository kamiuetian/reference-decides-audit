# Addendum 4 (exploratory)

Requested by referee report v16. It re-runs addendum 3 with per-impression rows saved (`warm_pop_auc.csv.gz`), so that popularity can be paired with the addendum-2 scores in `results/inputs/warm_auc.csv.gz`. Rows align by order and uid (3,509 impressions). The training-popularity AUC reproduces addendum 3 exactly (0.5748). `paired_pop.json` gives the paired user-bootstrap differences (seed 20261216, 10,000 draws). No decision rule was fixed before it; the paper reports it as exploratory.
