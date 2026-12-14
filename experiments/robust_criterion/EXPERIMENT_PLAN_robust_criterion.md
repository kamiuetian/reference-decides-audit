# Experiment plan: shared-criterion gate, category calibration, KuaiRand tags, strict-label V2

Status: pre-registered. Committed before any value of the new measures or arms is computed on real data.
Date: 2026-12-09. Responds to referee report v3 (issues M1, M2, M5). Frozen models, candidates, splits and seeds are those of Part B (`EXPERIMENT_PLAN_dense_reference.md`).

## Motivation
- **M1.** The gate is clearly best only on own-score conflict (Definition 1 with each policy's own scores), and that measure is partly an artifact of score shape. Does per-user protection hold when the gate tests a criterion that is shared by all policies? Does the gate improve an interpretable, reference-independent semantic outcome?
- **M2.** On KuaiRand the ID-string reference carries almost no semantic signal. Does the control result replicate under the tag reference, the only KuaiRand reference with above-chance history AUC?
- **M5.** The KuaiRec V2 result uses every-view positives. Does it hold for strict positives (watch ratio ≥ 2)?

## Integrity check (unchanged)
For the R_ID runs on both datasets, per-arm mean own-score conflict and NDCG@10 of PU, G-conf, G-acc, BC and IQL must match the archived `partB_arm_summary.csv` to 1e-9. If they do not, nothing from that run is reported.

## Part 1: shared-criterion gate (both datasets, R_ID)
- The gate of Eq. (2) is re-run with the criterion replaced. Instead of own-score conflict, the gate tests:
  - **PU-Cb:** C_b, Definition 1 with the BC score b as f for every list;
  - **PU-Rτ:** R_τ.

  In both cases the gate admits the largest α ∈ 𝒜(α_max) whose list does not exceed the user's BC list on that criterion. Users without a reference fall back to BC.
- **α_max for each variant:** selected by the paper's validation accuracy rule (`dense_reference.reselect_alpha_max` logic, with the gate criterion substituted).
- **Global baselines for each criterion X ∈ {C_b, R_τ}:**
  - G-conf-X: the largest α on the 0.05 grid whose mean validation X is ≤ BC's.
  - G-acc-X: the α whose validation NDCG@10 is closest to that of PU-X.
- **Outcomes:** NDCG@10, own-score conflict, C_q, C_b, R_τ and the per-user violation of each, as in the common-score plan.

## Part 2: category calibration outcome (KuaiRec, R_ID)
- **Categories:** each item's first-level category comes from `kuairec_caption_category.csv`. Items without one are excluded from both distributions.
- **History distribution p_u:** the category distribution of the user's distinct training items.
- **List distribution q_L:** the category distribution of the top-10 list.
- **Miscalibration:** KL(p_u ‖ q̃_L), with q̃ = (1−β)q_L + βp_u and β = 0.01, following Steck's calibrated recommendations.
- **Calibration violation:** KL(list) > KL(user's BC list) + 1e-12.
- KL is computed for every arm of Parts 1 and 3, for PU-bin, and for the semantic re-ranker sweep (descriptive).
- The reference is not used, so this outcome is independent of a_{u,i}.

## Part 3: KuaiRand under the tag reference
- The full Part B and common-score analysis is repeated on KuaiRand with R_tag (multi-hot tag cosine; state3 history state) as both gate reference and evaluation reference.
- PU-tag (gate with own-score conflict under R_tag), with α_max re-selected by the accuracy rule, is compared with G-conf-tag and G-acc-tag.
- There is no archive for this reference. Validity rests on the R_ID integrity check in the same run.

## Part 4: strict-label V2 (KuaiRec)
- Positives are test views with raw watch ratio ≥ 2 (`real_text.strict_test_positives`).
- For R_ID and both caption encoders (multilingual MiniLM-L12, bge-small-zh) the notebook computes:
  - V2 against random negatives (`real_text.history_auc` logic);
  - V2-pop against popularity-matched negatives (`pop_matched.auc_suite`, variant A, ±25 ranks).
- The matching check P2 must lie in [0.45, 0.55]; otherwise variant A is not interpreted.

## Primary contrasts
Shared-user bootstrap with 10,000 draws over seeds and users; Holm adjustment within each family.

| Family | Run | Contrasts | Measures | Tests |
|---|---|---|---|---|
| F1 | each dataset, R_ID | PU-Cb − G-conf-Cb; PU-Cb − G-acc-Cb | C_b, R_τ, NDCG@10 | 6 |
| F2 | KuaiRec, R_ID | PU − G-conf; PU − G-acc; PU-Cb − G-conf-Cb; PU-Cb − G-acc-Cb | KL | 4 |
| F3 | KuaiRand, R_tag | PU − G-conf; PU − G-acc | own conflict, C_b, R_τ; plus NDCG@10 for PU − G-conf | 7 |

Holm families:
- **KuaiRec:** F1 and F2 together (10 tests).
- **KuaiRand R_ID:** F1 (6 tests).
- **KuaiRand R_tag:** F3 (7 tests).

Secondary (reported, not used for decisions):
- the PU-Rτ family on the same measures;
- PU-bin and Cal-sweep KL;
- violation rates of every arm on every measure;
- PU − BC and PU − IQL on all measures;
- the strict-label V2 values.

## Decision rules for the paper
- **F1 (per dataset).**
  - If PU-Cb is lower than both G-conf-Cb and G-acc-Cb on C_b and on R_τ (Holm intervals excluding zero), and PU-Cb − G-conf-Cb on NDCG@10 has an interval that includes zero or lies above it, the paper states that per-user protection holds on a criterion shared across policies.
  - Otherwise the paper states that per-user protection is specific to the own-score criterion for that dataset.
- **F2.**
  - If PU and PU-Cb both have lower KL than their matched global baselines (intervals excluding zero), the paper reports that the gate improves category calibration.
  - If either is higher (interval excluding zero), the paper reports that the gate does not improve category calibration.
  - Otherwise the result is reported as mixed.
- **F3.**
  - If PU-tag is lower than both G-conf-tag and G-acc-tag on own conflict and on at least two of {C_b, R_τ}, the KuaiRand control result is reported as replicating under a semantically informative reference, and may be stated in the abstract.
  - Otherwise KuaiRand remains a demonstration of the mechanism only.
- **Strict V2.**
  - If every encoder's strict V2 and V2-pop intervals lie below 0.5, the "anti-predictive" statement is extended to strict positives.
  - If any interval includes or exceeds 0.5, the statement is restricted to every-view positives and the strict values are reported.

All values are reported regardless of outcome.

## Code
- `robust_criterion.py`: new module. `gate_variants.py`, `dense_reference.py`, `common_score.py`, `real_text.py` and `pop_matched.py` are unchanged.
- Notebook builder: `build_robust_notebook.py`.
- Tests: `tests/test_robust_criterion.py`.
