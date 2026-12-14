# Experiment plan: conflict with a full-coverage semantic reference

Prepared 7 December 2026. Status: **plan only; nothing has been run.**
This plan follows the data audit in `REVIEW_IEEE_ACCESS_20261207.md` §9.

## 1. Problem being fixed

The paper's conflict measure uses the frozen ANN retrieval score as the semantic reference, set to 0 for candidates that ANN did not retrieve.
In SALSARec's own top-10 lists, the reference is identically 0 for 90.2% (KuaiRec) and 99.5% (KuaiRand) of users.
For those lists, "conflict" equals the mean min–max-normalized final score, which is a property of score shape, not of semantics.

Every conflict-based claim therefore needs to be re-established with a reference that is defined for every candidate:
RQ1 amplification, gate reductions, baseline comparisons, and per-user vs. global mixing.

## 2. Saved artifacts the plan reuses (verified in the Kaggle outputs)

| Artifact | Where | Use |
|---|---|---|
| Item embeddings `embeddings.npy` (MiniLM, row order = `items.csv`) | `indices/<ds>/llm-st-all-MiniLM-L6-v2/` | Dense reference |
| Processed splits | `data/processed/<ds>/` | User semantic state (training history only) |
| Per-seed models: `ranker_behavior_cloning`, `ranker_iql`, `ranker_iql_safe`, `ranker_eps`, `ranker_ucb`, `ranker_thompson` | `outputs/<ds>/seed_runs/seed_*/<ref>/m4/models/` | Recompute each policy's final scores |
| Conventional baselines `pop`, `itemknn`, `als`, `bprmf` | `models/<ds>/` | Same |
| Per-user top-10 lists (`top_items`) of every published arm, including the ablation arms | `.../per_user_metrics.csv` | The lists being re-scored |
| Frozen candidate pools | `.../m3/candidates.jsonl` | Gate re-run (Part B) |

Nothing is retrained in Parts A and B.

## 3. New reference and measures (fixed before running)

**Semantic state.** The state is computed exactly as in the paper (Sec. IV-B): the ℓ2-normalized mean of the embeddings of the user's three most recent valid *training* items.
- **Dense reference.** a_{u,i} = cos(e_{s_u}, e_i), defined for every candidate.
- **Sensitivity check.** The same reference computed from the user's whole training history.

**Measures computed on every returned top-10 list:**

| Measure | Definition | Role |
|---|---|---|
| **C_dense** (primary) | Definition 1 with the dense reference. Mean \|N_L(f) − N_L(a)\| over the list. | Replaces the old conflict |
| **R_tau** | (1 − Kendall τ_b between the final-score order and the a-order within the list) / 2 | Rank-based check, free of score shape |
| **S_abs** | Mean a_{u,i} over the list | Absolute semantic closeness to the history; detects "drift" |
| **C_ann** | The paper's original conflict, recomputed | Replay check only |

**Anchors** (computed on the same candidate pools):

- *Semantic-only*: top-10 by a_{u,i}. C_dense should be ≈ 0, and S_abs at its maximum.
- *Random*: seeded random top-10. Gives the uninformative level of each measure.

These anchors show whether a measure behaves as a semantic-agreement measure should.

## 4. Part A: re-evaluate the published policies (primary)

For each seed and each published arm, take the saved top-10 list, recompute that policy's final scores with its saved model, and compute all four measures. The arms are:

- BC, IQL, Safety-IQL/PU;
- ε-greedy, UCB, Thompson sampling, prior-only;
- Pop, ItemKNN, ALS, BPR-MF;
- every ablation arm.

**Integrity gates.** The run stops on any failure.

1. Recomputed C_ann must reproduce the archived per-user `avg_conflict` within 1e-9.
   This proves the score recomputation matches the original run.
2. Recomputed top-10 lists must equal the saved `top_items`.
   For stochastic policies (ε-greedy, Thompson sampling), the saved lists are authoritative.
   If their scores cannot be reproduced, these arms use rank-position scores, as the original evaluator did, and are labelled as such.
3. The embedding row count must equal the length of `items.csv`.

**Questions answered (each pre-specified):**

- **A1 (RQ1 again).** Is IQL − BC on C_dense, R_tau and S_abs positive (more conflict, less semantic closeness)?
- **A2 (gate effect under the new measure).** PU − BC and PU − IQL on C_dense, R_tau and S_abs.
- **A3 (baselines).** The same three measures for every conventional and exploration policy.
- **A4 (ablation mechanism).** Repeat the semantic-retrieval vs. collaborative-retrieval conclusions with C_dense and S_abs.

**Statistics.** Same as the paper: ten seeds, a 10,000-draw shared-user bootstrap, and Holm adjustment within each dataset family.

The family for each dataset is:

- 3 policy contrasts (IQL−BC, PU−BC, PU−IQL) × 3 measures (C_dense, R_tau, S_abs), so 9 outcomes;
- plus the ablation family, kept separate as in the paper.

## 5. Part B: re-gate under the dense reference (extraction-only)

The published gate guaranteed conflict ≤ BC only under the *old* reference.
Part B re-runs the per-user gate with a_{u,i} = cos(e_{s_u}, e_i) as its reference.
It reuses the `gate_variants.py` machinery, adding a reference switch.

**What stays fixed and what is re-selected:**

- Fixed per seed: the frozen models, the validation-selected w_Q and λ_c.
- Re-selected on validation with the paper's rule: α_max, using NDCG non-inferiority.
  The vacuous conflict check is dropped and recorded as such.

**Arms:**

- PU-dense;
- global mixing G-grid@α;
- G-conf and G-acc, selected on validation under C_dense;
- the α_max sweep.

**Outputs:**

- accuracy and C_dense / S_abs for the re-gated SALSARec;
- the per-user vs. global frontier under the dense reference;
- violation rates;
- a Proposition 2 check.

## 6. Part C (later, separate decision): real text

**What the audit found.** MiniLM encoded ID strings: `feat=[…]` on KuaiRec, and author/music/tag IDs on KuaiRand.
Parts A–B fix *coverage*, not *meaning*.

**What Part C would do:**

- **KuaiRec:** encode the Chinese captions and categories (`kuairec_caption_category.csv`, part of the public dataset) with a multilingual encoder, for example `paraphrase-multilingual-MiniLM-L12-v2`.
  Use them **as the evaluation reference only**, so the policies and candidates stay unchanged.
  This needs internet access on Kaggle to download the encoder.
- **KuaiRand:** the dataset has no captions. Semantic claims there must be limited to tag and category similarity, and the paper must say so.

Changing the encoder used *for retrieval* would mean re-running candidate generation and everything after it, which is out of scope here.

## 7. How outcomes change the paper

| Outcome under the dense reference | Paper change |
|---|---|
| A1 and A2 hold (IQL raises C_dense and lowers S_abs; PU reduces C_dense vs. both, with S_abs ≥ BC) | Keep the story. Replace the conflict definition, numbers and figures. Report the ANN-reference results as the original measure, with its sparsity disclosed. |
| A1 holds, A2 holds only after re-gating (Part B) | The method stays, but the published gate was tuned to a sparse proxy. Report the re-gated SALSARec as the method. |
| A1 fails (IQL is not more conflicted under dense semantics) | RQ1's diagnosis is withdrawn. Reframe the contribution as a per-user reference-anchored constraint for any list-level criterion, with conflict as one instance. |
| R_tau or S_abs disagree with C_dense | Report all of them. Make the claims only where the measures agree. |

## 8. Separate issue, not addressed here

KuaiRec positives are all views, and the KuaiRec reward is label + dwell + tail bonus.
Fixing that requires re-labelling (for example watch_ratio ≥ 2) and retraining.
That is a larger decision, taken after Parts A–B.
Until then, the paper's text must describe the labels and reward exactly as they were run.

## 9. Execution

- **Freeze first.** Commit this plan and the code to `exp/dense-reference-v1` before any test measure is computed.
- **Kaggle, CPU, internet off for Parts A–B:**
  - KuaiRec on `muhammadkamrancs`, inputs: R3 outputs plus the code bundle;
  - KuaiRand on `muhammadjamalahmed` through the browser, inputs: R2 outputs plus the code bundle.
- **Estimated runtime per dataset:**
  - KuaiRec: Part A ~1–1.5 h, Part B ~1 h. This is dominated by re-scoring each policy per seed.
  - KuaiRand: ~20–30 min.
- **Local tests first:**
  - synthetic data with the real classes;
  - a C_ann replay against the real `semantic_conflict`;
  - anchors behaving as specified (semantic-only gives C_dense ≈ 0);
  - an end-to-end run of the notebook on a fake layout.
- **Then:** update the paper (definition, Tables IV–IX and XIII, Figs. 4–6 and 10–11, Section VII, and the data description), and re-run the independent review.
