# Experiment plan (option 1): a real-text semantic reference for KuaiRec

Prepared 7 December 2026. Status: **plan only; nothing has been run.**
This plan follows the data audit (`REVIEW_IEEE_ACCESS_20261207.md` §9) and the dense-reference run, `EXPERIMENT_PLAN_dense_reference.md`.
The KuaiRand dense-reference results are in. The KuaiRec run is pending; this plan does not depend on its outcome.

## 1. Why

The published "language-model semantics" were MiniLM encodings of ID strings: `feat=[…]` on KuaiRec, and author/music/tag IDs on KuaiRand.
On KuaiRand, every policy, and also a random list, has semantic closeness of about 0.967 to the user's history.
The semantic signal is therefore close to empty, and conflict measured against it cannot test the thesis question:
does engagement-driven RL conflict with language-model semantics?

KuaiRec ships real item text, mostly Chinese:

- captions;
- cover text;
- topic tags;
- three-level category names.

This plan rebuilds the semantic reference from that text and re-tests every conflict claim.

**No retraining.** The text embeddings serve **only as the evaluation and gating reference**.
The policies, candidate pools and fitted models are the published ones, so any change is attributable to the reference alone.

## 2. Data

| Source | Use | Provenance check (before use) |
|---|---|---|
| `kuairec_caption_category.csv` (`video_id`, `manual_cover_text`, `caption`, `topic_tag`, first/second/third-level category names) | Item text | Third-party Kaggle re-upload: `rajandasguptaml/kuairec-fully-observed-recommendation-dataset`. In-notebook checks: it must cover all 9,958 processed items by `item_raw = video_id`. Category IDs must agree with the official `item_categories.csv` from `arashnic/kuairec-recommendation-system-data-density-100`, the copy used by the published runs. Where possible, verify it byte-for-byte against the official KuaiRec 2.0 release; that needs internet in the notebook. |
| `big_matrix.csv` (`watch_ratio`) | Stricter positives for C4 | The same file the published runs used. |
| Published outputs (R3, candidate-ablation R2) | Lists, models, candidate pools | As in the dense-reference run. |

**KuaiRand has no item text.** The paper will say so.
For KuaiRand only, the semantic reference becomes **tag overlap** (Jaccard similarity between an item's tags and the user's recent tags), labelled as a category reference and not a language reference.

## 3. Steps

### C1. Text embeddings (KuaiRec)

**Item text.** Item text = `caption` + `manual_cover_text` + `topic_tag` + category names (levels 1–3), joined with " | ".
Empty fields are dropped; the item ID is never included.

**Encoders.** Embeddings are ℓ2-normalized and saved in `items.csv` row order.

- *Primary:* `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (multilingual, 384-d, comparable in size to the published MiniLM).
- *Sensitivity:* `BAAI/bge-small-zh-v1.5` (Chinese-specific).

The notebook needs internet once, to download the encoders. Encoding ~10k items on CPU takes minutes.

### C2. Validity gate (pre-specified; the study stops here if it fails)

The new reference must carry semantic signal that the ID-string reference did not.
Each test is computed for the new encoders and for the published MiniLM-ID embeddings.

| Test | Pass criterion |
|---|---|
| **V1. Category coherence:** share of each item's 10 nearest neighbours that share its first-level category, against the share expected by chance | Lower 95% bound of (precision − base rate) > 0, and precision ≥ 2× the base rate |
| **V2. History predictiveness:** AUC of cos(user state, item) for held-out *test positives* vs. random unseen items, per user, averaged | AUC lower 95% bound > 0.55 |
| **V3. Separation:** semantic closeness of the semantic-only anchor minus that of the random anchor, on the published candidate pools | Clearly larger than under the MiniLM-ID reference: no overlap of the seed-level ranges |

**Decision rule.**

- If the primary encoder fails the gate but the sensitivity encoder passes, the sensitivity encoder becomes primary. This switch is recorded.
- If both fail, the semantic question cannot be tested on this data. The report says so, and the paper is reframed (option 2 or 3).

### C3. Re-run Parts A and B with the text reference

Use the already-committed `dense_reference.py`, pointing it at the new embeddings file.
The user state is the paper's own: the mean embedding of the last three training items.

- **Part A.** Re-score every published arm's saved top-10 lists. Measures:
  - conflict (score-based and rank-based);
  - Kendall-τ rank disagreement;
  - semantic closeness;
  - anchors.

  The pre-specified family is IQL−BC, Gate−BC and Gate−IQL × {conflict, τ, closeness}, Holm-adjusted.
  The ablation family is separate.
- **Part B.** Re-run the per-user gate under the text reference:
  - α_max re-selected on validation using the paper's NDCG rule;
  - single-weight comparators G-conf and G-acc;
  - the α_max sweep and the violation rate.
- **Sensitivity.** Part A only, with the second encoder.

### C4. Accuracy under stricter KuaiRec positives (no retraining)

The published models were trained with every view as a positive. As a robustness check, re-evaluate the saved top-10 lists of all arms.

- The test positives become test-period events with `watch_ratio ≥ 2`. This is the common KuaiRec convention; 1.0 is a sensitivity value.
- Report NDCG@10 and Recall@10 for BC, IQL, the gate, the re-gated gate, the baselines and the ablations.

This shows whether the accuracy ordering depends on counting every view as relevant.

## 4. Hypotheses (fixed now)

- **H-T1 (RQ1).** Under the text reference, IQL − BC conflict is > 0 and IQL − BC semantic closeness is < 0.
  In words: engagement-value learning moves lists away from the semantics of the user's history.
- **H-T2 (RQ2, published gate).** Gate − IQL conflict is < 0.
- **H-T3 (RQ2, re-gated).** Under the text reference, the re-gated SALSARec:
  - has zero per-user violations, while IQL and the conflict-matched single weight have positive violation rates;
  - is no worse than IQL in NDCG by more than 1% of IQL's NDCG (descriptive check).
- **H-T4 (accuracy robustness).** The ordering IQL ≥ Gate ≥ BC in NDCG@10 holds under watch_ratio ≥ 2 positives.

## 5. How results map to the paper

| Outcome | Paper |
|---|---|
| C2 passes; H-T1 and H-T3 hold | Rebuild the paper on the text reference: RQ1 is diagnosed with real semantics, and the per-user gate is the method. MiniLM-ID and sparse-ANN results go to an appendix as "what goes wrong with a sparse or ID reference". |
| C2 passes; H-T1 fails; H-T3 holds | Drop the "amplification" claim. The method paper (per-user guarantee vs. single-weight mixing) stands on a meaningful semantic criterion. |
| C2 passes; H-T3 fails | The method gives no benefit over IQL under real semantics. Write the evaluation paper (option 3). |
| C2 fails | The semantic question cannot be tested on these data. Option 2 or 3, and the thesis needs a dataset with richer text (for example Amazon reviews or MIND). |

Either way, the paper states the data exactly:

- KuaiRec labels count every view as a positive in training.
- KuaiRec's reward is label + 0.25 × dwell + 0.05 tail bonus.
- KuaiRand's reward is binary.
- KuaiRand's reference is tag-based.

## 6. Execution

- **Freeze first.** Commit this plan, the embedding builder, the validity-gate code and the C4 re-evaluation to `exp/real-text-reference-v1`. Do this after the KuaiRec dense-reference run finishes and before any test measure is computed with the text reference.
- **Local tests** on synthetic data:
  - the text builder with Chinese strings;
  - embedding row alignment;
  - the validity-gate statistics;
  - the watch-ratio re-labelling against a tiny fake `big_matrix.csv`;
  - an end-to-end notebook run on a fake layout.
- **Kaggle (account `muhammadkamrancs`, CPU, internet on for the encoder download).**
  - KuaiRec inputs: R3 outputs, candidate-ablation R2 outputs, the code bundle, the caption dataset and the original KuaiRec dataset.
  - Estimated time: encoding ~10 min; validity gate ~10 min; Part A ~1 h; Part B ~1 h; sensitivity Part A ~1 h; C4 ~15 min.
- **KuaiRand tag reference:** a short add-on run on `muhammadjamalahmed`, about 30 min.
- **Then:**
  1. Update the paper per §5.
  2. Correct the data description.
  3. Re-run the independent review on the revised draft.
