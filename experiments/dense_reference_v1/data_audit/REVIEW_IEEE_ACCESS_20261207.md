# IEEE Access review: SALSARec (draft 20261207c)

**Method.** An independent reviewer agent read the full manuscript (26 pages, including the appendix).
It was given only the paper and the IEEE Access criteria, not the authors' intentions.
I then checked its main claims against the LaTeX source, the tables, and the `Thesis-code` repository at the paper's commit (`dfa462a`).
Points marked ✔ were confirmed. Points marked ⚠ were only partly confirmed or remain unverified.
Item 0 is new: the reviewer suspected it, and the code confirms it.

## Recommendation: **Major Revision**

Scores (1–5):

| Criterion | Score |
|---|---|
| Novelty | 2 |
| Soundness | 2 |
| Experiments | 2 |
| Clarity | 3 |
| Reproducibility | 2 |

The statistical practice is unusually careful: a shared-user bootstrap, full reporting of null and adverse results, and a replayed, pre-specified extraction-only experiment.
The per-user vs. global-mixing question is a good one, and the frontier figure is informative.
But the paper's three pillars are each weaker than stated:

- what the "offline RL" component actually contributes;
- what the conflict measure actually measures;
- what the propositions actually guarantee.

On top of these, item 0 below is a data-construction problem the paper does not disclose.

---

## 0. KuaiRec data construction (✔ confirmed in code; most serious)

- **All KuaiRec events are positives.** `tools/build_seed_kaggle_notebooks.py` maps KuaiRec's `big_matrix.csv` to `user_behavior.csv`.
  `big_matrix.csv` has no click, like or follow columns.
  `src/rga/data/kuairec.py` then sets `label = 1` for every event whenever none of those columns exists.
  So every logged view is a "positive".
  The paper (Sec. V-A, Table II) says positives are events with "any click, like, or follow".
- **The KuaiRec reward is not multi-channel.** Table III says the reward is a "shaped multi-channel engagement reward".
  The click, like and follow channels do not exist.
  The dwell column is configured as `play_time`, while `big_matrix.csv` names it `play_duration`, so the dwell channel is probably absent as well.
  The reward therefore reduces to the label plus the tail bonus.
  *Verify by checking `data/processed/kuairec/interactions.csv` in the R3 output.*
- **The KuaiRec item "text" is category IDs.** `item_features.csv` is mapped to `item_categories.csv`.
  Each item string is therefore `feat=[...]`, a list of category IDs, and has no title.
  MiniLM is encoding category-ID lists, not captions.
  KuaiRec ships Chinese captions (`kuairec_caption_category.csv`); they are not used.

**Consequences.**

- The semantic reference on KuaiRec is a category-similarity signal.
- "Language-model semantics" is an overstatement for this dataset.
- The data and reward descriptions in the paper are factually wrong and must be corrected before submission.

**Required.**

- Correct Sec. V-A, Table II and Table III.
- State exactly which fields are encoded and give example strings.
- Ideally, also:
  - re-run KuaiRec with caption text and a multilingual encoder;
  - define positives with a watch-ratio threshold (common practice on KuaiRec is watch_ratio ≥ 2).
- Check the same points for KuaiRand: which metadata fields it encodes, and whether those fields carry text.

## 1. The "offline RL / IQL" component (✔ confirmed)

- **The learner is not sequential RL.** It indexes values by user, and its next state is the same user.
  γV(u) is therefore a constant within each user, so ranking reduces to reward regression completed by matrix factorization (Eqs. 7–9).
  Calling it "IQL" or "offline value maximization" overstates it.
- **The paper's own ablation shows learned values do not help SALSARec.**
  On KuaiRec, "No learned Q" is better on all three endpoints (Table XIII):
  - NDCG@10 0.056246 vs. 0.056147
  - Recall@10 0.001524 vs. 0.001477
  - Conflict 0.26941 vs. 0.27271

  The prior-only policy is also more accurate than SALSARec on both datasets (Table X).
- **The w_Q grid was clipped at its boundary.** Validation chose w_Q = 0.20, the grid's minimum, on all 10 KuaiRec seeds (Table VI), and w_Q = 0 was never allowed.
- **The "IQL" comparator is not pure value learning.** It is the full fusion of Q, hybrid, CF, popularity and rank channels.
  RQ1's attribution of conflict to "value learning" is therefore confounded.
- **The text contradicts the ablation.** Sec. VI-D says Safety-IQL is "the only policy that improves on the reference's consistency while also improving its accuracy". The no-Q arm does both.

**Required.**

- Rename the learner honestly, for example "user-level engagement-value model".
- Report a Q-only ranker and a fusion-without-Q ranker.
- Include w_Q = 0 in the grid.
- Drop the "only policy" claim.

## 2. The conflict measure (✔ confirmed, with ⚠ on its magnitude)

- **The semantic reference is not precisely defined in the paper.**
  In code it is the candidate's `ann_scores` (the frozen ANN retrieval score), zero-filled for candidates that ANN did not retrieve (`conflict_reference.py`; `candidate_source_reference.py`).
  On KuaiRand only 10 of 300 candidates are semantic, so most items carry a reference of 0.
  ⚠ The paper does not report the fraction of zero references in the full model's top-10 lists. Compute it.
- **Within-list min–max normalization removes the absolute semantic level.** The metric cannot detect "drift away" from a user's semantics, which is the paper's motivation.
- **Comparisons across policies mix in score-shape effects.** For example, the "29.1% lower conflict than baselines" claim compares score families with very different shapes.
- **The semantic-retrieval ablation is confounded.** Removing semantic retrieval also empties the reference: 922 of 1,000 KuaiRand users get an all-zero reference.

**Required.**

- Give an exact formula for a_{u,i}.
- Add metric-validity checks:
  - an absolute measure (mean cosine of list items to the user state);
  - a rank-based measure (Kendall τ);
  - anchors: a semantic-only ranker and a random ranker.
- Explain *why* mixing in the learned policy lowers conflict strictly below BC for 74% of users.

## 3. The theory (✔ agree)

- **The propositions hold by construction.** Proposition 1 follows from α = 0 being BC, and Proposition 2 from nesting the grids.
- **"Safe policy improvement" is the wrong frame.** SPI bounds an *estimated* return with high probability; this gate checks an exactly computed proxy deterministically.
- **"Zero violations in 81,760 evaluations" is an implementation check,** not an empirical finding.
- **The validation conflict constraint is vacuous.** The gate already guarantees per-user conflict ≤ BC, so the mean change is always ≤ 0.

**Required.**

- Recast the propositions as remarks, or as one property statement.
- Replace the SPI framing with "deterministic per-user fallback / projection".
- Remove the validation conflict check, or justify it.

## 4. Claims that overstate the evidence (✔ each checked against the tables)

1. **KuaiRand +21.5% NDCG for IQL over BC** (Abstract, Conclusion). The interval [−0.00043, +0.00453] includes zero.
2. **"Pareto-dominates its reference on both datasets."** On KuaiRand, NDCG does not survive Holm adjustment (0.063).
3. **"Retains 51–69% of the accuracy gain."** The KuaiRand denominator is not significant.
4. **The Abstract's "is 10.3% less accurate"** is wrong as written. G-conf is 9.3% *less* accurate; PU is 10.3% *more* accurate.
5. **"Semantic score fusion improves both"** holds on KuaiRec only; its weight is 0 on KuaiRand.
6. **"Thirty-three paired ablations"** are 11 arms × 3 metrics.
7. **H1–H3 are never stated in the paper.** Also, "pre-registered" covers only the global arms: the PU results were already known.
   State the hypotheses verbatim and link the repository commit (`f08c240`) with its date.
   Alternatively, call it a "protocol committed before computing the comparison arms".
8. **The LLM framing** ("LLM-based recommenders…", Sec. VIII-A) generalizes from a 22M-parameter sentence encoder, and on KuaiRec that encoder reads category IDs.

## 5. Baselines and evaluation

- ⚠ **Baseline tuning is not reported.** On KuaiRec, Popularity beats ALS and ItemKNN by ~70%.
  This is plausible given item 0 (every view is positive, which favors popularity), but the tuning grids and candidate access must still be reported.
- **UCB reaches NDCG 0.092 on KuaiRec** and is never defined. Define UCB, Thompson sampling and ε-greedy, and explain the result.
- **No sequential or text-based recommender is evaluated** (SASRec, LightGCN, UniSRec), and no calibration re-ranker.
- **A cheap, strong addition:** apply the gate to ALS or BPR-MF scores, to show it is generic.
- **The OPE section** evaluates a softmax surrogate under synthetic logging policies.
  Use KuaiRand's random-exposure log to evaluate the actual gated lists, or cut the section.
- **Report the candidate-pool recall ceiling.** KuaiRand Recall@10 ≈ 0.00036.

## 6. Reproducibility

- **Missing settings:** η, the reward weights, the fusion weights w_C/w_P/w_R, the definition of M, baseline hyperparameters, exploration-policy definitions, and the OPE logging policies.
- **Undefined coverage metrics.**
- **Internal run identifiers** ("script version 348124349") must not appear in the paper.
- **No code or data availability statement.**

## 7. Minor issues

- **Names:** one policy is called SALSARec, Safety-IQL and PU. Use one name.
- **Notation:**
  - "M3" appears in figures.
  - The letter c is overloaded.
  - The normalization tolerances 10⁻⁹ and 10⁻¹² are both used.
- **"Selected ᾱ" values** in Table VII are seed means; label them as such.
- **The Fig. 6 caption** says global mixing "cannot move left of BC"; on KuaiRec it reaches 0.3059 vs. 0.3070. Rephrase.
- **Promised secondary metrics** (P@10, HR@10, HighConf, coverage, novelty) are never reported.
- **Table XXI and several captions** still contain internal process language ("post-review", "accepted primary arrays").
- **Length:** 26 pages is long for the contribution. Move most of the appendix to supplementary material.
- **Seeds** vary only the learner's randomness. Consider multiple temporal cut-offs instead.

## 8. Not accepted from the agent review

- **The reviewer did not see item 0's mechanism**; it only suspected the KuaiRec labels. The code confirms the problem and shows it is larger than suspected.
- **"Global mixing can only satisfy the per-user constraint if it is BC" is too strong.** A small global α can still satisfy it for many users.
  The fair point stands: the violation endpoint favors the per-user rule by construction. Lead with the matched-conflict accuracy result instead.
- **The Holm values 0.071 vs. 0.063 for the same KuaiRand contrast** come from different family sizes, which is legitimate. It just needs a one-line note.

---

## 9. Data audit of the published runs (7 December 2026, read-only)

**How the audit was run.** Two Kaggle notebooks read the processed data, the learner configuration and the candidate files that the published runs used:

- KuaiRec: `muhammadkamrancs/salsarec-kuairec-data-audit-v1`, reading the R3 outputs. The JSON report is in `data_audit/`.
- KuaiRand: `muhammadjamalahmed/salsarec-kuairand-data-audit-v1`, reading the R2 outputs. Read from its log.

| Check | KuaiRec | KuaiRand |
|---|---|---|
| Interactions kept | 12,529,113 | 2,168,629 |
| Rows with label = 1 | 100% | 100% |
| How positives are defined | Every logged view. The click, like and follow columns are absent. | Rows already filtered to positives. click = 98.8%, like = 2.6%, follow = 0.13% |
| Reward actually used | "shaped": label + 0.25·dwell_norm + 0.05 tail bonus. The click, like and follow weights have no columns to apply to. | "binary": label only. All channel weights are 0. |
| Item text given to MiniLM | `feat=[9]`, `feat=[1, 8]`: category-ID lists. 0% have a title; 0% contain Chinese. | `video_3027 \| author_id=… \| video_type=NORMAL \| upload_dt=… \| music_id=… \| tag=9`: IDs and metadata, no natural language |
| Semantic reference = ANN score, nonzero share of candidates | 19.7% | 3.4% |
| Top-10 items (full model, seed 101) with reference = 0 | **98.5%** | **99.95%** |
| Top-10 lists whose reference is all zero | **6,471 / 7,176 (90.2%)** | **995 / 1,000 (99.5%)** |

**Consequence.** For 90% (KuaiRec) and 99.5% (KuaiRand) of evaluated users, the list "conflict" has no semantic content.

In those lists the normalized reference is identically 0. Conflict therefore equals the mean min–max-normalized final score of the list itself, which is a property of score *shape*.

This applies to every conflict-based result:

- RQ1 amplification;
- the gate's conflict reductions;
- the baseline comparisons;
- the global-vs-per-user experiment.

None of these can be interpreted as semantic–engagement agreement as currently defined.

The "language-model semantics" are encodings of category or ID strings, so the semantic framing is not supported on either dataset.

**Required before any submission:**

1. Redefine the semantic reference over **all** candidates, for example a_{u,i} = cosine(e_{s_u}, e_i). The embeddings already exist in the index.
2. Recompute conflict for every policy from the saved per-user top-10 lists and scores.
3. Encode real text. KuaiRec has captions; for KuaiRand, verbalize tags and categories at minimum. Use a multilingual encoder.
4. Correct the data, label and reward descriptions in Sec. V-A and Tables II–III.
5. Re-assess every claim once these steps are done.
