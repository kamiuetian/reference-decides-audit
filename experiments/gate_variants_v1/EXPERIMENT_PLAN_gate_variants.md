# Experiment plan: per-user gate vs. global mixing, and the α_max sweep

Prepared 7 December 2026 for the SALSARec publication revision (`SALSARec_main.tex`).
Status: **plan only; nothing has been run.**

## 1. Why these two experiments

Reviewers will ask two questions the current paper cannot answer.

1. *Is per-user gating necessary?* Could one global BC–IQL mixing weight, tuned to the same mean conflict, do as well?
   If it could, the method's novelty reduces to "mix IQL with BC".
2. *What does the accuracy–consistency trade-off look like?* The paper has one operating point per dataset.
   Proposition 2 (monotonicity in α_max) is proved but never measured.

Both questions are answered **at extraction time**. They reuse each seed's frozen fitted models (Q/V tables, low-rank completion,
BC reference), frozen candidate pools and semantic references. No model is retrained.

## 2. What already exists (verified locally)

| Item | Where | Notes |
|---|---|---|
| Frozen-model replay with gate recalibration | `artifacts/candidate_source_v1/completion_r2_20260908/exact_code/COMPONENT_ABLATION_PROTOCOL.md` | Already used for the no-Q and source arms ("reuse candidate-independent fitted models; recalibrate the safety gate"). |
| Full-reference run IDs | same file, table rows | KuaiRec `rq23_kuairec_safeope_safety_iql` (M3 `bfb403024142f2f2`, M4 `bd182a4888e93c7f`, M5 `c7b167811dd4a876`). KuaiRand `rq23_kuairand_confirmatory_top300_qgen` (M3 `c8d2e6e168b60765`, M4 `4f1fb647eec0515e`, M5 `f1d7132fbb8f0e99`). |
| Candidate pools | checksums in the paper | KuaiRec `36761e07…fa6fa5e8`; KuaiRand `21c85dfd…915afef7`. |
| Code | private GitHub repo, commit `dfa462af0d15d6d0606de1ae9e8bd1f2afd9162c` (bundled) | **Not stored locally.** The September cleanup removed the `.py` files; only the docs and configs remain here. |
| Frozen model archives | Kaggle notebook outputs (full archive about 3.4 GB) | These must be attached as notebook inputs. |
| Past compute | KuaiRec source-ablation R2: 5.3 h on Kaggle CPU for 20 units | The new arms are cheaper because they skip candidate rebuilding. |

## 3. Experiment E1: per-user gate vs. global mixing

Held fixed per seed: the validation-selected `w_Q` and `λ_c` from the full reference (Table `tab:integrity_gate`).
The only change is how α is assigned.

| Arm | Rule | Selection (validation only) |
|---|---|---|
| **PU (reference)** | Existing per-user gate, grid {0, .1, .25, .5, .75, 1}, validation-selected α_max | As already run |
| **G-conf** | One α for all users | Largest α on a 0.05-step grid such that **mean** validation conflict ≤ mean BC conflict. This is the constrained-MDP-style, on-average constraint. |
| **G-acc** | One α for all users | α whose mean validation NDCG@10 is closest to PU's validation NDCG@10 (accuracy-matched) |
| **G-grid** | α ∈ {0, 0.05, …, 1.0} for all users | None. Gives the descriptive global frontier (21 points). |

**Primary endpoints (fix before running):**
1. **Per-user violation rate**: the fraction of user–seed pairs whose list conflict exceeds their BC list by more than 1e-12.
   PU is 0 by Proposition 1. This is the key new metric.
2. NDCG@10, Recall@10 and mean conflict, as in the paper.

**Pre-specified contrasts** (one new 3-metric family per dataset, plus violation rate):
- PU − G-conf: expect similar mean conflict. Test the accuracy difference and the violation rate.
- PU − G-acc: expect similar accuracy. Test the conflict difference and the violation rate.

**Hypotheses:**
- H1: G-conf violates the per-user constraint for a substantial share of users even though it meets it on average.
- H2: at matched mean conflict, PU's NDCG@10 is ≥ G-conf's.
- H3: at matched accuracy, PU's conflict is ≤ G-acc's.

## 4. Experiment E2: α_max sweep (frontier)

| Arm | Rule |
|---|---|
| **PU-sweep** | Per-user gate with α_max ∈ {0, 0.10, 0.25, 0.50, 0.75, 1.00}, `w_Q` and `λ_c` fixed at the selected values |
| **PU-fine** (optional) | Same, with the finer per-user grid {0, 0.05, …, 1} |

Outputs per α_max: NDCG@10, Recall@10, mean conflict, the share of users with α\*>0, and mean α\*.

Checks:
- Proposition 2 predicts that α\* is non-decreasing in α_max **for every user**. Verify this exactly; any violation would indicate a bug.
- Conflict stays ≤ BC at every α_max (Proposition 1).

**Main figure:** NDCG@10 against mean conflict, with the PU-sweep curve and the G-grid curve on the same axes, plus BC and ungated IQL
as endpoints, for both datasets. If the PU curve lies above or left of the global curve, per-user gating is shown to be necessary.

## 5. Protocol and integrity

1. **Freeze first.** Commit this plan, with its endpoints, contrasts and hypotheses, to the repo before any test metrics are computed.
   Record the commit hash in the paper; this keeps the clean chronology the paper relies on for KuaiRec.
2. Selection reads validation labels only. Test labels are read once, after all arms are fixed.
3. Run on Kaggle Linux with the original image. Do not replay on Windows: the R2 notes record a float32 GEMM rounding mismatch at user 25.
4. Before the new arms, the replay must reproduce the published PU means exactly:
   KuaiRec NDCG@10 0.05614651 and conflict 0.272710; KuaiRand 0.01059094 and 0.240159.
   This catches any loading error.
5. Use the same ten seeds, the same users, and the same 10,000-draw shared-user bootstrap (random seed fixed). Apply Holm within the new family.
6. Report all arms, including any result that favors global mixing.

## 6. Compute and schedule

| Step | Where | Estimate |
|---|---|---|
| Restore code (repo branch) and attach the frozen-model archives as notebook inputs | Kaggle, your accounts | about 1 h of setup |
| Replay check (step 5.4) | Kaggle CPU | under 1 h per dataset |
| E1 + E2 extraction: 10 seeds, about 30 α settings, top-K over 220–300 candidates | Kaggle CPU | about 2–3 h per dataset (cheaper than the 5.3 h R2 run, which rebuilt candidates) |
| Bootstrap and figures | Local (Python) | under 1 h |
| Paper integration: new RQ2 subsection "Is per-user gating necessary?", frontier figure, updated abstract and contributions | Local | half a day |

Total: about 1–2 days of elapsed time, mostly Kaggle queue time and runs.

## 7. How results change the paper

| Outcome | Paper change |
|---|---|
| H1–H3 hold | Strongest version of the claim: per-user gating is necessary. Add to the abstract and contributions. |
| H1 holds, H2/H3 do not | The selling point becomes the guarantee: global mixing reaches similar averages but breaks the constraint for X% of users. Still publishable. |
| Neither holds | Report honestly. Reframe the gate as a simple, guaranteed-safe default, with global mixing as an equally accurate but unguaranteed alternative. |

## 8. What only you can do

- Grant access to the private repo branch, or confirm it can be cloned into a Kaggle notebook as before.
- Run the notebooks under your Kaggle accounts. I can prepare the notebook code, but I cannot sign in for you.
