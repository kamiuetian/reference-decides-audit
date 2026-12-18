# The Reference Decides: code and results

Code, pre-specified protocols, and summary results for the paper:

> M. Kamran, M. Maqsood, and M. A. Ghazanfar. *The Reference Decides: A Case-Study Audit of Semantic–Engagement Conflict Claims in Hybrid Recommenders.* Submitted to *Expert Systems* (Wiley), 2026.

The paper audits one offline hybrid recommender pipeline on KuaiRec and KuaiRand. It re-analyzes the pipeline's frozen models under retrieval-derived, item-complete and placebo semantic references, and it proposes five checks for list-level semantic-consistency claims:

1. coverage;
2. category validity;
3. engagement validity;
4. anchor lists;
5. a placebo reference.

The checks are illustrated on MIND news.

## Layout

| Folder | Contents |
|---|---|
| `experiments/<study>/` | One folder per study: the protocol (`EXPERIMENT_PLAN_*.md`), the analysis module, the builder that writes the Kaggle notebook, tests, and summary results (`results*/`). |
| `src/rga/` | Pipeline package the analyses import: data loading, metrics, semantic references, conflict measures. |
| `paper_scripts/` | Scripts that build the paper's tables and figures from the results. `generated_tables/` holds the LaTeX tables they produced. |

## Studies, paper sections and protocols

Each pre-specified protocol was committed before its test measures were computed. The commit hashes (Supplement Table S1) refer to the history of the authors' project repository, in which this code was developed. This repository is a code-only snapshot of that project, so it does not carry that history. Each run record (`run_record.json` / `record.json`) stores the SHA-256 of the protocol file it ran under.

| Study folder | Analysis | Paper | Protocol commit |
|---|---|---|---|
| `gate_variants_v1` | Per-user gate vs. global mixing, α_max sweep | Sec. 8 | `f08c240` |
| `dense_reference_v1` | Item-complete reference re-evaluation and re-gating | Secs. 6, 8 | `37a7cb0` |
| `real_text_reference_v1` | Caption and tag references, validity V1/V2 | Sec. 7 | `f478fbe` |
| `common_score_v1` | Shared-measure re-analysis (C_q, C_b, R_τ) | S6 | `a3ccfb4` |
| `pop_matched_v2` | Popularity-matched V2 | Sec. 7 | `9efbd7e` |
| `comparators` | Stronger comparators | Sec. 10, S11 | `8528ddd` |
| `robust_criterion` | Shared-criterion gate, calibration, tags, strict labels | Sec. 7, S3, S7–S9 | `bd9fb53` |
| `placebo` | Placebo references, fully observed matrix | Secs. 7, 8 | `7fc723c` |
| `caption_only` | Caption-only text | Sec. 7 | `6903ee7` |
| `heldout` | Held-out outcomes | Sec. 8, S10 | `422feea` |
| `validity_hard` | Validity hardening: positive control, windows, item age, duration | Sec. 7, S15 | `cd72b5a` |
| `cat_reference` | Category-overlap reference R_cat (KuaiRec) | Secs. 6, 8, S16 | `00f1802` |
| `positive_control_v2` | Positive control v2: holdout, warm items, model score, test-start history | Sec. 7, S15 | `7d9ae6f` |
| `accuracy_floor` | Accuracy floor and pool ceiling | S3 | `7d9ae6f` |
| `rq1_rescore` | RQ1 re-scoring; item recency | Sec. 6, S16 | `a02c0f5` |
| `mind_replication` | MIND illustration | Sec. 9, S17 | `486229e` |
| `mind_replication/addendum` | MIND negative control, cold start | Sec. 9, S17 | `dbb2fb2` |
| `mind_replication/addendum2` | MIND Check 3 on warm items (post hoc) | Sec. 9, S17 | `ea5ef8b` |
| `mind_replication/addendum3`, `addendum4` | Popularity on warm items; paired margins (exploratory) | Sec. 9, S17 | — |
| `rq3_teststart` | RQ3 with test-start histories; KuaiRand random-exposure Check 3 | Secs. 7, 8, S18 | `f965a77` |
| `review_v8`, `review_v9`, `cal_val` | Decomposition, violations by α, anchors, coverage shares, re-ranker tuning (exploratory) | Secs. 6, 8, S12–S14 | — |

## Running

```bash
pip install -r requirements.txt
```

**Datasets.** The analyses use the public datasets, which are not redistributed here:

- KuaiRec (large matrix);
- KuaiRand-1K;
- MIND-small.

**Kaggle notebooks.** Each study's `build_*_notebook.py` writes a Kaggle notebook. The notebook embeds the study's modules, checks their SHA-256 against the run record, and runs the protocol. These notebooks were run on Kaggle; they expect the processed datasets and the pipeline's frozen models as Kaggle inputs. The notebooks name those inputs by the Kaggle accounts that hosted them.

**Figures.** `python paper_scripts/make_figures.py` redraws the paper's result charts and method diagrams from the files in this repository into `paper_scripts/figures/`. It needs only matplotlib; PyMuPDF, if installed, shrinks the fonts in the PDFs.

**Local scripts.** Some local analysis scripts (for example `rq3_teststart_local.py`, and the table scripts in `paper_scripts/`) contain absolute paths from the authors' machine; adjust them to your checkout.

**What is left out.** The per-seed result files (one row per user, arm and seed; several hundred megabytes) and the frozen models are not included. Every table and figure of the paper is built from the summary files in `results*/`.

## License

MIT; see `LICENSE`.
