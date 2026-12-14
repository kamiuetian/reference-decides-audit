# Running the gate-variant experiments on Kaggle

Plan: `../SALSARec_publication_20261207/EXPERIMENT_PLAN_gate_variants.md`.
Nothing here retrains a model. Each seed's frozen `ranker_iql_safe.pkl` is reloaded and only the
mixing rule changes.

## Files

| File | Purpose |
|---|---|
| `gate_variants.py` | Analysis module: per-user score cache, all arms, replay check, Prop. 2 check, shared-user bootstrap, Holm |
| `build_notebook.py` | Generates `kaggle/<dataset>/gate_variants_<dataset>.ipynb` and `kernel-metadata.json` |
| `kaggle/kuairec/` | Ready to push (inputs filled in) |
| `kaggle/kuairand/` | Fill in the three `FILL-IN` fields of `kernel-metadata.json` first (second Kaggle account) |
| `tests/` | `test_gate_variants.py` checks against the real `SafetyConstrainedIQLRanker`. `test_notebook_e2e.py` runs the generated notebook on a fake `/kaggle` layout. Both pass. |
| `repo/` | Clone of `kamiuetian/Thesis-code` at commit `dfa462a`, the commit used for the published ablations |

## Arms computed for every seed

- `PU`: the published per-user gate, with the validation-selected α_max. It must reproduce the archived per-user metrics.
- `G-conf`: one α for all users. It is the largest α on a 0.05-step grid whose **mean** validation conflict is ≤ BC's.
- `G-acc`: one α for all users. Its validation NDCG@10 is closest to PU's.
- `G-grid@a` for a = 0, 0.05, …, 1: the global-mixing frontier. `G-grid@0.00` is BC and `G-grid@1.00` is ungated IQL.
- `PU-sweep@m` for m ∈ {0, .1, .25, .5, .75, 1}: the per-user gate on the original grid with α_max = m.
- `PU-fine@m`: the same with the finer 0.05 gate grid.

Every arm records per user: NDCG@10, Recall@10, list conflict, BC conflict, the chosen α, and a
**violation** flag (list conflict > BC conflict + 1e-12).

## Steps

1. **Freeze the protocol** before anything runs. Commit the plan and these files to the repo.
   The notebook prints the plan and module SHA-256 values and stores them in `run_record.json`.

2. **KuaiRec** (account `muhammadkamrancs`). The metadata already attaches:
   - `salsarec-seeded-code-r2`, the code bundle with `src/rga`;
   - the output of `salsarec-kuairec-component-ablations-r3`, which holds the full-reference seed units.
     The 25 October notes name this run as the authoritative resume.

   ```powershell
   cd D:\PHD\SALSARec\gate_variants_20261207
   kaggle kernels push -p kaggle\kuairec
   ```

3. **KuaiRand** (second account). Set `id`, `kernel_sources` (the run whose output holds
   `outputs/kuairand/seed_runs/seed_*/rq23_kuairand_confirmatory_top300_qgen/`) and `dataset_sources` in
   `kaggle\kuairand\kernel-metadata.json`. Then push with that account's `kaggle.json`.

4. **Expected runtime:** CPU only, internet off. Most of the time goes to scoring each user once per seed with the frozen
   IQL and BC models, which is the same work as the original evaluation step. The 21-point α grid is cheap. Estimate:
   ≤ 1–2 h for KuaiRec (7,176 users) and less for KuaiRand (1,000 users). Per-seed checkpoints let a rerun resume.

5. **Built-in stop conditions.** If either check fails, investigate; do not report results.
   - Any seed whose replay of `PU` differs from the archived `per_user_metrics.csv` by more than 1e-9
     (NDCG, recall, conflict or gate α), or has unmatched users.
   - Ten-seed PU means that do not reproduce the paper (KuaiRec NDCG@10 0.05614651; KuaiRand 0.01059094).

6. **Outputs** (`gate_variants_<dataset>_results.zip`):
   - `prespecified_contrasts.csv`: PU − G-conf and PU − G-acc on four metrics; 10,000 shared-user draws; Holm-adjusted.
   - `arm_summary.csv`: every arm, as ten-seed mean ± SD.
   - `frontier_<dataset>.pdf`: the per-user and global curves with BC, IQL and the selected point.
   - `run_record.json`: plan and module hashes, replay records, selected α values, and Proposition 2 violation counts (must be 0).
   - `seed_*/test_rows.csv.gz`: per-user rows for re-analysis.

Send me the two result zips. I will then add the new subsection "Is per-user gating necessary?" and the frontier figure to the paper.

## Known caveat

If a user has neither a conflict reference nor ANN scores, the original evaluator scored conflict against a
user-profile embedding. That needs the embedding index, so this module records NaN for that user. The replay check
reports any such users as `nan_mismatch`, so they cannot pass silently. In the synthetic tests the gate's own
fail-safe for these users matches exactly.
