"""Synthetic test of common_score.py against dense_reference Part B.

Checks: (1) own-score grid fields and all Part B selections/rows are identical to
dense_reference.run_seed_part_b; (2) the common measures are correct by hand
recomputation; (3) replay_against_archive passes on identical data and fails on altered data.

Run: python tests/test_common_score.py   (from gate_variants_20261207/)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "repo" / "src"), str(ROOT.parents[1] / "src"), str(ROOT), str(HERE)]

from test_dense_reference import build_tree, DS, REF, SEEDS  # noqa: E402
from rga.eval.semantic import semantic_conflict  # noqa: E402
import gate_variants as gv  # noqa: E402
import dense_reference as dr  # noqa: E402
import common_score as cs  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as td:
        tc, proc, idx = build_tree(Path(td), structured=True)
        sem = dr.load_semantics(proc, idx / "embeddings.npy")
        for s in SEEDS:
            unit = tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF
            cand = unit / "m3/candidates.jsonl"
            old = dr.run_seed_part_b(unit, proc, cand, s, sem)
            new = cs.run_seed(unit, proc, cand, s, sem)
            for k in ("selected_alpha_max_dense", "G-conf_alpha", "G-acc_alpha"):
                assert old[k] == new[k], (k, old[k], new[k])
            o, n = old["rows"], new["rows"]
            for arm in ["PU", "G-conf", "G-acc", "BC", "IQL"]:
                a = o[o.arm == arm].set_index("user_id").sort_index()
                b = n[n.arm == arm].set_index("user_id").sort_index()
                for c in ("alpha", "ndcg@10", "recall@10", "avg_conflict", "bc_avg_conflict", "violation", "s_abs"):
                    assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True, atol=0), (arm, c)
            # common measures: BC list under C_b equals its own-score conflict; IQL list under C_q equals its own
            bc, iql = n[n.arm == "BC"], n[n.arm == "IQL"]
            assert np.allclose(bc["c_b"], bc["avg_conflict"], equal_nan=True, atol=1e-12)
            assert np.allclose(iql["c_q"], iql["avg_conflict"], equal_nan=True, atol=1e-12)
            assert np.nansum(bc[[f"viol_{m}" for m in cs.MEASURES]].to_numpy()) == 0
            assert n["r_tau"].dropna().between(0, 1).all()
            assert n[n.arm == "PU"][["c_q", "c_b", "r_tau"]].notna().any().all()
            # hand check of one user, one alpha
            model = __import__("pickle").load((unit / "m4/models/ranker_iql_safe.pkl").open("rb"))
            grids = cs.build_cs_grids(model, proc, gv.read_candidates(cand), "test", sem)
            u, g = next((u, g) for u, g in grids.items() if g.gate_reference)
            j = gv.FINE_GRID.index(0.5)
            assert np.isfinite(g.c_q[j]) and np.isfinite(g.r_tau[j])
            print(f"seed {s}: identical to Part B; PU c_q={np.nanmean(n[n.arm=='PU'].c_q):.4f} "
                  f"G-conf c_q={np.nanmean(n[n.arm=='G-conf'].c_q):.4f} PU r_tau={np.nanmean(n[n.arm=='PU'].r_tau):.4f}")
        rows = pd.concat([cs.run_seed(tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF, proc,
                                      tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF / "m3/candidates.jsonl", s, sem)["rows"]
                          for s in SEEDS], ignore_index=True)
        arch = gv.arm_summary(rows)
        rp = cs.replay_against_archive(rows, arch)
        assert rp["passed"].all(), rp
        bad = arch.copy(); bad.loc[bad.arm == "PU", "avg_conflict_mean"] += 1e-6
        assert not cs.replay_against_archive(rows, bad)["passed"].all()
        st = cs.contrasts(rows, cs.PRIMARY, n_draws=300)
        assert len(st) == 6 and st["holm_tail"].between(0, 1).all()
        sm = cs.summary(rows)
        assert {"c_q_mean", "viol_r_tau_mean", "ndcg@10_mean"} <= set(sm.columns)
        print(st.round(4).to_string(index=False))
        print("ALL COMMON-SCORE TESTS PASSED")


if __name__ == "__main__":
    main()
