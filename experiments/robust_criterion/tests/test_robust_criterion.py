"""Synthetic test of robust_criterion.py.

Checks: (1) with crit='own', selections and the PU/G-conf/G-acc/BC/IQL rows equal common_score.run_seed;
(2) gate_index('own') equals gate_variants.per_user_gate_index for every user and alpha_max;
(3) PU-Cb has zero C_b violations and PU-Rtau zero R_tau violations; (4) calibration KL is correct by hand
and zero for a list matching the history distribution; (5) replay check passes/fails as it should;
(6) statistics run.

Run: python tests/test_robust_criterion.py   (from gate_variants_20261207/)
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "repo" / "src"), str(ROOT.parents[1] / "src"), str(ROOT), str(HERE)]

from test_dense_reference import build_tree, DS, REF, SEEDS  # noqa: E402
from rga.data.processed import load_processed  # noqa: E402
import gate_variants as gv  # noqa: E402
import dense_reference as dr  # noqa: E402
import common_score as cs  # noqa: E402
import robust_criterion as rc  # noqa: E402


def main():
    # (4) KL by hand
    cat = {1: "a", 2: "a", 3: "b", 4: "c"}
    p = {"a": 0.5, "b": 0.5}
    kl = rc.calibration_kl([1, 2], p, cat)
    qa, qb = 0.99 * 1.0 + 0.01 * 0.5, 0.01 * 0.5
    assert abs(kl - (0.5 * math.log(0.5 / qa) + 0.5 * math.log(0.5 / qb))) < 1e-12
    assert abs(rc.calibration_kl([1, 3], p, cat)) < 1e-12
    assert math.isnan(rc.calibration_kl([1], None, cat))
    with tempfile.TemporaryDirectory() as td:
        tc, proc, idx = build_tree(Path(td), structured=True)
        sem = dr.load_semantics(proc, idx / "embeddings.npy")
        _, _, _, train, _, _ = load_processed(proc)
        items = sorted(int(i) for i in pd.read_csv(proc / "items.csv")["item_id"])
        cat_of = {i: f"c{i % 5}" for i in items if i % 7 != 0}
        p_hist = rc.history_distributions(train, cat_of)
        all_rows = []
        for s in SEEDS:
            unit = tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF
            cand = unit / "m3/candidates.jsonl"
            old = cs.run_seed(unit, proc, cand, s, sem)
            new = rc.run_seed(unit, proc, cand, s, sem, cat_of, p_hist, with_cal=True)
            so = new["selection"]["own"]
            assert so["alpha_max"] == old["selected_alpha_max_dense"]
            assert so["G-conf"] == old["G-conf_alpha"] and so["G-acc"] == old["G-acc_alpha"], (so, old)
            o, n = old["rows"], new["rows"]
            for arm in ("PU", "G-conf", "G-acc", "BC", "IQL"):
                a = o[o.arm == arm].set_index("user_id").sort_index()
                b = n[n.arm == arm].set_index("user_id").sort_index()
                assert list(a.index) == list(b.index), arm
                for c_old, c_new in (("alpha", "alpha"), ("ndcg@10", "ndcg@10"), ("avg_conflict", "own"),
                                     ("c_q", "c_q"), ("c_b", "c_b"), ("r_tau", "r_tau"), ("s_abs", "s_abs")):
                    assert np.allclose(a[c_old].to_numpy(float), b[c_new].to_numpy(float), equal_nan=True, atol=0), (arm, c_old)
            assert np.nansum(n[n.arm == "PU"].viol_own) == 0
            assert np.nansum(n[n.arm == "PU-Cb"].viol_c_b) == 0
            assert np.nansum(n[n.arm == "PU-Rtau"].viol_r_tau) == 0
            assert n[n.arm == "PU"].kl.notna().any() and (n.kl.dropna() >= -1e-12).all()
            cal0 = n[n.arm == "Cal-grid@0.00"].set_index("user_id").sort_index()
            iql = n[n.arm == "IQL"].set_index("user_id").sort_index()
            assert np.allclose(cal0["ndcg@10"], iql["ndcg@10"], atol=0)
            assert np.allclose(cal0["kl"], iql["kl"], equal_nan=True, atol=0)
            # (2) gate_index('own') == per_user_gate_index
            model = __import__("pickle").load((unit / "m4/models/ranker_iql_safe.pkl").open("rb"))
            grids = rc.build_grids(model, proc, gv.read_candidates(cand), "test", sem)
            dgrids = dr.build_dense_grids(model, proc, gv.read_candidates(cand), "test", sem)
            grid = tuple(float(v) for v in getattr(model, "mix_weight_grid", gv.ORIGINAL_GRID))
            for amax in (0.0, 0.25, 0.5, 1.0):
                for u in grids:
                    assert rc.gate_index(grids[u], grid, amax, "own") == gv.per_user_gate_index(dgrids[u], grid, amax)
            print(f"seed {s}: own selections identical; amax own/Cb/Rtau = "
                  f"{so['alpha_max']}/{new['selection']['c_b']['alpha_max']}/{new['selection']['r_tau']['alpha_max']}")
            all_rows.append(n)
        rows = pd.concat(all_rows, ignore_index=True)
        orows = pd.concat([cs.run_seed(tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF, proc,
                                       tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF / "m3/candidates.jsonl", s, sem)["rows"]
                           for s in SEEDS], ignore_index=True)
        arch = gv.arm_summary(orows)
        rp = rc.replay_against_archive(rows, arch)
        assert rp["passed"].all(), rp
        bad = arch.copy(); bad.loc[bad.arm == "PU", "ndcg@10_mean"] += 1e-6
        assert not rc.replay_against_archive(rows, bad)["passed"].all()
        f = rc.contrasts(rows, rc.F1 + rc.F2, n_draws=200)
        assert len(f) == 10 and f["holm_tail"].between(0, 1).all(), f
        f3 = rc.contrasts(rows, rc.F3, n_draws=200)
        assert len(f3) == 7
        sec = rc.contrasts(rows, rc.SECONDARY, n_draws=200)
        sm = rc.summary(rows)
        assert {"PU-Cb", "G-conf-Cb", "G-acc-Cb", "PU-Rtau", "PU-bin", "Cal-grid@0.50"} <= set(sm.arm)
        print(f.round(4).to_string(index=False))
        print("ALL ROBUST-CRITERION TESTS PASSED")


if __name__ == "__main__":
    main()
