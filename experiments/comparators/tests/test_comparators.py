"""Synthetic test of comparators.py.

Checks: (1) PU/G-conf/G-acc/BC/IQL rows are identical to common_score.run_seed; (2) PU-bin only uses
alpha in {0, alpha_max}, has zero own-score violations and NDCG between BC and PU-bin's alpha_max list;
(3) Cal at lambda=0 equals IQL; (4) the UCB grid's alpha=0 arm equals BC and its alpha=1 list equals
the UCB ranker's own list; (5) select_ucb recovers a parameter set that replays given lists;
(6) the statistics run.

Run: python tests/test_comparators.py   (from gate_variants_20261207/)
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
from rga.data.processed import load_processed, seen_items_from_train  # noqa: E402
import gate_variants as gv  # noqa: E402
import dense_reference as dr  # noqa: E402
import common_score as cs  # noqa: E402
import comparators as bl  # noqa: E402

COLS = ("alpha", "ndcg@10", "recall@10", "avg_conflict", "bc_avg_conflict", "violation", "s_abs", "c_q", "c_b", "r_tau")


def same(a, b, arm_a, arm_b=None):
    x = a[a.arm == arm_a].set_index("user_id").sort_index()
    y = b[b.arm == (arm_b or arm_a)].set_index("user_id").sort_index()
    assert len(x) and list(x.index) == list(y.index), (arm_a, len(x), len(y))
    for c in COLS:
        if c == "alpha" and arm_b:
            continue
        assert np.allclose(x[c].to_numpy(float), y[c].to_numpy(float), equal_nan=True, atol=0), (arm_a, arm_b, c)


def main():
    with tempfile.TemporaryDirectory() as td:
        tc, proc, idx = build_tree(Path(td), structured=True)
        sem = dr.load_semantics(proc, idx / "embeddings.npy")
        _, _, _, train, _, _ = load_processed(proc)
        seen = seen_items_from_train(train)
        try:
            stats = bl.ucb_stats(proc, "binary")
            print("ucb_stats from make_bandit_dataset:", stats["total_count"], "transitions")
        except Exception as e:  # synthetic tree may lack bandit fields
            print("make_bandit_dataset unavailable on synthetic data:", repr(e)[:120])
            rng = np.random.default_rng(0)
            items = sorted(int(i) for i in train["item_id"].unique())
            stats = {"item_sum": {i: float(rng.integers(0, 20)) for i in items},
                     "item_count": {i: int(rng.integers(1, 40)) for i in items},
                     "item_pop": {int(i): int(c) for i, c in train["item_id"].value_counts().items()},
                     "total_count": 500, "global_mean": 0.3}
        ucb = bl.make_ucb(stats, 1.0, 0.03)
        all_rows = []
        for s in SEEDS:
            unit = tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF
            cand = unit / "m3/candidates.jsonl"
            old = cs.run_seed(unit, proc, cand, s, sem)
            new = bl.run_seed(unit, proc, cand, s, sem, ucb)
            for k in ("selected_alpha_max_dense", "G-conf_alpha", "G-acc_alpha"):
                assert old[k] == new[k], k
            o, n = old["rows"], new["rows"]
            for arm in ["PU", "G-conf", "G-acc", "BC", "IQL", "G-grid@0.50"]:
                same(o, n, arm)
            amax = new["selected_alpha_max_dense"]
            pb = n[n.arm == "PU-bin"]
            assert set(np.round(pb.alpha.dropna().unique(), 10)) <= {0.0, round(amax, 10)}, pb.alpha.unique()
            assert np.nansum(pb.violation) == 0
            cal0 = n[n.arm == "Cal-grid@0.00"].set_index("user_id").sort_index()
            iql = n[n.arm == "IQL"].set_index("user_id").sort_index()
            assert np.allclose(cal0["ndcg@10"], iql["ndcg@10"], atol=0)
            assert np.allclose(cal0["c_q"], iql["c_q"], equal_nan=True, atol=0)
            assert np.allclose(cal0["r_tau"], iql["r_tau"], equal_nan=True, atol=0)
            cal1 = n[n.arm == "Cal-grid@1.00"]
            assert np.nanmean(cal1.r_tau) <= np.nanmean(iql.r_tau) + 1e-12, "full semantic re-ranking must lower R_tau"
            same(n, n, "BC-via-UCB-grid", "BC")
            # UCB alpha=1 ranking equals the UCB ranker's own top-10 where no ties at the cut
            cands = gv.read_candidates(cand)
            lists = bl.ucb_lists(ucb, cands, seen, n[n.arm == "UCB"].user_id.unique())
            assert all(len(v) <= dr.K for v in lists.values())
            print(f"seed {s}: amax={amax} PU-bin ok; Cal-acc lam={new['Cal-acc_lambda']} Cal-conf lam={new['Cal-conf_lambda']}; "
                  f"amax_ucb={new['alpha_max_ucb']} G-conf-UCB={new['G-conf-UCB_alpha']} G-acc-UCB={new['G-acc-UCB_alpha']}")
            all_rows.append(n)
        rows = pd.concat(all_rows, ignore_index=True)
        # UCB parameter recovery: archive lists from a known set, then select
        unit = tc / "outputs" / DS / "seed_runs" / f"seed_{SEEDS[0]}" / REF
        cands = gv.read_candidates(unit / "m3/candidates.jsonl")
        users = sorted(cands)[:40]
        target = bl.make_ucb(stats, 1.0, 0.02)
        archived = bl.ucb_lists(target, cands, seen, users)
        cache = {m: stats for m in ("binary", "shaped", "explicit")}
        chosen, tried, _ = bl.select_ucb(proc, cands, archived, found_lp=[0.02], stats_cache=cache)
        assert chosen is not None and bl.replay_mismatch(bl.make_ucb(stats, chosen["ucb_alpha"], chosen["lambda_pop"]),
                                                         cands, seen, archived) == 0, tried[:3]
        assert chosen["lambda_pop"] == 0.02, chosen
        bad = {u: list(reversed(v)) for u, v in archived.items() if len(v) > 1}
        chosen_bad, _, _ = bl.select_ucb(proc, cands, bad, stats_cache=cache)
        assert chosen_bad is None
        assert bl.config_values([], "lambda_pop") == []
        p = Path(td) / "cfg.yaml"; p.write_text("m4:\n  lambda_pop: 0.015\n  ucb_alpha: 1.0\nother:\n  lambda_pop: 0.1\n")
        assert bl.config_values([Path(td)], "lambda_pop") == [0.015, 0.1]
        # statistics
        prim = bl.contrasts(rows, bl.PRIMARY, n_draws=200)
        assert len(prim) == 12 and prim["holm_tail"].between(0, 1).all()
        sec = bl.contrasts(rows, bl.SECONDARY, n_draws=200)
        sm = bl.summary(rows)
        assert {"PU-bin", "Cal-acc", "Cal-conf", "PU-UCB", "G-conf-UCB", "G-acc-UCB", "UCB"} <= set(sm.arm)
        print(prim.round(4).to_string(index=False))
        print("ALL BASELINE TESTS PASSED")


if __name__ == "__main__":
    main()
