"""Synthetic end-to-end test of gate_variants.py against the real SafetyConstrainedIQLRanker.

Run: python tests/test_gate_variants.py   (from gate_variants_20261207/)
"""
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "repo" / "src"), str(ROOT), str(HERE)]

from mock_models import MockScorer  # noqa: E402
from rga.models.ranker_iql.safety_constrained import SafetyConstrainedIQLRanker  # noqa: E402
from rga.eval.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from rga.eval.semantic import semantic_conflict  # noqa: E402
import gate_variants as gv  # noqa: E402


def make_world(tmp: Path, seed: int, n_users=60, n_items=80, cands=25, alpha_max=1.0, drop_ref_user=None,
               data_seed=None):
    rng = np.random.default_rng(seed if data_seed is None else data_seed)
    proc = tmp / "processed"
    (proc / "splits").mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "val": [], "test": []}
    for u in range(n_users):
        items = rng.choice(n_items, size=12, replace=False)
        for t, i in enumerate(items):
            split = "train" if t < 6 else ("val" if t < 9 else "test")
            rows[split].append({"user_id": u, "item_id": int(i), "timestamp": t, "label": 1})
    for split, r in rows.items():
        pd.DataFrame(r).to_csv(proc / "splits" / f"{split}.csv", index=False)
    pd.DataFrame({"user_id": range(n_users)}).to_csv(proc / "users.csv", index=False)
    pd.DataFrame({"item_id": range(n_items)}).to_csv(proc / "items.csv", index=False)
    pd.concat([pd.DataFrame(r) for r in rows.values()]).to_csv(proc / "interactions.csv", index=False)
    cand_path = tmp / "candidates.jsonl"
    with cand_path.open("w") as f:
        for u in range(n_users):
            c = [int(x) for x in rng.choice(n_items, size=cands, replace=False)]
            obj = {"user_id": u, "candidates": c, "ann_scores": [float(np.round(rng.random(), 3)) for _ in c]}
            if u == drop_ref_user:
                obj.pop("ann_scores")
            f.write(json.dumps(obj) + "\n")
    unit = tmp / f"unit_{seed}"
    (unit / "m4/models").mkdir(parents=True, exist_ok=True)
    model = SafetyConstrainedIQLRanker(iql_model=MockScorer(seed), behavior_model=MockScorer(seed + 1000),
                                       iql_mix_weight=alpha_max)
    with (unit / "m4/models/ranker_iql_safe.pkl").open("wb") as h:
        pickle.dump(model, h)
    return proc, cand_path, unit, model


def archive_with_real_class(proc, cand_path, unit, model):
    """Produce per_user_metrics.csv exactly as eval_ranker_bandit would (accuracy, conflict, alpha)."""
    from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train
    _, _, _, train, _, test = load_processed(proc)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    cands = gv.read_candidates(cand_path)
    positives = {int(u): set(int(i) for i in g["item_id"]) for u, g in test.groupby("user_id")}
    rows = []
    for u, pos in positives.items():
        rec = cands[u]
        ctx = gv._context(rec, pop)
        ranked = model.rank_from_candidates(u, rec["items"], seen.get(u, set()), 10, candidate_context=ctx)
        scores, alpha = model.score_candidates_with_gate(u, rec["items"], seen.get(u, set()), candidate_context=ctx)
        sem = ctx.get("conflict_reference_scores") or ctx.get("ann_scores") or {}
        conf = semantic_conflict(ranked, scores, sem)[0] if sem else np.nan
        rows.append({"user_id": u, "ndcg@10": ndcg_at_k(ranked, pos, 10), "recall@10": recall_at_k(ranked, pos, 10),
                     "avg_conflict": conf, "iql_gate_mix_weight": alpha})
    out = unit / "m4/bandit/iql_safety_constrained"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "per_user_metrics.csv", index=False)


def main():
    results = []
    with tempfile.TemporaryDirectory() as td:
        for seed, amax in ((101, 1.0), (211, 0.75), (307, 0.5)):
            tmp = Path(td) / str(seed)
            tmp.mkdir()
            proc, cand, unit, model = make_world(tmp, seed, alpha_max=amax, drop_ref_user=3)
            archive_with_real_class(proc, cand, unit, model)
            res = gv.run_seed(unit, proc, cand, seed)
            rp = res["replay"]
            assert rp["passed"], rp
            assert res["prop2_monotonicity_violations"] == {"PU-sweep": 0, "PU-fine": 0}, res["prop2_monotonicity_violations"]
            t = res["test_rows"]
            pu = t[t.arm == "PU"]
            assert np.nansum(pu["violation"]) == 0, "PU must never violate its BC reference"
            # Sweep at the selected alpha_max must equal the PU arm exactly.
            sw = t[t.arm == f"PU-sweep@{amax:.2f}"].set_index("user_id")
            assert np.array_equal(sw.loc[pu.user_id, "alpha"].to_numpy(), pu["alpha"].to_numpy(), equal_nan=True)
            # Global alpha 0 is BC: zero violations and conflict equal to BC's.
            g0 = t[t.arm == "G-grid@0.00"]
            assert np.nansum(g0["violation"]) == 0
            assert np.allclose(g0["avg_conflict"], g0["bc_avg_conflict"], equal_nan=True)
            # User without a semantic reference takes the fail-safe alpha 0 in every PU arm.
            assert set(t[(t.user_id == 3) & t.arm.str.startswith("PU")]["alpha"]) == {0.0}
            v = res["validation"]
            assert v["global"]["0.00"]["avg_conflict"] >= 0
            assert v["G-conf_alpha"] in gv.FINE_GRID and v["G-acc_alpha"] in gv.FINE_GRID
            results.append(t)
            print(f"seed {seed}: replay ok ({rp['users_recomputed']} users), G-conf={v['G-conf_alpha']}, "
                  f"G-acc={v['G-acc_alpha']}, G-grid@1.00 violations={np.nansum(t[t.arm=='G-grid@1.00']['violation']):.0f}")
    rows = pd.concat(results, ignore_index=True)
    stats = gv.analyze(rows, n_draws=500)
    assert len(stats) == 8 and stats["holm_tail"].between(0, 1).all()
    assert (stats["ci_low"] <= stats["effect"] + 1e-12).all() and (stats["effect"] <= stats["ci_high"] + 1e-12).all()
    summ = gv.arm_summary(rows)
    assert {"PU", "G-conf", "G-acc"} <= set(summ["arm"])
    # Holm sanity on a known vector.
    assert np.allclose(gv.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    print(stats[["contrast", "metric", "effect", "ci_low", "ci_high", "holm_tail"]].to_string(index=False))
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
