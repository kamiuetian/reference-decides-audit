"""Synthetic end-to-end test of dense_reference.py against the real rga classes and evaluator logic.

Builds a fake run tree shaped like the Kaggle outputs:
  Thesis-code/data/processed/<ds>/..., indices/<ds>/llm-st-all-MiniLM-L6-v2/embeddings.npy,
  outputs/<ds>/seed_runs/seed_<s>/<variant>/{m3/candidates.jsonl, m4/models/*.pkl,
                                             m4/bandit/<algo>/per_user_metrics.csv},
  outputs/<ds>/m2/baselines/pop/per_user_metrics.csv
Archived per-user files are written with the same logic as eval_ranker_bandit / eval_baselines,
so the replay checks are tested against ground truth.

Run: python tests/test_dense_reference.py   (from gate_variants_20261207/)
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
sys.path[:0] = [str(ROOT / "repo" / "src"), str(ROOT.parents[1] / "src"), str(ROOT), str(HERE)]

from mock_models import MockScorer, MockPopularity  # noqa: E402
from rga.models.ranker_iql.safety_constrained import SafetyConstrainedIQLRanker  # noqa: E402
from rga.eval.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from rga.eval.semantic import semantic_conflict, load_embedding_map, user_profile_embedding, semantic_scores_to_user  # noqa: E402
from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train  # noqa: E402
import gate_variants as gv  # noqa: E402
import dense_reference as dr  # noqa: E402

DS, REF, ABL = "kuairec", "rq23_kuairec_safeope_safety_iql", "abl_kuairec_no_semantic_candidates"
SEEDS = [101, 211]


def build_tree(root: Path, n_users=50, n_items=90, cands=30, structured=False):
    rng = np.random.default_rng(7)
    tc = root / "Thesis-code"
    proc = tc / "data/processed" / DS
    (proc / "splits").mkdir(parents=True)
    rows = {"train": [], "val": [], "test": []}
    for u in range(n_users):
        if structured:  # users mostly consume one block of items (item_id % 5 == user_id % 5)
            block = [i for i in range(n_items) if i % 5 == u % 5]
            other = [i for i in range(n_items) if i % 5 != u % 5]
            items = np.concatenate([rng.choice(block, size=10, replace=False), rng.choice(other, size=2, replace=False)])
            rng.shuffle(items)
        else:
            items = rng.choice(n_items, size=12, replace=False)
        for t, i in enumerate(items):
            split = "train" if t < 6 else ("val" if t < 9 else "test")
            rows[split].append({"user_id": u, "item_id": int(i), "timestamp": t, "label": 1})
    for s, r in rows.items():
        pd.DataFrame(r).to_csv(proc / "splits" / f"{s}.csv", index=False)
    pd.DataFrame({"user_id": range(n_users)}).to_csv(proc / "users.csv", index=False)
    pd.DataFrame({"item_id": range(n_items), "title": "", "item_features": ""}).to_csv(proc / "items.csv", index=False)
    pd.concat([pd.DataFrame(r) for r in rows.values()]).to_csv(proc / "interactions.csv", index=False)
    idx = tc / "indices" / DS / "llm-st-all-MiniLM-L6-v2"
    idx.mkdir(parents=True)
    np.save(idx / "embeddings.npy", rng.normal(size=(n_items, 16)).astype(np.float32))
    cand_rows = []
    for u in range(n_users):
        c = [int(x) for x in rng.choice(n_items, size=cands, replace=False)]
        ann = [float(np.round(rng.random(), 3)) if k < 6 else 0.0 for k in range(cands)]  # sparse, like ANN
        cand_rows.append({"user_id": u, "candidates": c, "ann_scores": ann})
    for variant in (REF, ABL):
        for s in SEEDS:
            unit = tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / variant
            (unit / "m3").mkdir(parents=True)
            with (unit / "m3/candidates.jsonl").open("w") as f:
                for r in cand_rows:
                    f.write(json.dumps(r) + "\n")
            (unit / "m4/models").mkdir(parents=True)
            off = 0 if variant == REF else 500
            bc, iql = MockScorer(s + 1000 + off), MockScorer(s + off)
            safe = SafetyConstrainedIQLRanker(iql_model=iql, behavior_model=bc, iql_mix_weight=0.75)
            for name, m in (("ranker_behavior_cloning.pkl", bc), ("ranker_iql.pkl", iql), ("ranker_iql_safe.pkl", safe)):
                with (unit / "m4/models" / name).open("wb") as h:
                    pickle.dump(m, h)
            for algo, m in (("behavior_cloning", bc), ("iql_tabular", iql), ("iql_safety_constrained", safe)):
                archive_bandit(proc, unit / "m3/candidates.jsonl", m, unit / "m4/bandit" / algo)
    base = tc / "outputs" / DS / "m2/baselines/pop"
    archive_baseline(proc, idx, MockPopularity(n_items), base)
    return tc, proc, idx


def archive_bandit(proc, cand_path, model, out):
    """eval_ranker_bandit logic for ranked list, final scores and conflict."""
    _, _, _, train, _, test = load_processed(proc)
    seen = seen_items_from_train(train); pop = popularity_from_train(train).to_dict()
    cands = gv.read_candidates(cand_path)
    rows = []
    for u, g in test.groupby("user_id"):
        u = int(u); pos = set(int(i) for i in g["item_id"]); rec = cands[u]
        ctx = gv._context(rec, pop)
        ranked = model.rank_from_candidates(u, rec["items"], seen.get(u, set()), 10, candidate_context=ctx)
        if hasattr(model, "score_candidates_with_gate"):
            final, _ = model.score_candidates_with_gate(u, rec["items"], seen.get(u, set()), candidate_context=ctx)
        else:
            final = model.score_candidates(u, rec["items"], seen.get(u, set()), candidate_context=ctx)
        sem = ctx.get("conflict_reference_scores") or ctx.get("ann_scores")
        rows.append({"user_id": u, "ndcg@10": ndcg_at_k(ranked, pos, 10), "recall@10": recall_at_k(ranked, pos, 10),
                     "avg_conflict": semantic_conflict(ranked, final, sem)[0], "top_items": json.dumps(ranked)})
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "per_user_metrics.csv", index=False)


def archive_baseline(proc, idx, model, out):
    """eval_baselines logic: full-catalog recommend, rank-position scores vs all-history profile."""
    _, _, _, train, _, test = load_processed(proc)
    seen = seen_items_from_train(train)
    emb_map = load_embedding_map(idx, proc)
    rows = []
    for u in sorted(int(x) for x in test["user_id"].unique()):
        recs = model.recommend(u, seen.get(u, set()), 10)
        uvec = user_profile_embedding(u, seen.get(u, set()), emb_map)
        c = semantic_conflict(recs, None, semantic_scores_to_user(recs, uvec, emb_map))[0]
        rows.append({"user_id": u, "avg_conflict": c, "top_items": json.dumps(recs)})
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out / "per_user_metrics.csv", index=False)


def main():
    from scipy.stats import kendalltau
    for x, y in (([3, 2, 1, 0], [0.9, 0.5, 0.7, 0.1]), ([4, 3, 2, 1, 0], [1, 1, 0.2, 0.2, 0.1])):
        assert abs(dr.kendall_tau_b(x, y) - kendalltau(x, y).correlation) < 1e-12
    with tempfile.TemporaryDirectory() as td:
        tc, proc, idx = build_tree(Path(td))
        sem = dr.load_semantics(proc, idx / "embeddings.npy")
        ctx = dr.load_context(proc)
        arms = dr.discover_arms([tc / "outputs"], DS)
        assert len(arms) == 2 * 2 * 3 + 1, arms
        frames, recs = [], []
        for _, a in arms.iterrows():
            rescore = a["variant"] == REF
            df, rec = dr.evaluate_arm(a.to_dict(), sem, ctx, REF, rescore=rescore)
            frames.append(df); recs.append(rec)
            if rescore or a["kind"] == "baseline":
                assert rec["replay_passed"], rec
        cands = gv.read_candidates(tc / "outputs" / DS / "seed_runs/seed_101" / REF / "m3/candidates.jsonl")
        for s in SEEDS:
            frames.append(dr.anchor_rows(cands, sem, ctx, s))
        rows = pd.concat(frames, ignore_index=True)
        tab = dr.arm_table(rows).set_index("arm")
        so, rnd = tab.loc["ANCHOR/semantic_only"], tab.loc["ANCHOR/random"]
        assert so["c_score_mean"] < 1e-9 and so["r_tau_mean"] < 1e-9, so
        assert so["s_abs_mean"] > rnd["s_abs_mean"] and rnd["r_tau_mean"] > 0.3
        # the dense reference is defined for every top-10 item of every scored list
        ref_rows = rows[rows["arm"] == f"{REF}/iql_safety_constrained"]
        assert ref_rows["c_score"].notna().all() and ref_rows["s_abs"].notna().all()
        a_stats = dr.part_a_contrasts(rows, REF, n_draws=300)
        assert len(a_stats) == 9 and a_stats["holm_tail"].between(0, 1).all()
        ab = dr.ablation_contrasts(rows, REF, n_draws=300)
        assert set(ab["removal"]) == {ABL} and len(ab) == 3
        # Part B: re-gate with the dense reference
        for s in SEEDS:
            unit = tc / "outputs" / DS / "seed_runs" / f"seed_{s}" / REF
            res = dr.run_seed_part_b(unit, proc, unit / "m3/candidates.jsonl", s, sem)
            r = res["rows"]
            assert np.nansum(r[r.arm == "PU"]["violation"]) == 0
            assert np.nansum(r[r.arm == "BC"]["violation"]) == 0
            assert res["prop2_violations"] == 0
            assert res["selected_alpha_max_dense"] in gv.ORIGINAL_GRID
            assert r[r.arm == "PU"]["s_abs"].notna().any()
            print(f"seed {s}: dense alpha_max={res['selected_alpha_max_dense']} (published {res['published_alpha_max']}), "
                  f"G-conf={res['G-conf_alpha']} G-acc={res['G-acc_alpha']}, "
                  f"IQL violations={np.nansum(r[r.arm=='IQL']['violation']):.0f}")
        print(pd.DataFrame(recs)[["arm", "kind", "seed", "rescored", "replay_passed", "replay_max_abs_diff"]].to_string(index=False))
        print(a_stats[["contrast", "measure", "effect", "ci_low", "ci_high", "holm_tail"]].round(4).to_string(index=False))
        print("ALL DENSE-REFERENCE TESTS PASSED")


if __name__ == "__main__":
    main()
