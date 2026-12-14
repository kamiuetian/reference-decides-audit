"""Held-out outcome grids for the per-user gate (EXPERIMENT_PLAN_heldout.md, part K).

For every test user and every alpha on the fine grid, the mixed list is rebuilt exactly as in
robust_criterion.build_grids and scored on outcomes the gate does not select on:
  - ndcg@10 (integrity check against the R_ID run),
  - strict_ndcg: NDCG@10 with positives = test views with watch ratio >= 2,
  - liked_share / n_labeled: share of list items liked (watch ratio >= 2) among list items that carry a
    label in KuaiRec's fully observed small matrix,
  - text-reference measures (own-score conflict, C_b, R_tau) for each supplied reference.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, popularity_from_train, seen_items_from_train
from rga.eval.metrics import ndcg_at_k
from rga.eval.semantic import semantic_conflict

import gate_variants as gv
import common_score as cs

K = 10
FG = gv.FINE_GRID


def small_matrix_labels(processed_dir: Path, small_matrix: Path, hi: float = 2.0) -> Dict[int, Dict[int, int]]:
    """Per user: {item_id: 1 if watch_ratio >= hi else 0} for every small-matrix pair."""
    p = Path(processed_dir)
    users = pd.read_csv(p / "users.csv")[["user_id", "user_raw"]]
    items = pd.read_csv(p / "items.csv")[["item_id", "item_raw"]]
    raw = pd.read_csv(small_matrix, usecols=["user_id", "video_id", "watch_ratio"])
    raw = raw.rename(columns={"user_id": "user_raw", "video_id": "item_raw"})
    raw = raw.groupby(["user_raw", "item_raw"], as_index=False)["watch_ratio"].max()
    j = raw.merge(users, on="user_raw").merge(items, on="item_raw")
    return {int(u): dict(zip(g.item_id.astype(int), (g.watch_ratio >= hi).astype(int))) for u, g in j.groupby("user_id")}


def outcome_grid(model, processed_dir: Path, candidates: Dict[int, Dict], seed: int,
                 strict_pos: Dict[int, set], labels: Dict[int, Dict[int, int]], sems: Dict[str, object]) -> pd.DataFrame:
    _, _, _, train, _, test = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in test.groupby("user_id")}
    rows = []
    for u, relevant in positives.items():
        rec = candidates.get(int(u))
        if not rec or not rec.get("items"):
            continue
        items = rec["items"]
        ctx = gv._context(rec, pop)
        user_seen = seen.get(int(u), set())
        iql_scores = model.iql_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        bc_scores = model.behavior_model.score_candidates(int(u), items, user_seen, candidate_context=ctx)
        eligible = sorted(set(int(i) for i in iql_scores) | set(int(i) for i in bc_scores))
        if not eligible:
            continue
        iql_norm = gv._normalize({i: float(iql_scores.get(i, 0.0)) for i in eligible})
        bc_norm = gv._normalize({i: float(bc_scores.get(i, 0.0)) for i in eligible})
        q_full = {i: float(iql_norm.get(i, 0.0)) for i in eligible}
        b_full = {i: float(bc_norm.get(i, 0.0)) for i in eligible}
        refs = {t: s.ref(int(u), eligible, "state3") for t, s in sems.items()}
        sp = strict_pos.get(int(u), set())
        lab = labels.get(int(u), {})
        for alpha in FG:
            mixed = {int(i): float(alpha) * float(iql_norm.get(i, 0.0))
                     + (1.0 - float(alpha)) * float(bc_norm.get(i, 0.0)) for i in eligible}
            ranked = gv._rank(mixed)
            top = ranked[:K]
            r = {"seed": int(seed), "user_id": int(u), "a": round(float(alpha), 2),
                 "ndcg@10": float(ndcg_at_k(ranked, relevant, K)),
                 "strict_ndcg": float(ndcg_at_k(ranked, sp, K)) if sp else np.nan}
            lv = [lab[i] for i in top if i in lab]
            r["n_labeled"] = len(lv)
            r["liked_share"] = float(np.mean(lv)) if lv else np.nan
            for t, ref in refs.items():
                if ref:
                    r[f"{t}_own"] = float(semantic_conflict(ranked, mixed, ref)[0])
                    m = cs.common_measures(ranked, q_full, b_full, ref)
                    r[f"{t}_c_b"], r[f"{t}_r_tau"] = m["c_b"], m["r_tau"]
                else:
                    r[f"{t}_own"] = r[f"{t}_c_b"] = r[f"{t}_r_tau"] = np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def run_seed(unit_dir: Path, processed_dir: Path, candidates_path: Path, seed: int, strict_pos, labels, sems) -> pd.DataFrame:
    with (Path(unit_dir) / "m4/models/ranker_iql_safe.pkl").open("rb") as h:
        model = pickle.load(h)
    return outcome_grid(model, processed_dir, gv.read_candidates(candidates_path), seed, strict_pos, labels, sems)
