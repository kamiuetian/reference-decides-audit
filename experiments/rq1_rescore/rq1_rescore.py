"""RQ1 attribution and test-start re-scoring (EXPERIMENT_PLAN_rq1_rescore.md). Uses the frozen models; no refitting."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import dense_reference as dr
import gate_variants as gv
from rga.eval.semantic import semantic_conflict

ALGOS = {"behavior_cloning": "BC", "iql_tabular": "EV", "iql_prior_ablation": "Prior-only"}


def score_arm(arm: Dict, ctx, ref_variant: str) -> Tuple[Dict[int, Tuple[Optional[Dict[int, float]], List[int]]], Dict]:
    """Rescore one archived arm; returns {user: (final scores, top-10)} and an integrity record."""
    df = pd.read_csv(arm["path"])
    users = [int(u) for u in df["user_id"]]
    saved = {int(u): (json.loads(t) if isinstance(t, str) else []) for u, t in zip(df["user_id"], df["top_items"])}
    unit = Path(arm["path"]).parents[3]
    mpath = unit / arm["exp"] / "models" / dr.MODEL_FILES[arm["algo"]]
    cpath = dr.find_candidates(unit, ref_variant)
    with mpath.open("rb") as h:
        model = pickle.load(h)
    cands = gv.read_candidates(cpath)
    scored = dr.rescore_arm(model, arm["algo"], cands, ctx, users)
    mism = sum(1 for u in users if scored.get(u, (None, []))[1] != saved.get(u, []))
    return scored, {"arm": ALGOS[arm["algo"]], "seed": int(arm["seed"]), "users": len(users), "rank_mismatch": int(mism),
                    "candidates": str(cpath)}


def retrieval_lists(cands: Dict[int, Dict], ctx, users) -> Dict[int, Tuple[Dict[int, float], List[int]]]:
    out = {}
    for u in users:
        rec = cands.get(int(u))
        s = ctx.train_seen.get(int(u), set())
        pool = [int(i) for i in (rec or {}).get("items", []) if int(i) not in s]
        if not pool:
            out[int(u)] = (None, []); continue
        cs = rec.get("candidate_scores") or {}
        final = gv._normalize({i: float(cs.get(i, 0.0)) for i in pool})
        out[int(u)] = (final, gv._rank(final))
    return out


def measure(lists: Dict[str, Dict[int, Tuple]], bc_scores: Dict[int, Dict[int, float]], sem, seed: int, ref: str) -> pd.DataFrame:
    """Per user and arm: Conf (own scores), C_b (BC's scores), R_tau under one reference."""
    rows = []
    for arm, per_user in lists.items():
        for u, (final, ranked) in per_user.items():
            row = {"seed": seed, "reference": ref, "arm": arm, "user_id": int(u),
                   "own": np.nan, "c_b": np.nan, "r_tau": np.nan}
            if ranked:
                a = sem.ref(u, ranked, "state3")
                if a:
                    m = dr.list_measures(ranked, final, a, "")
                    row["own"], row["r_tau"] = m["c_score"], m["r_tau"]
                    b = bc_scores.get(int(u))
                    if b:
                        row["c_b"] = float(semantic_conflict(ranked, b, a)[0])
            rows.append(row)
    return pd.DataFrame(rows)


def contrasts(rows: pd.DataFrame, n_draws: int = 10_000) -> pd.DataFrame:
    out = []
    pairs = (("EV", "BC"), ("Prior-only", "BC"), ("EV", "Prior-only"), ("Retrieval", "BC"))
    for ref, g in rows.groupby("reference"):
        for a, b in pairs:
            for m in ("own", "c_b", "r_tau"):
                diff, _, _ = gv.paired_matrix(g, a, b, m)
                r = gv.shared_user_bootstrap(diff, n_draws=n_draws)
                out.append({"reference": ref, "contrast": f"{a} - {b}", "measure": m, **r})
    return pd.DataFrame(out)
