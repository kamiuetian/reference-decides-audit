from __future__ import annotations
from typing import Dict, List, Set
import numpy as np
import pandas as pd
from rga.eval.metrics import precision_at_k, recall_at_k, ndcg_at_k, hitrate_at_k, novelty, diversity_unique_ratio, exploration_rate

def per_user_metrics(
    recs_per_user: Dict[int, List[int]],
    positives_per_user: Dict[int, Set[int]],
    ks: List[int],
    popularity: Dict[int, int]
) -> pd.DataFrame:
    rows = []
    kmax = max(ks) if ks else 10

    for u, recs in recs_per_user.items():
        pos = positives_per_user.get(u, set())
        row = {"user_id": int(u)}

        for k in ks:
            row[f"precision@{k}"] = precision_at_k(recs, pos, k)
            row[f"recall@{k}"] = recall_at_k(recs, pos, k)
            row[f"ndcg@{k}"] = ndcg_at_k(recs, pos, k)
            row[f"hr@{k}"] = hitrate_at_k(recs, pos, k)

        # Beyond-accuracy (computed at kmax)
        top = recs[:kmax]
        row["novelty"] = novelty(top, popularity)
        row["diversity"] = diversity_unique_ratio(top)
        row["exploration_rate"] = exploration_rate(top, popularity)

        rows.append(row)

    if rows:
        return pd.DataFrame(rows)

    # Preserve schema for tiny / degenerate test splits.
    cols = ["user_id"]
    for k in ks:
        cols += [f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"hr@{k}"]
    cols += ["novelty", "diversity", "exploration_rate"]
    return pd.DataFrame(columns=cols)
