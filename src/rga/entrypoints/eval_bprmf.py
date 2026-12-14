from __future__ import annotations

"""Evaluate the BPR-MF baseline trained with `implicit`.

For full per-user dumps and bootstrap CIs, prefer:

    python -m rga.entrypoints.eval_baselines --model bprmf ...
"""

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.sparse as sp

from rga.data.processed import load_processed, popularity_from_train
from rga.eval.metrics import aggregate_at_ks


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate BPR-MF baseline (implicit)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--exp_id", type=str, default="m2")
    p.add_argument("--log_dir", type=str, default="outputs")
    p.add_argument("--k_list", type=int, nargs="+", default=[5, 10])
    args = p.parse_args()

    with open(args.model_path, "rb") as f:
        model = pickle.load(f)

    users, items, inter, train, val, test = load_processed(args.processed_dir)
    pop = popularity_from_train(train).to_dict()
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in test.groupby("user_id")}

    n_users = int(train["user_id"].max()) + 1
    n_items = int(train["item_id"].max()) + 1
    u = train["user_id"].to_numpy(np.int32, copy=False)
    i = train["item_id"].to_numpy(np.int32, copy=False)
    data = np.ones_like(u, dtype=np.float32)
    user_items = sp.csr_matrix((data, (u, i)), shape=(n_users, n_items), dtype=np.float32)

    kmax = max(args.k_list)

    # batch recommend
    ids = model.recommend_all(user_items, N=kmax)

    recs_per_user: Dict[int, List[int]] = {}
    for uid in positives.keys():
        recs_per_user[int(uid)] = [int(x) for x in ids[int(uid), :kmax].tolist()]

    metrics = aggregate_at_ks(recs_per_user, positives, args.k_list, pop)

    out_dir = Path(args.log_dir) / args.exp_id / "baselines" / "bprmf"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    payload = dict(metrics)
    payload["timestamp"] = int(time.time())
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"[BPRMF/implicit] metrics -> {out_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
