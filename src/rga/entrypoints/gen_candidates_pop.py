from __future__ import annotations
import argparse, json, time
from pathlib import Path
from typing import Dict, List

import pandas as pd

from rga.data.processed import load_processed, seen_items_from_train, popularity_from_train

def main() -> None:
    p = argparse.ArgumentParser(description="Generate per-user candidates using popularity only (No-ANN ablation)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--per_user_topN", type=int, default=200)
    p.add_argument("--exp_id", type=str, default="m3")
    p.add_argument("--log_dir", type=str, default="outputs")
    p.add_argument("--variant_name", type=str, default="")
    p.add_argument("--preset_name", type=str, default="")
    p.add_argument("--dataset_profile", type=str, default="")
    p.add_argument("--candidate_config_hash", type=str, default="")
    p.add_argument("--candidate_config_json", type=str, default="")
    args = p.parse_args()

    users, items, inter, train, val, test = load_processed(args.processed_dir)
    seen = seen_items_from_train(train)
    pop = popularity_from_train(train).to_dict()

    out_dir = Path(args.log_dir) / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "candidates.jsonl"

    # Pre-rank items by popularity once
    ranked_items = [int(i) for i, _ in sorted(pop.items(), key=lambda x: (-x[1], x[0]))]
    n_users = 0

    with out_path.open("w", encoding="utf-8") as fw:
        for u in users["user_id"].tolist():
            u = int(u)
            sset = seen.get(u, set())
            cand = []
            for it in ranked_items:
                if it in sset:
                    continue
                cand.append(it)
                if len(cand) >= args.per_user_topN:
                    break
            fw.write(json.dumps({"user_id": u, "candidates": cand}) + "\n")
            n_users += 1

    try:
        expected_candidate_config = json.loads(args.candidate_config_json) if args.candidate_config_json else {}
    except Exception:
        expected_candidate_config = {"parse_error": True, "raw": args.candidate_config_json[:1000]}
    meta = {
        "schema_version": "rq23_config_guard_v8",
        "timestamp": int(time.time()),
        "variant": args.variant_name or None,
        "rq23_preset": args.preset_name or None,
        "dataset_profile": args.dataset_profile or None,
        "candidate_config_hash": args.candidate_config_hash or None,
        "expected_candidate_config": expected_candidate_config,
        "processed_dir": str(args.processed_dir),
        "mode": "pop",
        "per_user_topN": args.per_user_topN,
        "n_users": n_users,
    }
    (out_dir / "candidates_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[No-ANN] wrote candidates -> {out_path} for {n_users} users")

if __name__ == "__main__":
    main()
