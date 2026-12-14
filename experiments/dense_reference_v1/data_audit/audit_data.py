"""Read-only audit of the processed data behind the published SALSARec runs.

Answers, from the frozen Kaggle outputs, the reviewer's construct questions:
  1. Which interaction columns exist; how positives were labelled.
  2. Which reward channels exist; the reward configuration actually used.
  3. What item text was given to the sentence encoder.
  4. How often the conflict/semantic reference is zero in candidate pools.
Prints a JSON report and writes it to /kaggle/working/data_audit_<dataset>.json.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = sys.argv[1] if len(sys.argv) > 1 else "kuairec"
REF = {"kuairec": "rq23_kuairec_safeope_safety_iql",
       "kuairand": "rq23_kuairand_confirmatory_top300_qgen"}[DATASET]
INPUT = Path("/kaggle/input")


def first(pattern):
    hits = sorted(glob.glob(str(INPUT / "**" / pattern), recursive=True), key=len)
    return Path(hits[0]) if hits else None


report = {"dataset": DATASET}
proc = first(f"data/processed/{DATASET}/interactions.csv")
report["processed_dir"] = str(proc.parent) if proc else None
if proc:
    inter = pd.read_csv(proc)
    report["interactions_rows"] = int(len(inter))
    report["interactions_columns"] = list(inter.columns)
    for col in ("label", "click", "like", "follow", "play_time", "play_time_norm",
                "is_click", "is_like", "is_follow", "long_view", "watch_ratio"):
        if col in inter.columns:
            s = pd.to_numeric(inter[col], errors="coerce")
            report[f"col_{col}"] = {"mean": float(s.mean()), "nonzero_share": float((s > 0).mean()),
                                    "n_unique": int(s.nunique())}
    items = pd.read_csv(proc.parent / "items.csv")
    report["items_rows"] = int(len(items))
    report["items_columns"] = list(items.columns)
    title = items.get("title", pd.Series([""] * len(items))).fillna("").astype(str)
    feats = items.get("item_features", pd.Series([""] * len(items))).fillna("").astype(str)
    report["title_nonempty_share"] = float((title.str.strip() != "").mean())
    report["item_features_nonempty_share"] = float((feats.str.strip() != "").mean())
    report["item_text_examples"] = [{"title": t[:120], "item_features": f[:200]}
                                    for t, f in zip(title.head(8), feats.head(8))]
    has_cjk = (title + feats).str.contains(r"[一-鿿]", regex=True)
    report["item_text_contains_chinese_share"] = float(has_cjk.mean())
    report["split_rows"] = {s: int(len(pd.read_csv(proc.parent / "splits" / f"{s}.csv")))
                            for s in ("train", "val", "test") if (proc.parent / "splits" / f"{s}.csv").exists()}

raw = first(f"data/raw/{DATASET}/user_behavior.csv")
if raw:
    head = pd.read_csv(raw, nrows=5)
    report["raw_user_behavior_columns"] = list(head.columns)
    report["raw_user_behavior_target"] = os.path.realpath(raw)

# Text actually passed to the encoder: look for the encoder's item-text dump or index metadata.
for pat in (f"indices/{DATASET}/llm-st-*/**/*.json", f"indices/{DATASET}/llm-st-*/*.txt",
            f"indices/{DATASET}/**/meta*.json"):
    hits = sorted(glob.glob(str(INPUT / "**" / pat), recursive=True))
    if hits:
        report.setdefault("index_files", []).extend(hits[:10])

# Reward / learner configuration used by seed 101 of the published reference.
unit = first(f"outputs/{DATASET}/seed_runs/seed_101/{REF}/m4/models/iql_config.json")
if unit:
    cfg = json.loads(unit.read_text())
    report["iql_config_seed101"] = cfg
preset = first(f"outputs/{DATASET}/seed_runs/seed_101/{REF}/seed_unit_manifest.json")
if preset:
    man = json.loads(preset.read_text())
    report["seed_unit_manifest_keys"] = list(man)[:40]
    for k in ("preset", "config", "bandit", "reward"):
        if k in man:
            report[f"manifest_{k}"] = man[k]

# Conflict / semantic reference sparsity in the published candidate pool.
cands = first(f"outputs/{DATASET}/seed_runs/seed_101/{REF}/m3/candidates.jsonl") or \
        first(f"outputs/{DATASET}/{REF}/m3/candidates.jsonl")
if cands:
    n_users = n_items = n_ann_pos = users_all_zero = 0
    keys = set()
    pool_sizes = []
    for line in open(cands, encoding="utf-8"):
        if not line.strip():
            continue
        obj = json.loads(line)
        keys |= set(obj)
        ref = obj.get("conflict_reference_scores", obj.get("ann_scores"))
        c = obj.get("candidates", [])
        pool_sizes.append(len(c))
        if ref is None:
            continue
        arr = np.asarray(ref, dtype=float)
        n_users += 1
        n_items += arr.size
        n_ann_pos += int((arr > 0).sum())
        users_all_zero += int(not (arr != 0).any())
    report["candidates_path"] = str(cands)
    report["candidate_record_keys"] = sorted(keys)
    report["reference_field_used"] = ("conflict_reference_scores" if "conflict_reference_scores" in keys
                                      else "ann_scores")
    report["reference_nonzero_share_of_candidates"] = n_ann_pos / max(n_items, 1)
    report["reference_users"] = n_users
    report["reference_users_all_zero"] = users_all_zero
    report["mean_pool_size"] = float(np.mean(pool_sizes)) if pool_sizes else None

# Reference sparsity inside the published top-10 lists (PU arm, seed 101).
pu = first(f"outputs/{DATASET}/seed_runs/seed_101/{REF}/m4/bandit/iql_safety_constrained/per_user_metrics.csv")
if pu and cands:
    ref_by_user = {}
    for line in open(cands, encoding="utf-8"):
        if line.strip():
            obj = json.loads(line)
            ref = obj.get("conflict_reference_scores", obj.get("ann_scores"))
            if ref is not None:
                ref_by_user[int(obj["user_id"])] = dict(zip(obj["candidates"], ref))
    df = pd.read_csv(pu)
    zero_items = total = lists_all_zero = lists = 0
    for u, top in zip(df["user_id"], df["top_items"]):
        items = json.loads(top) if isinstance(top, str) else []
        ref = ref_by_user.get(int(u))
        if not items or ref is None:
            continue
        vals = [float(ref.get(int(i), 0.0)) for i in items]
        lists += 1
        total += len(vals)
        zero_items += sum(v == 0 for v in vals)
        lists_all_zero += int(all(v == 0 for v in vals))
    report["top10_reference_zero_share"] = zero_items / max(total, 1)
    report["top10_lists_all_zero_reference"] = lists_all_zero
    report["top10_lists"] = lists

out = Path("/kaggle/working") / f"data_audit_{DATASET}.json"
out.write_text(json.dumps(report, indent=1, default=str))
print(json.dumps(report, indent=1, default=str))
