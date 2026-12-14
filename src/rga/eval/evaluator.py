from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple
import json
import time

import numpy as np
import pandas as pd

from rga.data.processed import load_processed, build_user_histories, seen_items_from_train, popularity_from_train
from rga.eval.metrics import aggregate_at_ks

@dataclass
class EvalConfig:
    k_list: List[int]
    exp_id: str = "m2"
    log_dir: str = "outputs"

def evaluate_pop(processed_dir: str, cfg: EvalConfig, model) -> Dict[str, float]:
    users, items, inter, train, val, test = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in test.groupby("user_id")}
    recs_per_user: Dict[int, List[int]] = {}
    for u in positives.keys():
        recs_per_user[u] = model.recommend(u, seen.get(u, set()), max(cfg.k_list))
    pop = popularity_from_train(train).to_dict()
    metrics = aggregate_at_ks(recs_per_user, positives, cfg.k_list, pop)
    return metrics

def evaluate_itemknn(processed_dir: str, cfg: EvalConfig, model) -> Dict[str, float]:
    users, items, inter, train, val, test = load_processed(processed_dir)
    seen = seen_items_from_train(train)
    positives = {int(u): set(int(i) for i in g["item_id"].tolist()) for u, g in test.groupby("user_id")}
    recs_per_user: Dict[int, List[int]] = {}
    for u in positives.keys():
        recs_per_user[u] = model.recommend(u, seen.get(u, set()), max(cfg.k_list))
    pop = popularity_from_train(train).to_dict()
    metrics = aggregate_at_ks(recs_per_user, positives, cfg.k_list, pop)
    return metrics

def dump_metrics(metrics: Dict[str, float], cfg: EvalConfig, model_name: str) -> str:
    exp = Path(cfg.log_dir) / cfg.exp_id / "baselines" / model_name
    exp.mkdir(parents=True, exist_ok=True)
    out = exp / "metrics.json"
    payload = dict(metrics)
    payload["timestamp"] = int(time.time())
    out.write_text(json.dumps(payload, indent=2))
    return str(out)
