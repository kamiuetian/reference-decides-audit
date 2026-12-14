import argparse, json, time
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from rga.config import load_cfg, save_resolved
from rga.utils.paths import project_paths
from rga.utils.seed import seed_all

def _toy_data(n_users: int, n_items: int, density: float, seed: int):
    rng = np.random.default_rng(seed)
    gt = (rng.random((n_users, n_items)) < density).astype(int)
    popularity = gt.sum(axis=0) + rng.poisson(1.0, size=n_items)
    return gt, popularity

def _candidate_gen_stub(popularity: np.ndarray, pool_size: int, rng: np.random.Generator):
    scores = popularity + rng.normal(0, 0.5, size=popularity.shape[0])
    top = np.argsort(scores)[::-1][:pool_size]
    return top

def _ranker_stub(pool_idx: np.ndarray, user_vec: np.ndarray, rng: np.random.Generator, topk: int):
    item_emb = rng.normal(0, 1, size=(len(pool_idx), 16))
    denom = (np.linalg.norm(item_emb, axis=1) * (np.linalg.norm(user_vec) + 1e-9)) + 1e-9
    scores = (item_emb @ user_vec) / denom
    order = np.argsort(scores)[::-1][:topk]
    return pool_idx[order]

def _metrics_at_k(gt_row: np.ndarray, recs: np.ndarray, k: int):
    recs = recs[:k]
    rel = gt_row[recs]
    precision = rel.sum() / max(k, 1)
    recall = rel.sum() / max(gt_row.sum(), 1)
    hr = 1.0 if rel.sum() > 0 else 0.0
    gains = rel / np.log2(np.arange(2, len(recs) + 2))
    dcg = gains.sum()
    ideal = np.sort(gt_row)[::-1][:k]
    idcg = (ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()
    ndcg = dcg / (idcg if idcg > 0 else 1.0)
    return dict(precision=precision, recall=recall, hr=hr, ndcg=ndcg)

def _novelty_diversity(recs: np.ndarray, popularity: np.ndarray):
    novelty = float(np.mean(1.0 / (1.0 + popularity[recs])))
    diversity = float(0.75)  # placeholder value
    return novelty, diversity

def _exploration_reward_stub(recs: np.ndarray, pool_idx: np.ndarray):
    exploration_rate = float(np.mean(~np.isin(recs, pool_idx[:10])))
    cumulative_reward = float(np.random.random() * 0.5 + 0.5)
    return exploration_rate, cumulative_reward

def run(conf_dir: str = "conf"):
    cfg = load_cfg(conf_dir)
    seed_all(cfg.train.seed)
    paths = project_paths(outputs=cfg.train.log_dir, exp_id=cfg.train.exp_id)

    resolved = dict(
        dataset=OmegaConf.load(f"{conf_dir}/dataset.yaml"),
        model=OmegaConf.load(f"{conf_dir}/model.yaml"),
        train=OmegaConf.load(f"{conf_dir}/train.yaml"),
        eval=OmegaConf.load(f"{conf_dir}/eval.yaml"),
    )
    save_resolved(resolved, str(paths.cfg_dump))

    rng = np.random.default_rng(cfg.train.seed)
    gt, popularity = _toy_data(cfg.dataset.n_users, cfg.dataset.n_items, cfg.dataset.density, cfg.dataset.seed)

    rows = []
    for u in range(cfg.dataset.n_users):
        pool = _candidate_gen_stub(popularity, cfg.model.candidate_pool_size, rng)
        user_vec = rng.normal(0, 1, size=16)
        recs = _ranker_stub(pool, user_vec, rng, cfg.model.topk)

        m_agg = {}
        for k in cfg.eval.k_list:
            m = _metrics_at_k(gt[u], recs, k)
            for key, val in m.items():
                m_agg[f"{key}@{k}"] = float(val)

        novelty, diversity = _novelty_diversity(recs, popularity)
        exploration_rate, cum_reward = _exploration_reward_stub(recs, pool)

        m_agg["novelty"] = novelty
        m_agg["diversity"] = diversity
        m_agg["exploration_rate"] = exploration_rate
        m_agg["cumulative_reward"] = cum_reward
        rows.append(m_agg)

    import pandas as pd
    df = pd.DataFrame(rows)
    metrics = {col: float(df[col].mean()) for col in df.columns}
    import time as _time
    metrics["timestamp"] = int(_time.time())
    metrics["seed"] = cfg.train.seed

    with open(paths.metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    (paths.artifacts / "index.built").write_text("ok\n")
    (paths.artifacts / "model.checkpoint").write_text("ok\n")
    print(f"[SMOKE] wrote metrics to {paths.metrics_file}")
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf_dir", type=str, default="conf")
    args = parser.parse_args()
    run(conf_dir=args.conf_dir)
