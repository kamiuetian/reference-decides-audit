from __future__ import annotations
import argparse
import pickle
from pathlib import Path

import pandas as pd

from rga.data.processed import load_processed, build_user_histories
from rga.models.baselines.popularity import PopularityRecommender
from rga.models.baselines.itemknn import ItemKNNRecommender
from rga.models.baselines.implicit_mf import ImplicitALSRecommender, ImplicitBPRRecommender

def main() -> None:
    p = argparse.ArgumentParser(description="Train baseline recommender")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--model", choices=["pop", "itemknn", "als", "bprmf"], required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--topn_sim", type=int, default=50, help="ItemKNN neighbors per item")
    p.add_argument("--num_threads", type=int, default=0, help="Threads for ItemKNN (implicit)")
    # MF baselines (implicit)
    p.add_argument("--factors", type=int, default=64, help="Latent factors for ALS/BPRMF")
    p.add_argument("--iterations", type=int, default=15, help="Iterations for ALS/BPRMF")
    p.add_argument("--regularization", type=float, default=0.01, help="Regularization for ALS/BPRMF")
    p.add_argument("--learning_rate", type=float, default=0.05, help="Learning rate for BPRMF")
    p.add_argument("--alpha", type=float, default=1.0, help="Confidence scaling for ALS")
    args = p.parse_args()

    _, _, _, train, val, test = load_processed(args.processed_dir)

    if args.model == "pop":
        model = PopularityRecommender.from_train(train)
        Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_path, "wb") as f:
            pickle.dump(model, f)
    elif args.model == "itemknn":
        model = ItemKNNRecommender(n_items=0, topn_sim=args.topn_sim, num_threads=args.num_threads).fit(train)
        Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_path, "wb") as f:
            pickle.dump(model, f)
    elif args.model == "als":
        model = ImplicitALSRecommender(
            factors=args.factors,
            iterations=args.iterations,
            regularization=args.regularization,
            alpha=args.alpha,
            num_threads=args.num_threads,
        ).fit(train)
        Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_path, "wb") as f:
            pickle.dump(model, f)
    elif args.model == "bprmf":
        model = ImplicitBPRRecommender(
            factors=args.factors,
            iterations=args.iterations,
            learning_rate=args.learning_rate,
            regularization=args.regularization,
            num_threads=args.num_threads,
        ).fit(train)
        Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_path, "wb") as f:
            pickle.dump(model, f)
    else:
        raise ValueError(f"Unknown model: {args.model}")

    print(f"[M2] Saved model to {args.out_path}")

if __name__ == "__main__":
    main()
