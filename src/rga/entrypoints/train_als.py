from __future__ import annotations

"""Train an implicit-feedback ALS baseline using the `implicit` library."""

import argparse
import pickle
from pathlib import Path

from rga.data.processed import load_processed
from rga.models.baselines.implicit_mf import ImplicitALSRecommender


def main() -> None:
    p = argparse.ArgumentParser(description="Train ALS baseline (implicit)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--factors", type=int, default=64)
    p.add_argument("--iterations", type=int, default=15)
    p.add_argument("--regularization", type=float, default=0.01)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--num_threads", type=int, default=0)
    args = p.parse_args()

    _, _, _, train, _, _ = load_processed(args.processed_dir)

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
    print(f"[ALS/implicit] saved -> {args.out_path}")


if __name__ == "__main__":
    main()
