from __future__ import annotations

"""Train a BPR-MF baseline using the `implicit` library.

This replaces the older torch-based implementation that was too slow to train
at scale (per-user SGD loop). `implicit`'s implementation is optimized and
supports multi-threading.
"""

import argparse
import pickle
from pathlib import Path

from rga.data.processed import load_processed
from rga.models.baselines.implicit_mf import ImplicitBPRRecommender


def main() -> None:
    p = argparse.ArgumentParser(description="Train BPR-MF baseline (implicit)")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--factors", type=int, default=64)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--learning_rate", type=float, default=0.05)
    p.add_argument("--regularization", type=float, default=0.01)
    p.add_argument("--num_threads", type=int, default=0)
    args = p.parse_args()

    _, _, _, train, _, _ = load_processed(args.processed_dir)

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
    print(f"[BPRMF/implicit] saved -> {args.out_path}")


if __name__ == "__main__":
    main()
