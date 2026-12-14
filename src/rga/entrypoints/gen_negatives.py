from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from rga.data.neg_sampling import NegSampleCfg, sample_pairs, write_eval_pairs

def main() -> None:
    p = argparse.ArgumentParser(description="Generate negative samples for eval pairs")
    p.add_argument("--processed_dir", type=str, required=True, help="Processed dataset root (contains splits/)")
    p.add_argument("--split", choices=["val", "test", "both"], default="both")
    p.add_argument("--negatives_per_pos", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    proc = Path(args.processed_dir)
    items = pd.read_csv(proc / "items.csv")
    n_items = int(items["item_id"].max()) + 1 if "item_id" in items.columns else items.shape[0]
    cfg = NegSampleCfg(negatives_per_pos=args.negatives_per_pos, seed=args.seed)

    val_pairs = None
    test_pairs = None
    if args.split in ("val", "both"):
        val = pd.read_csv(proc / "splits" / "val.csv")
        val_pairs = sample_pairs(val, n_items, cfg)
    if args.split in ("test", "both"):
        test = pd.read_csv(proc / "splits" / "test.csv")
        test_pairs = sample_pairs(test, n_items, cfg)

    write_eval_pairs(proc, val_pairs, test_pairs)
    print("[NEG] wrote pairs to", proc / "eval")

if __name__ == "__main__":
    main()
