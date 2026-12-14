from __future__ import annotations
import argparse, pickle
from pathlib import Path
import torch

from rga.data.processed import load_processed
from rga.models.gnn.lightgcn import LightGCN

def main() -> None:
    p = argparse.ArgumentParser(description="Train LightGCN baseline")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--reg", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    _, _, _, train, _, _ = load_processed(args.processed_dir)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model = LightGCN(
        dim=args.dim,
        n_layers=args.layers,
        epochs=args.epochs,
        lr=args.lr,
        reg=args.reg,
        batch_size=args.batch_size,
        device=device,
    ).fit(train)

    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_path, "wb") as f:
        pickle.dump(model, f)

    print(f"[LightGCN] saved -> {args.out_path}")

if __name__ == "__main__":
    main()
