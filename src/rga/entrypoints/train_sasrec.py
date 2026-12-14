from __future__ import annotations
import argparse, pickle
from pathlib import Path
import torch

from rga.data.processed import load_processed, build_user_histories
from rga.models.sequential.sasrec_tiny import SASRecTiny

def main() -> None:
    p = argparse.ArgumentParser(description="Train SASRecTiny baseline")
    p.add_argument("--processed_dir", type=str, required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    _, _, _, train, _, _ = load_processed(args.processed_dir)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model = SASRecTiny(epochs=args.epochs, device=device).fit(train)

    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_path, "wb") as f:
        pickle.dump(model, f)
    print(f"[SASRecTiny] saved -> {args.out_path}")

if __name__ == "__main__":
    main()
