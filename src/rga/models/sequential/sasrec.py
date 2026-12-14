from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set
import numpy as np

@dataclass
class SASRecMini:
    n_items: int
    dim: int = 64
    n_layers: int = 1
    n_heads: int = 2
    max_len: int = 50
    lr: float = 0.001
    epochs: int = 1
    seed: int = 42
    device: str = "cpu"

    model: "object" | None = None  # torch.nn.Module

    def fit(self, train_df, histories: Dict[int, list]) -> "SASRecMini":
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        self.n_items = int(train_df["item_id"].max()) + 1

        class SeqModel(nn.Module):
            def __init__(self, n_items, dim, n_layers, n_heads, max_len):
                super().__init__()
                self.emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
                encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=n_heads, batch_first=True)
                self.enc = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
                self.max_len = max_len
                self.dim = dim
            def forward(self, seq):
                x = self.emb(seq) * (self.dim ** 0.5)
                x = self.enc(x)
                h = x[:, -1, :]
                return h

        model = SeqModel(self.n_items, self.dim, self.n_layers, self.n_heads, self.max_len).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)

        rng = np.random.default_rng(self.seed)
        users = list(histories.keys())
        for _ in range(self.epochs):
            for u in users:
                seq = histories[u][-self.max_len:]
                if len(seq) < 2:
                    continue
                x = torch.tensor([seq[:-1]], dtype=torch.long, device=self.device)
                y = torch.tensor([seq[-1]], dtype=torch.long, device=self.device)
                h = model(x)
                logits = (model.emb.weight @ h[0]).unsqueeze(0)
                loss = torch.nn.functional.cross_entropy(logits, y)
                opt.zero_grad(); loss.backward(); opt.step()

        self.model = model
        return self

    def recommend(self, user_id: int, seen: Set[int], k: int, history: list | None = None) -> List[int]:
        if self.model is None:
            raise RuntimeError("Model not fit")
        import torch
        seq = (history or [])[-self.max_len:]
        if not seq:
            all_ids = [i for i in range(self.n_items) if i not in seen]
            return all_ids[:k]
        x = torch.tensor([seq], dtype=torch.long, device=self.device)
        h = self.model(x)
        scores = (self.model.emb.weight @ h[0]).detach().cpu().numpy().astype(float)
        scores[list(seen)] = -1e9
        idx = np.argsort(scores)[::-1][:k]
        return [int(i) for i in idx]
