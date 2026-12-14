from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

class SASRecModel(nn.Module):
    def __init__(self, n_items: int, dim: int, n_heads: int, n_layers: int, max_len: int):
        super().__init__()
        self.n_items = n_items
        self.dim = dim
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)  # 0 pad
        self.pos_emb = nn.Embedding(max_len, dim)
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=n_heads, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: [B, L] with item ids in [1..n_items], 0 padding
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(seq) + self.pos_emb(pos)
        x = self.enc(x)
        # representation of last position
        h = x[:, -1, :]
        return h

@dataclass
class SASRecTiny:
    dim: int = 64
    n_heads: int = 2
    n_layers: int = 1
    max_len: int = 50
    lr: float = 1e-3
    epochs: int = 2
    seed: int = 42
    device: str = "cuda"

    n_items: int = 0
    model: Optional[SASRecModel] = None

    def fit(self, train_df: pd.DataFrame) -> "SASRecTiny":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"

        self.n_items = int(train_df["item_id"].max()) + 1
        self.model = SASRecModel(self.n_items, self.dim, self.n_heads, self.n_layers, self.max_len).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # build per-user sequences
        train_df = train_df.sort_values(["user_id","timestamp"])
        histories: Dict[int, List[int]] = {}
        for u, g in train_df.groupby("user_id"):
            histories[int(u)] = [int(x)+1 for x in g["item_id"].tolist()]  # +1 to reserve 0 for pad

        users = list(histories.keys())
        rng = np.random.default_rng(self.seed)

        for ep in range(self.epochs):
            rng.shuffle(users)
            losses = []
            for u in users:
                seq = histories[u]
                if len(seq) < 2:
                    continue
                # use last max_len items
                seq = seq[-self.max_len:]
                x = seq[:-1]
                y = seq[-1]
                # pad to max_len-1 -> max_len
                pad_len = self.max_len - len(x)
                x_pad = [0]*pad_len + x
                x_t = torch.tensor([x_pad], dtype=torch.long, device=self.device)
                y_t = torch.tensor([y], dtype=torch.long, device=self.device)

                h = self.model(x_t)
                logits = self.model.item_emb.weight @ h[0]  # [n_items+1]
                loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), y_t)
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(float(loss.detach().cpu().item()))
            print(f"[SASRecTiny] epoch {ep+1}/{self.epochs} loss={sum(losses)/max(1,len(losses)):.4f}")

        return self

    def recommend(self, user_id: int, seen: Set[int], k: int, history: List[int]) -> List[int]:
        assert self.model is not None
        # history is item_id in [0..n_items-1]
        seq = [int(x)+1 for x in history][-self.max_len:]  # +1 offset
        if not seq:
            return [i for i in range(self.n_items) if i not in seen][:k]
        x = seq[-(self.max_len-1):]
        pad_len = self.max_len - len(x)
        x_pad = [0]*pad_len + x
        x_t = torch.tensor([x_pad], dtype=torch.long, device=self.device)
        with torch.no_grad():
            h = self.model(x_t)
            scores = (self.model.item_emb.weight @ h[0]).detach().cpu().numpy().astype(float)
        # convert back: index 0 is pad; item i corresponds to i-1
        scores[0] = -1e9
        # block seen (offset by +1)
        for it in seen:
            scores[int(it)+1] = -1e9
        idx = np.argsort(scores)[::-1]
        recs = []
        for t in idx:
            if t == 0: 
                continue
            item = int(t-1)
            recs.append(item)
            if len(recs) >= k:
                break
        return recs
