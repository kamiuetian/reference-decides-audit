from __future__ import annotations
from dataclasses import dataclass
from typing import List, Set, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import torch

def build_norm_adj(n_users: int, n_items: int, df: pd.DataFrame, device: str) -> torch.Tensor:
    # Build normalized adjacency for LightGCN: A_hat = D^{-1/2} A D^{-1/2}
    # nodes: users [0..n_users-1], items [n_users..n_users+n_items-1]
    u = torch.tensor(df["user_id"].values, dtype=torch.long, device=device)
    i = torch.tensor(df["item_id"].values, dtype=torch.long, device=device) + n_users

    rows = torch.cat([u, i], dim=0)
    cols = torch.cat([i, u], dim=0)
    vals = torch.ones(rows.size(0), dtype=torch.float32, device=device)

    n_nodes = n_users + n_items
    A = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, size=(n_nodes, n_nodes)).coalesce()

    deg = torch.sparse.sum(A, dim=1).to_dense().clamp(min=1.0)
    deg_inv_sqrt = torch.pow(deg, -0.5)

    r, c = A.indices()[0], A.indices()[1]
    v = A.values() * deg_inv_sqrt[r] * deg_inv_sqrt[c]
    A_hat = torch.sparse_coo_tensor(A.indices(), v, size=A.size()).coalesce()
    return A_hat

@dataclass
class LightGCN:
    dim: int = 64
    n_layers: int = 2
    lr: float = 1e-3
    reg: float = 1e-4
    epochs: int = 3
    batch_size: int = 4096
    seed: int = 42
    device: str = "cuda"

    n_users: int = 0
    n_items: int = 0
    A_hat: Optional[torch.Tensor] = None
    user_emb: Optional[torch.nn.Parameter] = None
    item_emb: Optional[torch.nn.Parameter] = None
    user_pos: Optional[Dict[int, List[int]]] = None

    def fit(self, train_df: pd.DataFrame) -> "LightGCN":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"

        self.n_users = int(train_df["user_id"].max()) + 1
        self.n_items = int(train_df["item_id"].max()) + 1

        self.A_hat = build_norm_adj(self.n_users, self.n_items, train_df, self.device)

        # Parameters
        self.user_emb = torch.nn.Parameter(torch.randn(self.n_users, self.dim, device=self.device) * 0.01)
        self.item_emb = torch.nn.Parameter(torch.randn(self.n_items, self.dim, device=self.device) * 0.01)

        # Build user -> positive items for BPR sampling
        user_pos: Dict[int, List[int]] = {}
        for u, g in train_df.groupby("user_id"):
            user_pos[int(u)] = [int(x) for x in g["item_id"].tolist()]
        self.user_pos = user_pos

        opt = torch.optim.Adam([self.user_emb, self.item_emb], lr=self.lr)
        rng = np.random.default_rng(self.seed)

        users = np.array(list(user_pos.keys()), dtype=np.int64)

        for ep in range(self.epochs):
            rng.shuffle(users)
            losses = []

            for start in range(0, len(users), self.batch_size):
                batch_users = users[start:start+self.batch_size]
                bu = torch.tensor(batch_users, dtype=torch.long, device=self.device)

                pos = []
                neg = []
                for u in batch_users:
                    p = int(rng.choice(user_pos[int(u)]))
                    j = int(rng.integers(0, self.n_items))
                    while j in user_pos[int(u)]:
                        j = int(rng.integers(0, self.n_items))
                    pos.append(p)
                    neg.append(j)

                bi = torch.tensor(pos, dtype=torch.long, device=self.device)
                bj = torch.tensor(neg, dtype=torch.long, device=self.device)

                u_g, i_g = self.propagate()

                uvec = u_g[bu]
                ivec = i_g[bi]
                jvec = i_g[bj]

                xui = (uvec * ivec).sum(dim=1)
                xuj = (uvec * jvec).sum(dim=1)

                bpr = -torch.log(torch.sigmoid(xui - xuj) + 1e-9).mean()
                reg = self.reg * (uvec.pow(2).mean() + ivec.pow(2).mean() + jvec.pow(2).mean())
                loss = bpr + reg

                opt.zero_grad()
                loss.backward()
                opt.step()

                losses.append(float(loss.detach().cpu().item()))

            print(f"[LightGCN] epoch {ep+1}/{self.epochs} loss={sum(losses)/max(1,len(losses)):.4f}")

        return self

    def propagate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.user_emb is not None and self.item_emb is not None and self.A_hat is not None

        x0 = torch.cat([self.user_emb, self.item_emb], dim=0)  # [n_nodes, dim]
        xs = [x0]
        x = x0
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.A_hat, x)
            xs.append(x)
        x_out = torch.stack(xs, dim=0).mean(dim=0)
        u_g = x_out[:self.n_users]
        i_g = x_out[self.n_users:]
        return u_g, i_g

    def recommend(self, user_id: int, seen: Set[int], k: int) -> List[int]:
        u_g, i_g = self.propagate()
        u = u_g[int(user_id)]
        scores = (i_g @ u).detach().cpu().numpy().astype(float)
        if seen:
            scores[list(seen)] = -1e9
        idx = np.argsort(scores)[::-1][:k]
        return [int(i) for i in idx]
