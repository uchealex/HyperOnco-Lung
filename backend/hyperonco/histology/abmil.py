"""Attention-based multiple-instance learning (ABMIL; Ilse, Tomczak & Welling, ICML 2018), gated variant.

A slide is a "bag" of tile embeddings h_1..h_n with ONE label (tumour / normal).
    z_i   = ReLU(W LayerNorm(h_i))                          project each tile (e.g. 2048 -> 256)
    a_i   = softmax_i( w^T [tanh(V z_i) * sigmoid(U z_i)] ) attention: which tiles matter
    slide = sum_i a_i z_i                                    attention-weighted summary
    logit = c^T slide + b                                    slide prediction
Tile-level scores for the heatmap: c^T z_i + b (the same classifier applied to each tile).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _torch():
    import torch
    return torch


class ABMIL:  # thin wrapper so the module imports without torch; the nn.Module is built lazily
    def __init__(self, in_dim: int, hidden: int = 256, attn: int = 128, dropout: float = 0.25):
        torch = _torch()
        nn = torch.nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
                s.V = nn.Linear(hidden, attn)
                s.U = nn.Linear(hidden, attn)
                s.w = nn.Linear(attn, 1)
                s.cls = nn.Linear(hidden, 1)

            def forward(s, h):
                z = s.proj(h)
                a = s.w(torch.tanh(s.V(z)) * torch.sigmoid(s.U(z))).squeeze(-1)
                a = torch.softmax(a, dim=0)
                slide = (a.unsqueeze(-1) * z).sum(0)
                return s.cls(slide).squeeze(-1), a, s.cls(z).squeeze(-1)

        self.config = {"in_dim": in_dim, "hidden": hidden, "attn": attn, "dropout": dropout}
        self.net = Net()

    def predict(self, feats: np.ndarray) -> dict:
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            logit, a, inst = self.net(torch.as_tensor(feats, dtype=torch.float32))
        return {"slide_logit": float(logit), "slide_prob": float(torch.sigmoid(logit)),
                "attention": a.numpy(), "tile_logits": inst.numpy()}

    def save(self, folder: Path, extra: dict | None = None):
        torch = _torch()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "abmil.pt")
        (folder / "abmil.json").write_text(json.dumps({"config": self.config, **(extra or {})}, indent=2))

    @classmethod
    def load(cls, folder: Path) -> "ABMIL":
        torch = _torch()
        meta = json.loads((Path(folder) / "abmil.json").read_text())
        m = cls(**meta["config"])
        m.net.load_state_dict(torch.load(Path(folder) / "abmil.pt", map_location="cpu"))
        m.meta = meta
        return m


def train_abmil(bags: list[np.ndarray], labels: np.ndarray, train_idx, val_idx, epochs: int = 40, lr: float = 2e-4,
                weight_decay: float = 1e-4, seed: int = 0, max_tiles_train: int = 512, quiet: bool = False):
    """Train on bags[train_idx]; keep the epoch with the best validation AUROC. Returns (model, history)."""
    torch = _torch()
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ABMIL(in_dim=bags[0].shape[1])
    opt = torch.optim.AdamW(model.net.parameters(), lr=lr, weight_decay=weight_decay)
    pos = labels[train_idx].mean()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6)))
    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        model.net.train()
        losses = []
        for i in rng.permutation(train_idx):
            h = bags[i]
            if len(h) > max_tiles_train:                      # random subset of tiles each epoch (augmentation + speed)
                h = h[rng.choice(len(h), max_tiles_train, replace=False)]
            logit, _, _ = model.net(torch.as_tensor(h, dtype=torch.float32))
            loss = lossf(logit.unsqueeze(0), torch.tensor([float(labels[i])]))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        val_p = np.array([model.predict(bags[i])["slide_prob"] for i in val_idx])
        yv = labels[val_idx]
        auc = float(roc_auc_score(yv, val_p)) if len(set(yv)) > 1 else float("nan")
        hist.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_auroc": auc})
        if not quiet:
            print(f"\r  epoch {ep + 1:3d}/{epochs}  loss {np.mean(losses):.3f}  val AUROC {auc:.3f}", end="")
        if not np.isnan(auc) and auc > best:
            best = auc
            best_state = {k: v.clone() for k, v in model.net.state_dict().items()}
    if not quiet:
        print()
    if best_state is not None:
        model.net.load_state_dict(best_state)
    return model, hist
