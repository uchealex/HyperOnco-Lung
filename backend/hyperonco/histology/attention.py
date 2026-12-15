"""Slide-level prediction from tile predictions with attention pooling (ABMIL-style).

Real pipeline (milestone 3):
    whole-slide image -> tissue mask -> 256 px tiles at 20x -> encoder features (e.g. 1024-d)
    -> attention network a_i = softmax(w^T tanh(V h_i)) -> slide embedding sum a_i h_i -> classifier

In the preview each tile already has a tumour logit (synthetic), and attention is
approximated by a_i ~ softmax(beta * logit_i). For tumour detection a trained attention
network learns the same thing: look hardest at the most tumour-like regions, because a small
tumour focus is enough to make the slide positive. beta between 0 (plain average) and
large (max-pooling) sets how strongly it focuses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def attention_pool(tiles: pd.DataFrame, beta: float = 0.7) -> dict:
    l = tiles["tumour_logit"].values
    a = np.exp(beta * l - (beta * l).max())
    a /= a.sum()
    slide_logit = float((a * l).sum())
    return {"slide_logit": slide_logit, "slide_prob": float(1 / (1 + np.exp(-slide_logit))),
            "attention": a, "n_tiles": int(len(l)),
            "tumour_tile_share": float((l > 0).mean())}
