"""Hybrid retrieval: dense embeddings (meaning) + TF-IDF (exact words).

score = alpha * cosine(question, chunk)  +  (1 - alpha) * tfidf(question, chunk) / max tfidf

Dense embeddings find passages that say the same thing in other words ("uncertainty" ->
"conformal prediction set"); TF-IDF catches exact terms (gene names, drug names) that
embedding models sometimes blur. If the embedding model is unavailable, it falls back to
TF-IDF only, so the app always works.
"""
from __future__ import annotations

import numpy as np

from .simple import Retriever


class HybridRetriever(Retriever):
    def __init__(self, client=None, alpha: float = 0.6):
        super().__init__()
        self.client = client
        self.alpha = alpha
        self._emb = None
        self.mode = "tfidf"
        self.error = None

    def build(self):
        super().build()
        if self.client is not None:
            try:
                self._emb = self.client.embed([f"{c.heading}. {c.text}" for c in self.chunks])
                self.mode = "hybrid"
            except Exception as e:  # noqa: BLE001
                self._emb, self.mode, self.error = None, "tfidf", f"embeddings unavailable ({e.__class__.__name__}); using TF-IDF"
        return self

    def search(self, query: str, k: int = 3, patient_id: str | None = None, min_score: float = 0.05):
        tf = (self._mat @ self._vec.transform([query]).T).toarray().ravel()
        tf = tf / tf.max() if tf.max() > 0 else tf
        if self._emb is not None:
            try:
                q = self.client.embed([query])[0]
                score = self.alpha * (self._emb @ q) + (1 - self.alpha) * tf
            except Exception:  # noqa: BLE001
                score = tf
        else:
            score = tf
        allowed = np.array([c.patient_id is None or c.patient_id == patient_id for c in self.chunks])
        score = np.where(allowed, score, -1)
        order = np.argsort(-score)[:k]
        return [(self.chunks[i], float(score[i])) for i in order if score[i] >= min_score]
