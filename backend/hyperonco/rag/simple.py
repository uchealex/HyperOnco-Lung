"""Retrieval for the assistant (RAG).

Documents are split into paragraph-sized chunks with their heading, indexed, and retrieved
by similarity to the question. Patient notes are indexed too, tagged with a patient id so
one patient's note is never returned for another patient.

This preview uses TF-IDF (works offline, no model download). Milestone 4 swaps in dense
embeddings from a local model (e.g. via Ollama) behind the same interface and combines
both (hybrid search).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Chunk:
    text: str
    source: str
    heading: str
    patient_id: str | None = None


class Retriever:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self._vec = None
        self._mat = None

    def add_markdown(self, path: Path):
        title, heading = path.stem.replace("_", " "), ""
        for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
            b = block.strip()
            if not b:
                continue
            if b.startswith("#"):
                first, _, rest = b.partition("\n")
                heading = first.lstrip("# ").strip()
                if b.startswith("# "):
                    title = heading
                b = rest.strip()
                if not b:
                    continue
            self.chunks.append(Chunk(b, title, heading))

    def add_folder(self, folder: Path):
        for p in sorted(Path(folder).glob("*.md")):
            self.add_markdown(p)

    def add_text(self, text: str, source: str, heading: str = "", patient_id: str | None = None, max_chars: int = 900):
        """Index a note or report. Long texts (e.g. multi-page pathology reports) are split into
        paragraph-sized chunks, so retrieval returns the relevant part, not the whole document."""
        text = re.sub(r"[ \t]+", " ", text).strip()
        if len(text) <= max_chars:
            self.chunks.append(Chunk(text, source, heading, patient_id))
            return
        parts, cur = [], ""
        for block in re.split(r"\n\s*\n|(?<=[.!?])\s+(?=[A-Z])", text):          # paragraphs, then sentences
            block = block.strip()
            if not block:
                continue
            if cur and len(cur) + 1 + len(block) > max_chars:                      # current chunk is full
                parts.append(cur)
                cur = ""
            while len(block) > max_chars:                                          # one very long block: hard split
                parts.append(block[:max_chars])
                block = block[max_chars:]
            cur = (cur + " " + block).strip()
        if cur:
            parts.append(cur)
        for i, part in enumerate(parts, 1):
            self.chunks.append(Chunk(part, source, f"{heading} (part {i} of {len(parts)})", patient_id))

    def build(self):
        self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._mat = self._vec.fit_transform([f"{c.heading} {c.text}" for c in self.chunks])
        return self

    def search(self, query: str, k: int = 3, patient_id: str | None = None, min_score: float = 0.05):
        sims = (self._mat @ self._vec.transform([query]).T).toarray().ravel()
        allowed = np.array([c.patient_id is None or c.patient_id == patient_id for c in self.chunks])
        sims[~allowed] = -1
        order = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in order if sims[i] >= min_score]
