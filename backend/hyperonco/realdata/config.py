"""Where real data and trained models live on disk. Everything is relative to the project root.

data/real/
    uniprot/       protein ID mapping (UniProt accession <-> gene symbol)
    cptac/         CPTAC-LUAD / CPTAC-LSCC proteomics + clinical (tidy tables)
    gdc/           TCGA clinical table, slide manifest, downloaded slides, pathology reports
    features/      tile embeddings per slide (from the image encoder)
models/            trained models used by the app (network stream, histology ABMIL, fusion)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Paths:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root).resolve()

    @property
    def real(self) -> Path:
        return self.root / "data" / "real"

    @property
    def uniprot(self) -> Path:
        return self._mk(self.real / "uniprot")

    @property
    def cptac(self) -> Path:
        return self._mk(self.real / "cptac")

    @property
    def gdc(self) -> Path:
        return self._mk(self.real / "gdc")

    @property
    def slides(self) -> Path:
        return self._mk(self.real / "gdc" / "slides")

    @property
    def reports(self) -> Path:
        return self._mk(self.real / "gdc" / "reports")

    @property
    def features(self) -> Path:
        return self._mk(self.real / "features")

    @property
    def models(self) -> Path:
        return self._mk(self.root / "models")

    @property
    def network_model(self) -> Path:
        return self.root / "data" / "network" / "model"

    @property
    def kb(self) -> Path:
        return self.root / "data" / "kb"

    @staticmethod
    def _mk(p: Path) -> Path:
        p.mkdir(parents=True, exist_ok=True)
        return p
