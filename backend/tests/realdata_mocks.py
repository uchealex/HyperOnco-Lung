"""Offline stand-ins for the external services, matching their real formats.

FakeCptac   mimics `cptac.Luad()` / `cptac.Lscc()` (checked against cptac 1.5.14 source):
            get_proteomics(source) -> samples x MultiIndex(Name, Database_ID) columns,
            normal samples end in '.N'; get_clinical(source='mssm') -> patient rows.
FakeUniProt mimics the UniProt REST /uniprotkb/stream TSV response.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd


def gene_of(acc: str) -> str:
    return "G" + re.sub(r"[^A-Z0-9]", "", acc.upper())


class _Resp:
    def __init__(self, text="", status=200, js=None):
        self.text, self.status_code, self._js = text, status, js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self._js


class FakeUniProt:
    """Like rest.uniprot.org: refuses over-long boolean queries (HTTP 400, as seen in real use), refuses
    batches containing an invalid accession, returns merged (secondary) accessions under their new
    primary ID, and serves the whole proteome for organism_id queries."""
    def __init__(self, known: set[str], not_in_proteome: set[str] = frozenset(), secondary: dict | None = None,
                 invalid: set[str] = frozenset(), max_clauses: int = 100):
        self.known, self.not_in_proteome, self.secondary = known, set(not_in_proteome), dict(secondary or {})
        self.invalid, self.max_clauses, self.calls = set(invalid), max_clauses, 0

    def _row(self, acc, gene_acc=None):
        g = gene_of(gene_acc or acc)
        return f"{acc}\t{g}\t{g} {g}X"

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        q = params["query"]
        head = "Entry\tGene Names (primary)\tGene Names"
        if q.startswith("organism_id:"):
            rows = [self._row(a) for a in sorted(self.known - self.not_in_proteome - set(self.secondary))]
            return _Resp("\n".join([head] + rows) + "\n")
        accs = re.findall(r"accession:([A-Za-z0-9_]+)", q)
        if len(accs) > self.max_clauses or self.invalid & set(accs):
            return _Resp('{"messages":["Invalid query"]}', status=400)
        rows = []
        for a in accs:
            if a in self.secondary:
                rows.append(self._row(self.secondary[a], gene_acc=a))
            elif a in self.known:
                rows.append(self._row(a))
        return _Resp("\n".join([head] + rows) + "\n")


def make_fake_cptac(prot_nodes: pd.DataFrame, up_modules=("M4", "M9"), down_modules=("M7",), lscc_modules=("M2",),
                    n_patients=(40, 36), n_measured=6000, seed=0):
    rng = np.random.default_rng(seed)
    acc = list(prot_nodes.index)
    measured = sorted(rng.choice(acc, min(n_measured, len(acc)), replace=False))
    mod = prot_nodes.module.reindex(measured).values
    up, down, sq = np.isin(mod, up_modules), np.isin(mod, down_modules), np.isin(mod, lscc_modules)
    base, sd = rng.normal(0, 0.6, len(measured)), rng.uniform(0.3, 0.6, len(measured))
    cols = pd.MultiIndex.from_arrays([[gene_of(a) for a in measured], [f"ENSP{i:011d}" for i in range(len(measured))]],
                                     names=["Name", "Database_ID"])

    def cohort(code, n, lscc):
        class C:
            def get_proteomics(self, source=None):
                pts = [f"C3{code}-{i:05d}" for i in range(n)]
                rows, idx = [], []
                for p in pts:
                    s = rng.uniform(0.4, 1.2)
                    t = base + rng.normal(0, 1, len(measured)) * sd + s * sd * (1.0 * up - 0.8 * down + (0.9 * sq if lscc else 0))
                    nrm = base + rng.normal(0, 1, len(measured)) * sd
                    rows += [t, nrm]
                    idx += [p, p + ".N"]
                X = np.array(rows)
                X[rng.random(X.shape) < 0.1] = np.nan
                return pd.DataFrame(X, index=pd.Index(idx, name="Patient_ID"), columns=cols)

            def get_clinical(self, source=None):
                pts = [f"C3{code}-{i:05d}" for i in range(n)]
                return pd.DataFrame({"age": rng.integers(45, 85, n), "sex": rng.choice(["Male", "Female"], n),
                                     "tobacco_smoking_history": rng.choice(["Current", "Former", "Never"], n)},
                                    index=pd.Index(pts, name="Patient_ID"))
        return C

    class FakeCptac:
        Luad = cohort("L", n_patients[0], False)
        Lscc = cohort("N", n_patients[1], True)
    return FakeCptac
