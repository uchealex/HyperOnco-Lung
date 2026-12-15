"""Load the protein-lipid-metabolite hyperbolic distance tables.

Expected: wide CSV, first column = row node ids, header = column node ids, cells = distance.
Example (metabolite-lipid file): rows 'pubchem:668', columns 'SLM:000000413'.

Node type is inferred from the id prefix when possible, otherwise from which file it came
from. Long format (columns: source,target,distance) is also accepted.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PREFIX_TYPES = {
    "pubchem": "metabolite", "hmdb": "metabolite", "chebi": "metabolite", "kegg": "metabolite",
    "slm": "lipid", "lipidmaps": "lipid", "lm": "lipid",
    "uniprot": "protein", "ensp": "protein", "gene": "protein", "hgnc": "protein", "demo": "protein",
}


def infer_type(node_id: str, default: str | None = None) -> str | None:
    pref = str(node_id).split(":")[0].lower()
    return PREFIX_TYPES.get(pref, default)


def read_distance_table(path: str | Path) -> pd.DataFrame:
    """Read a wide or long distance file into a wide DataFrame (rows x cols)."""
    df = pd.read_csv(path)
    cols = [c.lower() for c in df.columns]
    if len(df.columns) == 3 and {"source", "target", "distance"} <= set(cols):
        df.columns = cols
        return df.pivot(index="source", columns="target", values="distance")
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    return df.apply(pd.to_numeric, errors="coerce")


@dataclass
class NetworkTables:
    """Holds every available distance block, keyed by (row_type, col_type)."""
    blocks: dict[tuple[str, str], pd.DataFrame]

    @property
    def node_types(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for (ta, tb), df in self.blocks.items():
            out.update({i: ta for i in df.index})
            out.update({j: tb for j in df.columns})
        return out

    def nodes_of(self, kind: str) -> list[str]:
        return sorted(k for k, v in self.node_types.items() if v == kind)

    def get(self, a: str, b: str) -> pd.DataFrame | None:
        """Block with rows of type a and columns of type b (transposing if needed)."""
        if (a, b) in self.blocks:
            return self.blocks[(a, b)]
        if (b, a) in self.blocks:
            return self.blocks[(b, a)].T
        return None

    def summary(self) -> pd.DataFrame:
        rows = []
        for (a, b), df in self.blocks.items():
            v = df.values[np.isfinite(df.values)]
            rows.append({"block": f"{a} x {b}", "rows": df.shape[0], "cols": df.shape[1],
                         "min": v.min(), "median": np.median(v), "max": v.max(),
                         "missing": int(np.isnan(df.values).sum())})
        return pd.DataFrame(rows)


def _orient(df: pd.DataFrame, row_type: str, col_type: str):
    """Return (df, row_type, col_type), transposing if the file is stored the other way round.

    One recognised side is enough: protein IDs often have no prefix (e.g. 'P49327', 'FASN'),
    but lipid ('SLM:') and metabolite ('pubchem:') IDs do. We check a sample of IDs per axis.
    """
    def guess(ids):
        types = [infer_type(i) for i in list(ids)[:50]]
        types = [t for t in types if t]
        return max(set(types), key=types.count) if types else None

    r_guess, c_guess = guess(df.index), guess(df.columns)
    if r_guess == row_type or c_guess == col_type:
        return df, row_type, col_type
    if r_guess == col_type or c_guess == row_type:
        return df.T, row_type, col_type
    raise ValueError(
        f"Cannot tell which axis holds the {row_type}s and which the {col_type}s "
        f"(first row ID {df.index[0]!r}, first column ID {df.columns[0]!r}). "
        f"Prefix the IDs, e.g. 'SLM:', 'pubchem:', 'uniprot:'.")


def load_network(
    metabolite_lipid: str | Path | None = None,
    lipid_protein: str | Path | None = None,
    metabolite_protein: str | Path | None = None,
) -> NetworkTables:
    blocks = {}
    spec = [(metabolite_lipid, "metabolite", "lipid"),
            (lipid_protein, "lipid", "protein"),
            (metabolite_protein, "metabolite", "protein")]
    for path, a, b in spec:
        if path is None or not Path(path).exists():
            continue
        df, a, b = _orient(read_distance_table(path), a, b)
        blocks[(a, b)] = df
    if not blocks:
        raise FileNotFoundError("No network distance files found.")
    return NetworkTables(blocks)
