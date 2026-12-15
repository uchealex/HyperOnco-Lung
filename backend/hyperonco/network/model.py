"""HyperbolicNetwork: one object for the whole network layer.

    net = HyperbolicNetwork.from_files(metabolite_lipid="...csv")
    net.fit()                 # recover (r, theta) for every node
    net.find_modules()        # angular modules M1..Mk
    net.save("data/network/model")
    net = HyperbolicNetwork.load("data/network/model")

Scoring (milestone 3) uses the *original* distance tables, never the fitted ones,
so a 2-D approximation only affects plots and module definitions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .embedding import FitResult, fit_coordinates, place_nodes
from .geometry import connection_probability, hyperbolic_distance, to_poincare_disk
from .loader import NetworkTables, load_network, read_distance_table
from .modules import angular_modules, module_table

TYPE_STYLE = {"metabolite": "triangle-up", "lipid": "circle", "protein": "square"}


def tables_from_coordinates(nodes: pd.DataFrame) -> NetworkTables:
    """Exact hyperbolic distance blocks (metabolite x lipid, lipid x protein, metabolite x protein) from (r, theta)."""
    from .geometry import pairwise_distance
    blocks = {}
    for a, b in (("metabolite", "lipid"), ("lipid", "protein"), ("metabolite", "protein")):
        A, B = nodes[nodes.type == a], nodes[nodes.type == b]
        if len(A) and len(B):
            d = pairwise_distance(A.r.values, A.theta.values, B.r.values, B.theta.values).astype("float32")
            blocks[(a, b)] = pd.DataFrame(d, index=A.index, columns=B.index)
    return NetworkTables(blocks)


class HyperbolicNetwork:
    def __init__(self, tables: NetworkTables):
        self.tables = tables
        self.nodes: pd.DataFrame | None = None  # index node; columns type, r, theta, module
        self.fit_info: dict = {}
        self.curated_edges: pd.DataFrame | None = None   # curated links: id1, category1, id2, category2, edge_category
        self.tissue: pd.DataFrame | None = None  # protein, tissue_location (where each protein is expressed)
        self.names: pd.DataFrame | None = None   # id -> name, long_name, lipid_class (scripts/annotate_network.py)
        self.module_info: dict = {}              # module -> title, area, enriched pathways / lipid classes

    # ------------------------------------------------------------------ build
    @classmethod
    def from_files(cls, metabolite_lipid=None, lipid_protein=None, metabolite_protein=None):
        return cls(load_network(metabolite_lipid, lipid_protein, metabolite_protein))

    @classmethod
    def from_coordinates(cls, nodes_csv, edges_csv=None, tissue_csv=None) -> "HyperbolicNetwork":
        """Build from the published embedding: no fitting.

        nodes_csv   id, category (protein | lipid | metabolite), r, theta
        edges_csv   id1, category1, id2, category2, edge_category  (curated links the embedding was built from)
        tissue_csv  protein, tissue_location

        The distance blocks are computed exactly from the coordinates; they are identical to the
        original HyperOnco distance tables (checked: correlation 1.0000, max difference 0.001).
        """
        nd = pd.read_csv(nodes_csv)
        nodes = pd.DataFrame({"type": nd["category"].str.lower().values, "r": nd["r"].astype(float).values,
                              "theta": (nd["theta"].astype(float) % (2 * np.pi)).values}, index=nd["id"].astype(str))
        if nodes.index.duplicated().any():
            raise ValueError("Duplicate node ids in the coordinate file.")
        net = cls(tables_from_coordinates(nodes))
        net.nodes = nodes
        net.fit_info = {"source": "given coordinates", "file": Path(nodes_csv).name,
                        "n_nodes": {k: int(v) for k, v in nodes.type.value_counts().items()}}
        if edges_csv is not None:
            e = pd.read_csv(edges_csv, dtype=str).apply(lambda c: c.str.strip())   # source file has ' PheWeb'
            missing = (set(e.id1) | set(e.id2)) - set(nodes.index)
            if missing:
                raise ValueError(f"{len(missing)} edge endpoints are not in the node file, e.g. {sorted(missing)[:3]}")
            net.curated_edges = e
        if tissue_csv is not None:
            t = pd.read_csv(tissue_csv, dtype=str).apply(lambda c: c.str.strip())
            t.columns = ["protein", "tissue_location"]
            net.tissue = t[t.protein.isin(nodes.index)].drop_duplicates().reset_index(drop=True)
        return net

    def fit(self, max_iter: int = 500, n_restarts: int = 3, seed: int = 0, verbose: bool = True) -> FitResult:
        """Fit coordinates in two stages, so it scales to a whole proteome.

        Stage 1: metabolites and lipids are fitted jointly (fit_coordinates).
        Stage 2: proteins are placed one by one against those fixed anchors (place_nodes).
        Proteins have no protein-protein distances, so stage 2 is exact block-coordinate
        optimisation, not an approximation of the joint problem.
        """
        core_keys = [k for k in self.tables.blocks if "protein" not in k]
        prot_keys = [k for k in self.tables.blocks if "protein" in k]
        core = core_keys or prot_keys                     # no metabolite-lipid table: fit what exists jointly
        blocks = [(list(self.tables.blocks[k].index), list(self.tables.blocks[k].columns), self.tables.blocks[k].values)
                  for k in core]
        res = fit_coordinates(blocks, self.tables.node_types, max_iter=max_iter,
                              n_restarts=n_restarts, seed=seed, verbose=verbose)
        nodes = res.nodes.copy()
        if core_keys and prot_keys:
            parts = []
            for kind in ("metabolite", "lipid"):
                blk = self.tables.get(kind, "protein")
                if blk is not None:
                    parts.append(blk)
            D = pd.concat(parts)                          # anchors (met + lip) x proteins
            D = D[~D.index.duplicated()]
            anchors = nodes.loc[[i for i in D.index if i in nodes.index]]
            if verbose:
                print(f"placing {D.shape[1]} proteins against {len(anchors)} metabolites/lipids …")
            coords, prot_rmse = place_nodes(anchors, D.loc[anchors.index])
            coords["type"] = "protein"
            nodes = pd.concat([nodes, coords[["type", "r", "theta"]]])
            self._protein_rmse = float(np.median(prot_rmse))
        self.nodes = nodes
        sv = self.fitted_vs_observed(sample=200000, seed=seed)
        err = sv.fitted - sv.observed
        self.fit_info = {"rmse": float(np.sqrt((err ** 2).mean())), "pearson_r": float(np.corrcoef(sv.observed, sv.fitted)[0, 1]),
                         "n_pairs": int(sum(b.size for b in self.tables.blocks.values())),
                         "max_iter": max_iter, "n_restarts": n_restarts, "seed": seed,
                         "per_block_r": {b: float(np.corrcoef(g.observed, g.fitted)[0, 1]) for b, g in sv.groupby("block")}}
        if getattr(self, "_protein_rmse", None) is not None:
            self.fit_info["protein_median_rmse"] = self._protein_rmse
        if verbose:
            print(f"fit: r = {self.fit_info['pearson_r']:.3f}, RMSE = {self.fit_info['rmse']:.3f}; per block:",
                  {k: round(v, 3) for k, v in self.fit_info["per_block_r"].items()})
        return res

    def find_modules(self, k: int | None = None, k_range=range(4, 13), seed: int = 0) -> pd.Series:
        """Angular modules defined on the metabolite and lipid layer; proteins join the nearest module.

        Defining modules on metabolites and lipids keeps them stable when thousands of proteins
        are added (otherwise protein density alone would decide the clusters).
        """
        self._need_fit()
        core = self.nodes[self.nodes.type.isin(["metabolite", "lipid"])]
        base = core if len(core) else self.nodes
        labels, scores = angular_modules(base, k=k, k_range=k_range, seed=seed)
        rest = self.nodes.index.difference(base.index)
        if len(rest):
            centre = {m: np.angle(np.exp(1j * base.theta[labels == m]).mean()) for m in labels.unique()}
            ms, cs = list(centre), np.array(list(centre.values()))
            d = np.abs(np.angle(np.exp(1j * (self.nodes.loc[rest, "theta"].values[:, None] - cs[None, :]))))
            labels = pd.concat([labels, pd.Series([ms[i] for i in d.argmin(1)], index=rest, name="module")])
        self.nodes["module"] = labels.reindex(self.nodes.index)
        self.fit_info["k"] = int(labels.nunique())
        return scores

    # ------------------------------------------------------------------ query
    def module_table(self) -> pd.DataFrame:
        self._need_modules()
        return module_table(self.nodes)

    def nearest(self, node: str, k: int = 10, of_type: str | None = None) -> pd.DataFrame:
        """Closest nodes to `node` using the ORIGINAL distance tables."""
        t = self.tables.node_types[node]
        frames = []
        for other in ("metabolite", "lipid", "protein"):
            if of_type and other != of_type:
                continue
            blk = self.tables.get(t, other)
            if blk is None or node not in blk.index:
                continue
            frames.append(pd.DataFrame({"distance": blk.loc[node], "type": other}))
        if not frames:
            raise KeyError(f"No distance table links {node} to type {of_type or 'any'}")
        out = pd.concat(frames).sort_values("distance").head(k)
        if self.nodes is not None and "module" in self.nodes:
            out["module"] = self.nodes["module"].reindex(out.index)
        return out

    def fitted_vs_observed(self, sample: int = 20000, seed: int = 0) -> pd.DataFrame:
        """Pairs of (observed, fitted) distances for a Shepard plot."""
        self._need_fit()
        rng = np.random.default_rng(seed)
        rows = []
        for (a, b), df in self.tables.blocks.items():
            ra = self.nodes.loc[df.index]
            rb = self.nodes.loc[df.columns]
            i = rng.integers(0, df.shape[0], sample)
            j = rng.integers(0, df.shape[1], sample)
            fitted = hyperbolic_distance(ra.r.values[i], ra.theta.values[i], rb.r.values[j], rb.theta.values[j])
            rows.append(pd.DataFrame({"block": f"{a}-{b}", "observed": df.values[i, j], "fitted": fitted}))
        out = pd.concat(rows, ignore_index=True)
        return out[np.isfinite(out.observed)]

    def edges(self, quantile: float = 0.01, temperature: float = 0.5) -> pd.DataFrame:
        """Weighted edge list: pairs whose distance is in the lowest `quantile` of each block.

        weight = PSO connection probability with radius R set at that quantile.
        """
        out = []
        for (a, b), df in self.tables.blocks.items():
            v = df.values
            radius = float(np.nanquantile(v, quantile))
            i, j = np.nonzero(v <= radius)                 # memory-light for proteome-sized tables
            out.append(pd.DataFrame({
                "source": df.index.values[i], "target": df.columns.values[j],
                "distance": v[i, j], "weight": connection_probability(v[i, j], radius, temperature),
                "block": f"{a}-{b}"}))
        return pd.concat(out, ignore_index=True)

    # ------------------------------------------------------------------ plots
    def disk_xy(self, stretch: bool = True) -> pd.DataFrame:
        self._need_fit()
        xy = to_poincare_disk(self.nodes.r.values, self.nodes.theta.values, stretch=stretch)
        return pd.DataFrame(xy, index=self.nodes.index, columns=["x", "y"])

    def plot_static(self, ax=None, stretch: bool = True, highlight: list[str] | None = None):
        import matplotlib.pyplot as plt
        self._need_fit()
        xy = self.disk_xy(stretch)
        n = self.nodes
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 7))
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#9aa3ad"))
        groups = n["module"] if "module" in n else pd.Series("all", index=n.index)
        cmap = plt.get_cmap("tab20")
        for i, m in enumerate(sorted(groups.unique(), key=lambda s: (len(s), s))):
            for t, mk, size in (("lipid", "o", 8), ("metabolite", "^", 24), ("protein", "s", 30)):
                sel = ((groups == m) & (n["type"] == t)).values
                if sel.any():
                    ax.scatter(xy.x[sel], xy.y[sel], s=size, marker=mk, color=cmap(i % 20), alpha=0.8, lw=0,
                               label=m if t == "lipid" else None)
        for t, mk, size in (("metabolite", "^", 24), ("lipid", "o", 8), ("protein", "s", 30)):
            if (n["type"] == t).any():
                ax.scatter([], [], marker=mk, s=size, color="#333333", label=t)
        if highlight:
            h = xy.loc[[x for x in highlight if x in xy.index]]
            ax.scatter(h.x, h.y, s=120, facecolors="none", edgecolors="black", lw=1.5)
        ax.set_aspect("equal"); ax.axis("off")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, fontsize=9)
        return ax

    def plot_interactive(self, stretch: bool = True, color_by: str = "module", highlight: list[str] | None = None):
        """Plotly figure: hover shows id, type, module, r; click legend to toggle modules."""
        import plotly.graph_objects as go
        self._need_fit()
        xy = self.disk_xy(stretch).join(self.nodes)
        fig = go.Figure()
        t = np.linspace(0, 2 * np.pi, 361)
        fig.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color="#9aa3ad", width=1),
                                 hoverinfo="skip", showlegend=False))
        key = color_by if color_by in xy else "type"
        for g, d in xy.groupby(key, sort=True):
            fig.add_trace(go.Scattergl(
                x=d.x, y=d.y, mode="markers", name=str(g),
                marker=dict(size=np.where(d.type == "lipid", 5, 8),
                            symbol=[TYPE_STYLE.get(v, "circle") for v in d.type], opacity=0.8),
                text=[f"{i}<br>{ty} · {d.loc[i].get('module', '')}<br>r = {rr:.2f}, θ = {np.degrees(th):.1f}°"
                      for i, ty, rr, th in zip(d.index, d.type, d.r, d.theta)],
                hoverinfo="text"))
        if highlight:
            h = xy.loc[[x for x in highlight if x in xy.index]]
            fig.add_trace(go.Scatter(x=h.x, y=h.y, mode="markers+text", text=list(h.index), textposition="top center",
                                     marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(width=2, color="black")),
                                     name="highlighted"))
        fig.update_layout(width=780, height=700, template="simple_white", xaxis=dict(visible=False, range=[-1.1, 1.1]),
                          yaxis=dict(visible=False, range=[-1.1, 1.1], scaleanchor="x"), legend_title=key)
        return fig

    # ------------------------------------------------------------------ io
    def save(self, folder: str | Path):
        self._need_fit()
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        self.nodes.to_csv(folder / "node_coordinates.csv")
        extra = {}
        for name, df in (("edges", self.curated_edges), ("tissue", self.tissue)):
            if df is not None:
                df.to_pickle(folder / f"{name}.pkl")
                extra[name] = f"{name}.pkl"
        if self.fit_info.get("source") == "given coordinates":
            # distances are exact functions of the coordinates: recompute on load instead of storing ~70 MB
            for old in folder.glob("*_distance.pkl"):
                old.unlink()
            (folder / "network_meta.json").write_text(json.dumps({"fit": self.fit_info, "blocks": "from_coordinates",
                                                                  **extra}, indent=2))
            return
        sources = {}
        for (a, b), df in self.tables.blocks.items():
            name = f"{a}_{b}_distance.pkl"                 # binary: ~10x faster to load than CSV
            df.astype("float32").to_pickle(folder / name)
            sources[f"{a}|{b}"] = name
            old = folder / f"{a}_{b}_distance.csv"
            if old.exists():
                old.unlink()
        (folder / "network_meta.json").write_text(json.dumps({"fit": self.fit_info, "blocks": sources}, indent=2))

    @classmethod
    def load(cls, folder: str | Path) -> "HyperbolicNetwork":
        folder = Path(folder)
        meta = json.loads((folder / "network_meta.json").read_text())
        nodes = pd.read_csv(folder / "node_coordinates.csv", index_col=0)
        if meta["blocks"] == "from_coordinates":
            tables = tables_from_coordinates(nodes)
        else:
            tables = NetworkTables({tuple(k.split("|")): (pd.read_pickle(folder / v).astype(float) if v.endswith(".pkl")
                                                          else read_distance_table(folder / v)) for k, v in meta["blocks"].items()})
        net = cls(tables)
        net.nodes = nodes
        net.fit_info = meta["fit"]
        for key, attr in (("edges", "curated_edges"), ("tissue", "tissue")):
            if key in meta and (folder / meta[key]).exists():
                setattr(net, attr, pd.read_pickle(folder / meta[key]))
        if (folder / "node_names.csv").exists():
            net.names = pd.read_csv(folder / "node_names.csv", index_col=0)
        if (folder / "module_annotation.json").exists():
            net.module_info = json.loads((folder / "module_annotation.json").read_text())
        return net

    def name_of(self, node: str) -> str:
        """Readable name (gene symbol, PubChem title, lipid abbreviation); falls back to the id."""
        if self.names is not None and node in self.names.index and isinstance(self.names.at[node, "name"], str):
            return self.names.at[node, "name"]
        return node

    def module_title(self, module: str) -> str:
        return self.module_info.get(module, {}).get("title", module)

    # ------------------------------------------------------------------ guards
    def _need_fit(self):
        if self.nodes is None:
            raise RuntimeError("Call .fit() (or HyperbolicNetwork.load) first.")

    def _need_modules(self):
        self._need_fit()
        if "module" not in self.nodes:
            raise RuntimeError("Call .find_modules() first.")
