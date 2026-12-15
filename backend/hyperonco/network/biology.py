"""Curated biology on top of the hyperbolic network: real links, tissue expression, per-patient metabolic report.

Inputs (stored with the network model when built from the published embedding):
  edges   curated links. protein-lipid (SwissLipids, PheWeb), protein-metabolite (PubChem),
          protein-protein (HIPPIE). Every lipid and metabolite has at least one linked protein.
  tissue  protein -> tissues where it is expressed (lung is one of 50 tissues)

What this layer is for (and what it is not):
  Prediction does not improve with curated edges over shuffled ones (tested on CPTAC), so the
  tumour/subtype models use the propagation kernel. This layer makes the inferred metabolic
  picture *interpretable and checkable*: which enzymes actually link to a perturbed lipid or
  metabolite, whether they are measured and moving in the same direction, and whether a strongly
  raised protein is normally made in lung at all. Everything here is hypothesis generation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .geometry import angular_diff, hyperbolic_distance

EXTERNAL_URL = {"metabolite": "https://pubchem.ncbi.nlm.nih.gov/compound/{}",
                "lipid": "https://www.swisslipids.org/#/entity/{}/",
                "protein": "https://www.uniprot.org/uniprotkb/{}/entry"}


def external_url(node_id: str, kind: str) -> str:
    key = node_id.split(":", 1)[1] if kind == "metabolite" and ":" in node_id else node_id
    return EXTERNAL_URL.get(kind, "{}").format(key)


class CuratedBiology:
    def __init__(self, nodes: pd.DataFrame, edges: pd.DataFrame | None, tissue: pd.DataFrame | None,
                 home_tissue: str = "lung", names: pd.DataFrame | None = None, module_info: dict | None = None):
        self.nodes = nodes
        self.names = names
        self.module_info = module_info or {}
        self.edges = edges if edges is not None else pd.DataFrame(columns=["id1", "category1", "id2", "category2", "edge_category"])
        e = self.edges
        self.links = e[e.category2 != "protein"].rename(columns={"id1": "protein", "id2": "node", "edge_category": "source"})[
            ["protein", "node", "source"]].reset_index(drop=True)
        self._by_node = self.links.groupby("node").protein.apply(list).to_dict()
        self._by_protein = self.links.groupby("protein").node.apply(list).to_dict()
        self.home_tissue = home_tissue
        self.panel, self.panel_info = None, {}
        self.literature = {}
        self.has_tissue = tissue is not None and len(tissue) > 0
        if self.has_tissue:
            self.n_tissues = int(tissue.tissue_location.nunique())
            self.breadth = tissue.groupby("protein").size()
            self.home = set(tissue.protein[tissue.tissue_location == home_tissue])
            self.annotated = set(tissue.protein)
        else:
            self.n_tissues, self.breadth, self.home, self.annotated = 0, pd.Series(dtype=int), set(), set()

    @classmethod
    def from_network(cls, net) -> "CuratedBiology":
        return cls(net.nodes, getattr(net, "curated_edges", None), getattr(net, "tissue", None),
                   names=getattr(net, "names", None), module_info=getattr(net, "module_info", {}))

    def set_panel(self, panel: pd.DataFrame | None, info: dict | None = None) -> None:
        """Cohort-level marker panel (network/marker_panel.py, scripts/build_marker_panel.py)."""
        self.panel = panel if panel is not None and len(panel) else None
        self.panel_info = info or {}

    def set_literature(self, lit: dict | None) -> None:
        """PubMed co-mention counts for the panel markers and module annotation (scripts/build_literature_evidence.py)."""
        self.literature = lit or {}

    def _searches(self, q: str) -> dict:
        Q = self.literature.get("queries") or {}
        return {"all": q, "cancer": f"{q} AND {Q.get('cancer', '')}", "lung": f"{q} AND {Q.get('lung_cancer', '')}",
                "lung_blood": f"{q} AND {Q.get('lung_cancer', '')} AND {Q.get('blood', '')}"}

    def node_literature(self, node: str) -> dict | None:
        lit = self.literature
        mk = (lit.get("markers") or {}).get(node)
        if not mk:
            return None
        e = (lit.get("terms") or {}).get(mk["term"])
        if not e:
            return None
        papers = lit.get("papers") or {}
        return {"term": mk["term"], "level": mk["level"], "searches": self._searches(e["query"]), "tier": e["tier"],
                **{k: e[k] for k in ("n_total", "n_cancer", "n_lung", "n_lung_blood")},
                "top_papers": [{"pmid": p, **papers.get(p, {})} for p in e.get("top_lung_pmids", [])]}

    def module_literature(self, module: str) -> list:
        lit = self.literature
        terms, papers = lit.get("terms") or {}, lit.get("papers") or {}
        out = []
        for t in (lit.get("modules") or {}).get(str(module), []):
            e = terms.get(t["term"])
            if e:
                out.append({"term": t["term"], "kind": t["kind"], "tier": e["tier"], "searches": self._searches(e["query"]),
                            "concept": e["query"], "merged": t.get("merged", []), "fdr": t.get("fdr"),
                            **{k: e[k] for k in ("n_total", "n_cancer", "n_lung", "n_lung_blood")},
                            "top_papers": [{"pmid": p, **papers.get(p, {})} for p in e.get("top_lung_pmids", [])[:2]]})
        return out

    def name(self, node: str) -> str:
        if self.names is not None and node in self.names.index and isinstance(self.names.at[node, "name"], str):
            return self.names.at[node, "name"]
        return node

    def detail(self, node: str) -> dict:
        if self.names is None or node not in self.names.index:
            return {}
        r = self.names.loc[node]
        return {k: r[k] for k in ("long_name", "lipid_class") if k in r and isinstance(r[k], str)}

    @property
    def available(self) -> bool:
        return len(self.links) > 0

    # ------------------------------------------------------------------ lookups
    def enzymes(self, node: str) -> list[str]:
        return self._by_node.get(node, [])

    def linked_nodes(self, protein: str) -> list[str]:
        return self._by_protein.get(protein, [])

    def tissue_status(self, protein: str) -> str:
        """'lung' (expressed in lung), 'not in lung' (annotated elsewhere only) or 'unknown'."""
        if not self.has_tissue or protein not in self.annotated:
            return "unknown"
        return self.home_tissue if protein in self.home else f"not in {self.home_tissue}"

    def proteins_used_mask(self, proteins) -> np.ndarray:
        return np.array([p in self.home for p in proteins]) if self.has_tissue else np.ones(len(proteins), bool)

    # ------------------------------------------------------------------ validation
    def geometry_check(self, n_random: int = 3, seed: int = 0) -> pd.DataFrame:
        """Are curated links short in the hyperbolic embedding? AUROC of (short distance -> curated link) vs random pairs
        of the same node types. 0.5 = geometry ignores the biology; 1.0 = every link is shorter than every random pair."""
        from sklearn.metrics import roc_auc_score
        nd, rng, rows = self.nodes, np.random.default_rng(seed), []
        for cat, g in self.edges.groupby("edge_category"):
            a, b = nd.loc[g.id1], nd.loc[g.id2]
            d_e = hyperbolic_distance(a.r.values, a.theta.values, b.r.values, b.theta.values)
            ang_e = angular_diff(a.theta.values, b.theta.values)
            pa, pb = nd[nd.type == g.category1.iloc[0]], nd[nd.type == g.category2.iloc[0]]
            m = len(g) * n_random
            ia, ib = rng.integers(len(pa), size=m), rng.integers(len(pb), size=m)
            d_r = hyperbolic_distance(pa.r.values[ia], pa.theta.values[ia], pb.r.values[ib], pb.theta.values[ib])
            ang_r = angular_diff(pa.theta.values[ia], pb.theta.values[ib])
            y = np.r_[np.ones(len(g)), np.zeros(m)]
            same_mod = float((nd.module.reindex(g.id1).values == nd.module.reindex(g.id2).values).mean()) if "module" in nd else np.nan
            rows.append({"links": cat, "kind": f"{g.category1.iloc[0]}-{g.category2.iloc[0]}", "n": int(len(g)),
                         "median_angle_link_deg": float(np.degrees(np.median(ang_e))),
                         "median_angle_random_deg": float(np.degrees(np.median(ang_r))),
                         "auroc_short_distance": float(roc_auc_score(y, -np.r_[d_e, d_r])),
                         "same_module_share": same_mod})
        return pd.DataFrame(rows).set_index("links")

    # ------------------------------------------------------------------ per patient
    def metabolic_report(self, activity: pd.Series, coverage: pd.Series, z: pd.Series, top: int = 8,
                         min_coverage: float = 0.5, ectopic_z: float = 3.0) -> dict:
        """Hypothesis-generating summary of one sample's inferred metabolic state.

        activity  inferred lipid/metabolite activity (z units, vs normal lung tissue)
        coverage  share of each node's kernel neighbourhood that was measured
        z         protein z-scores (NaN = not measured)
        """
        nd = self.nodes
        a = activity.dropna()
        a = a[coverage.reindex(a.index).fillna(0) >= min_coverage]
        zf = z.dropna()

        def node_entry(n):
            enz = []
            for p in self.enzymes(n):
                zv = zf.get(p, np.nan)
                enz.append({"protein": p, "name": self.name(p), "z": None if pd.isna(zv) else round(float(zv), 2),
                            "tissue": self.tissue_status(p), "url": external_url(p, "protein")})
            enz.sort(key=lambda d: -abs(d["z"]) if d["z"] is not None else 0)
            act = float(a[n])
            measured = [d for d in enz if d["z"] is not None]
            agree = [d for d in measured if np.sign(d["z"]) == np.sign(act) and abs(d["z"]) >= 1]
            kind = nd.loc[n, "type"]
            mod = nd.loc[n, "module"] if "module" in nd else None
            return {"id": n, "name": self.name(n), **self.detail(n), "type": kind, "module": mod,
                    "module_title": self.module_info.get(mod, {}).get("title"),
                    "activity": round(act, 2), "coverage": round(float(coverage.get(n, np.nan)), 2),
                    "url": external_url(n, kind), "enzymes": enz[:6], "n_enzymes": len(enz),
                    "n_enzymes_measured": len(measured), "enzymes_agreeing": len(agree),
                    "supported": len(agree) > 0, "literature": self.node_literature(n)}

        up = [node_entry(n) for n in a.sort_values(ascending=False).index[:top] if a[n] > 0]
        down = [node_entry(n) for n in a.sort_values().index[:top] if a[n] < 0]

        cand, panel_out = [], None
        if self.panel is not None:
            # cohort-validated panel: markers shifted beyond the training-normal 95% band in their panel
            # direction in THIS sample, most shifted first, still backed by a measured curated enzyme
            from .marker_panel import shifted
            sh = shifted(self.panel, activity).reindex(self.panel.index)
            sh = sh[(sh > 0) & sh.index.isin(a.index)].sort_values(ascending=False)
            for n in sh.index:
                e = node_entry(n)
                pr = self.panel.loc[n]
                e.update({"panel_direction": pr.direction, "beyond_normal": round(float(sh[n]), 2),
                          "test_auroc": None if pd.isna(pr.get("test_auroc", np.nan)) else float(pr.test_auroc),
                          "train_auroc": float(pr.train_auroc), "represents": int(pr.represents)})
                if e["supported"]:
                    cand.append(e)
                if len(cand) >= top:
                    break
            info = self.panel_info
            panel_out = {"size": int(len(self.panel)), "shifted_here": int(len(sh)), "criteria": info.get("criteria", {}),
                         "test_auroc_median": info.get("test_auroc_median"), "test_auroc_min": info.get("test_auroc_min"),
                         "n_train": info.get("n_train")}
        else:
            # no panel built: strongly shifted in this sample AND backed by a measured curated enzyme moving the same way
            for n in a.abs().sort_values(ascending=False).index[:60]:
                e = node_entry(n)
                if e["supported"]:
                    cand.append(e)
                if len(cand) >= top:
                    break

        # modules: direction and strength, with the curated enzymes that move most inside each
        mods = []
        if "module" in nd:
            mod_of = nd.module.reindex(a.index)
            for m, vals in a.groupby(mod_of):
                members = vals.index
                prots = sorted({p for n in members for p in self.enzymes(n)})
                pz = zf.reindex(prots).dropna()
                pz = pz.reindex(pz.abs().sort_values(ascending=False).index).head(4)
                mi = self.module_info.get(m, {})
                mods.append({"module": m, "title": mi.get("title"), "area": mi.get("area"),
                             "pathways": [x["name"] for x in mi.get("pathways", [])[:3]],
                             "lipid_classes": [x["name"] for x in mi.get("lipid_classes", [])[:2]],
                             "score": round(float(vals.mean()), 3), "n_nodes": int(len(vals)),
                             "share_up": round(float((vals > 0).mean()), 2),
                             "top_enzymes": [{"protein": p, "name": self.name(p), "z": round(float(v), 2), "tissue": self.tissue_status(p)}
                                             for p, v in pz.items()],
                             "literature": self.module_literature(m) if self.literature else None})
            mods.sort(key=lambda d: -abs(d["score"]))

        # proteins strongly raised that are not normally made in lung (possible tumour-derived / ectopic signal)
        ectopic = []
        if self.has_tissue:
            hi = zf[zf >= ectopic_z].sort_values(ascending=False)
            for p, v in hi.items():
                if self.tissue_status(p).startswith("not in"):
                    ectopic.append({"protein": p, "name": self.name(p), "z": round(float(v), 2), "n_tissues": int(self.breadth.get(p, 0)),
                                    "linked_nodes": len(self.linked_nodes(p)), "url": external_url(p, "protein")})
                if len(ectopic) >= top:
                    break

        return {"available": True, "n_nodes_scored": int(len(a)), "min_coverage": min_coverage,
                "up": up, "down": down, "candidate_markers": cand, "marker_panel": panel_out, "modules": mods,
                "literature_meta": ({k: self.literature.get(k) for k in ("queries", "built", "note")} if self.literature else None), "ectopic_proteins": ectopic,
                "n_tissues": self.n_tissues, "home_tissue": self.home_tissue,
                "caveat": ("Inferred from proteins through the network, not measured metabolites. "
                           "Research hypotheses only: candidate markers need confirmation by targeted "
                           "metabolomics/lipidomics, and nothing here is treatment advice.")}
