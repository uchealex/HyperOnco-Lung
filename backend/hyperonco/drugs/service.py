"""Per-patient drug repurposing view: simulation for this tumour + prebuilt drug evidence (models/drugs/drug_repurposing.json)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .repurpose import KnockdownSimulator


def novelty(d: dict) -> str:
    """Where the drug stands in lung cancer, from registered trials and publications."""
    tr, pm = d.get("lung_cancer_trials"), d.get("pubmed_lung_cancer")
    if tr is None and pm is None:
        return "not checked"
    tr, pm = tr or 0, pm or 0
    if tr >= 20 or pm >= 200:
        return "established in lung cancer"
    if tr > 0 or pm >= 10:
        return "explored in lung cancer"
    return "new for lung cancer"


class DrugService:
    def __init__(self, data: dict, weights: pd.DataFrame, bundle: dict, node_r: pd.Series, biology=None):
        self.data = data
        self.drugs = data["drugs"]
        self.by_name = {d["drug"]: d for d in self.drugs}
        self.bio = biology
        panel = getattr(biology, "panel", None)
        self.sim = KnockdownSimulator(weights, bundle, node_r, panel)
        self.panel = panel
        self.mimicry = data.get("mimicry") or []

    def _name(self, node):
        return self.bio.name(node) if self.bio is not None else node

    def patient(self, z: pd.Series, activity: pd.Series, top: int = 25) -> dict:
        if activity.isna().all():
            return {"available": False, "reason": "no proteomics for this sample"}
        sim = self.sim.simulate(z, activity, self.drugs)
        sim = sim.sort_values(["delta_logit", "targets_corrected"], ascending=[True, False])
        hits = sim[sim.targets_corrected > 0]
        shifted_nodes = set()
        if self.panel is not None:
            from ..network.marker_panel import shifted
            s = shifted(self.panel, activity)
            shifted_nodes = set(s.index[s > 0])
        rows = []
        for name, r in hits.head(top).iterrows():
            d = self.by_name[name]
            tg = []
            for t in d["targets"]:
                v = z.get(t["uniprot"], np.nan)
                corrected = np.isfinite(v) and ((t["action"] in ("inhibits", "unknown") and v > 0) or (t["action"] == "activates" and v < 0))
                links = [n for n in (self.bio._by_protein.get(t["uniprot"], []) if self.bio is not None else [])]
                tg.append({**{k: t.get(k) for k in ("uniprot", "gene", "action", "types", "sources", "curated_enzyme", "affinity",
                                                    "target_ligands_bindingdb", "target_ligands_sub_um")},
                           "z": None if not np.isfinite(v) else round(float(v), 2), "corrected": bool(corrected),
                           "panel_markers_linked": [{"node": n, "name": self._name(n)} for n in links if n in shifted_nodes][:4],
                           "n_metabolic_links": len(links)})
            tg.sort(key=lambda t: (not t["corrected"], -(abs(t["z"]) if t["z"] is not None else 0)))
            rows.append({"drug": name, "names": d["names"][:3], "delta_logit": round(float(r.delta_logit), 3),
                         "new_p_network": round(float(1 / (1 + np.exp(-r.new_logit))), 4),
                         "targets_corrected": int(r.targets_corrected), "n_targets": len(d["targets"]),
                         "panel_normalised": int(r.get("panel_normalised", 0)), "targets": tg[:6],
                         "pubchem": d.get("pubchem"), "lung_cancer_trials": d.get("lung_cancer_trials"),
                         "pubmed_lung_cancer": d.get("pubmed_lung_cancer"), "novelty": novelty(d), "cohort": d.get("cohort"),
                         "concept_ids": d["concept_ids"][:3]})
        # metabolite-mimetic drugs for this tumour's most shifted metabolites
        mets = activity[[i for i in activity.index if str(i).startswith("pubchem:")]].dropna()
        focus = list(dict.fromkeys([n for n in shifted_nodes if str(n).startswith("pubchem:")] +
                                   list(mets.abs().sort_values(ascending=False).index[:25])))
        by_met = {}
        for x in self.mimicry:
            if x["metabolite"] in focus:
                by_met.setdefault(x["metabolite"], []).append(x)
        mim = []
        for node, pairs in by_met.items():
            a_val = float(activity.get(node, np.nan))
            pairs = sorted(pairs, key=lambda r: (-r.get("n_shared_enzymes", 0), -r["tanimoto"]))
            mim.append({"metabolite": node, "name": self._name(node),
                        "activity": None if not np.isfinite(a_val) else round(a_val, 2),
                        "panel_marker": node in shifted_nodes,
                        "n_enzymes": pairs[0].get("n_metabolite_enzymes", 0),
                        "hypothesis": ("compete with the raised metabolite at its enzymes" if a_val > 0 else
                                       "stand in for the lowered metabolite at its enzymes"),
                        "drugs": [{"drug": r["drug"], "tanimoto": r["tanimoto"], "identical": bool(r.get("identical")),
                                   "shared_enzymes": r.get("shared_enzymes", []), "support": r.get("support"),
                                   "novelty": novelty(self.by_name.get(r["drug"], {})),
                                   "cid": (self.by_name.get(r["drug"], {}).get("pubchem") or {}).get("CID")}
                                  for r in pairs[:4]]})
        mim.sort(key=lambda x: (-max((d["shared_enzymes"] and 1 or 0) for d in x["drugs"]), not x["panel_marker"],
                                -abs(x["activity"] or 0)))
        return {"available": True, "base_logit": round(float(sim.base_logit.iloc[0]), 3),
                "n_drugs": len(self.drugs), "n_with_effect": int((sim.delta_logit < 0).sum()), "n_correcting": int(len(hits)),
                "panel_shifted": int(sim.get("panel_shifted_before", pd.Series([0])).iloc[0]),
                "candidates": rows, "mimicry": mim[:12],
                "meta": {k: self.data.get(k) for k in ("built", "n_held_out_tumours", "counts", "sources", "method")}}
