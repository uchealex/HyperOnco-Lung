"""Readable node names + biological module labels (run after build_network.py; online once, cached after).

    python scripts/annotate_network.py

Writes to data/network/model/:
  node_names.csv           id, name (short), long_name, lipid_class
  module_annotation.json   per module: label, Reactome area, enriched pathways, enriched lipid classes, examples
  module_enrichment.csv    every enrichment test (for checking)
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.network import HyperbolicNetwork  # noqa: E402
from hyperonco.network.annotation import (fetch_pubchem_titles, fetch_swisslipids, module_annotation,  # noqa: E402
                                          node_names)

ANN = ROOT / "data/network/annotation"
MODEL = ROOT / "data/network/model"
net = HyperbolicNetwork.load(MODEL)
nodes = net.nodes
mets = list(nodes.index[nodes.type == "metabolite"])
lips = list(nodes.index[nodes.type == "lipid"])
print(f"PubChem titles for {len(mets)} metabolites …")
pub = fetch_pubchem_titles(mets, ANN / "pubchem_titles.csv")
print(f"SwissLipids records for {len(lips)} lipids …")
sl = fetch_swisslipids(lips, ANN / "swisslipids.jsonl")
m = pd.read_csv(ROOT / "data/real/uniprot/mapping.csv", dtype=str)
gene_of = m.dropna(subset=["gene_primary"]).set_index("accession").gene_primary.to_dict()
names = node_names(nodes, pub, sl, gene_of)
names.to_csv(MODEL / "node_names.csv")
cov = {t: f"{names.loc[nodes.index[nodes.type == t], 'name'].ne(pd.Series(nodes.index[nodes.type == t], index=nodes.index[nodes.type == t])).mean():.0%}"
       for t in ("metabolite", "lipid", "protein")}
print("named:", cov)
print("lipid classes:", names.lipid_class.value_counts().head(12).to_dict())
info, table = module_annotation(nodes, names, ANN)
(MODEL / "module_annotation.json").write_text(json.dumps(info, indent=2))
table.sort_values(["module", "fdr"]).to_csv(MODEL / "module_enrichment.csv", index=False)
for mod, d in info.items():
    lc = ", ".join(f"{x['name']} ×{x['fold']}" for x in d["lipid_classes"][:2]) or "–"
    print(f"{mod:4s} [{d['area'] or '-'}] {d['title']}  | lipids: {lc} | {d['n_significant_pathways']} pathways FDR<0.05")

# knowledge-base page, so the assistant can answer "what is M3?" with sources
lines = ["# Network modules and their biology", "",
         "The 12 angular modules of the hyperbolic network were labelled by enrichment, not by hand: a hypergeometric "
         "test of each module's proteins against Reactome pathways (background: network proteins with Reactome "
         "annotation), and of its lipids against lipid classes, with Benjamini-Hochberg FDR < 0.05. Random modules of "
         "the same sizes give 0-1 significant pathways in total, so these labels reflect real structure. A module "
         "score is the mean inferred activity of the module's lipids and metabolites; it describes the neighbourhood "
         "of these pathways, not a measured pathway flux.", ""]
for mod, d in info.items():
    lines.append(f"## {mod}: {d['title']}")
    pw = "; ".join(f"{x['name']} ({x['k']} proteins, {x['fold']}x)" for x in d["pathways"]) or "none significant"
    lc = "; ".join(f"{x['name']} ({x['fold']}x)" for x in d["lipid_classes"]) or "none significant"
    comp = ", ".join(f"{k} {v}" for k, v in d["lipid_composition"].items()) or "no lipids"
    ex = ", ".join(d["example_metabolites"]) or "none"
    lines += [f"Reactome area: {d['area'] or 'none'}. Most enriched pathways: {pw}. "
              f"{d['n_significant_pathways']} pathways are significant in total.",
              f"Enriched lipid classes: {lc}. Lipid composition: {comp}. Example (hub) metabolites: {ex}.", ""]
(ROOT / "data/kb/network_modules.md").write_text("\n".join(lines))
print("wrote data/kb/network_modules.md")
