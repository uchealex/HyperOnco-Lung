"""Build the network model from the published HyperOnco embedding: no coordinate fitting.

    python scripts/build_network.py --k 12

Reads (defaults: the 'new data' folder):
  nodes_multi_omics_category2.csv     id, category, r, theta   (16,625 nodes)
  SupplTableS2_edges.csv              curated links (HIPPIE, SwissLipids, PheWeb, PubChem)
  protein_tissueLocation_clean.csv    protein -> tissue
Writes data/network/model/ (coordinates, modules, edges, tissue; distances are recomputed on load)
and data/network/model/biology_check.csv (are curated links short in the embedding?).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.network import HyperbolicNetwork  # noqa: E402
from hyperonco.network.biology import CuratedBiology  # noqa: E402

SRC = ROOT / "new data"
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--nodes", default=SRC / "nodes_multi_omics_category2.csv")
p.add_argument("--edges", default=SRC / "SupplTableS2_edges.csv")
p.add_argument("--tissue", default=SRC / "protein_tissueLocation_clean.csv")
p.add_argument("--k", type=int, default=12, help="number of angular modules")
p.add_argument("--out", default=ROOT / "data" / "network" / "model")
a = p.parse_args()

t0 = time.time()
net = HyperbolicNetwork.from_coordinates(a.nodes, a.edges, a.tissue)
print("nodes:", net.fit_info["n_nodes"], "| edges:", net.curated_edges.edge_category.value_counts().to_dict(),
      "| tissue rows:", len(net.tissue))
net.find_modules(k=a.k)
print(net.module_table()[["n_nodes", "n_metabolite", "n_lipid", "n_protein", "mean_r"]].to_string())
check = CuratedBiology.from_network(net).geometry_check()
net.fit_info["biology_check"] = check.round(4).reset_index().to_dict(orient="records")
net.save(a.out)
check.to_csv(Path(a.out) / "biology_check.csv")
print("\nAre curated links short in the embedding? (AUROC 0.5 = no, 1.0 = always)")
print(check.round(3).to_string())
print(f"\nsaved to {a.out} in {time.time() - t0:.0f} s")
