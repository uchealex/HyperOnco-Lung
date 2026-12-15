"""Fit the hyperbolic network model from the command line (same steps as notebook 01).

    python scripts/fit_network.py --k 12
    python scripts/fit_network.py --metabolite-lipid data/network/metabolite_lipid_distance.csv \
        --lipid-protein data/network/lipid_protein_distance.csv \
        --metabolite-protein data/network/metabolite_protein_distance.csv --k 12
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.network import HyperbolicNetwork  # noqa: E402


def main():
    net_dir = ROOT / "data" / "network"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metabolite-lipid", default=net_dir / "metabolite_lipid_distance.csv")
    p.add_argument("--lipid-protein", default=net_dir / "lipid_protein_distance.csv")
    p.add_argument("--metabolite-protein", default=net_dir / "metabolite_protein_distance.csv")
    p.add_argument("--k", type=int, default=None, help="number of angular modules (default: silhouette)")
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--out", default=net_dir / "model")
    a = p.parse_args()

    exist = lambda f: f if f and Path(f).exists() else None
    net = HyperbolicNetwork.from_files(exist(a.metabolite_lipid), exist(a.lipid_protein), exist(a.metabolite_protein))
    print(net.tables.summary().to_string(index=False))
    net.fit(n_restarts=a.restarts, max_iter=a.max_iter)     # prints the overall and per-table fit
    net.find_modules(k=a.k)
    print(net.module_table()[["n_nodes", "n_metabolite", "n_lipid", "n_protein", "mean_r"]].to_string())
    net.save(a.out)
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()
