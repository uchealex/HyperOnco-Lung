"""Retrain the network stream (tumour vs normal + LUAD/LSCC subtype) on CPTAC proteomics.

    python scripts/train_network_stream.py [--feature-set nodes|modules]

Keeps the existing patient split in models/network/samples_split.csv (so the CPTAC H&E slides,
which use the same split, never leak across it). Same steps as notebook 03.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.network import HyperbolicNetwork  # noqa: E402
from hyperonco.network.propagation import PropagationKernel  # noqa: E402
from hyperonco.realdata.config import Paths  # noqa: E402
from hyperonco.realdata.cptac_data import load_saved, patient_split  # noqa: E402
from hyperonco.realdata.network_stream import reference_stats, to_z, train_and_save  # noqa: E402
from hyperonco.realdata.uniprot import gene_to_accession, map_columns  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--feature-set", default="nodes", choices=["nodes", "modules"])
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--tau", type=float, default=3.0)
a = ap.parse_args()

P = Paths(ROOT)
net = HyperbolicNetwork.load(P.network_model)
proteins = list(net.nodes.index[net.nodes.type == "protein"])
cptac = load_saved(P.cptac)
g2a = gene_to_accession(pd.read_csv(P.uniprot / "mapping.csv", dtype=str), proteins)
log2, info = map_columns(cptac["proteomics"], g2a, proteins)
split_file = P.models / "network" / "samples_split.csv"
if split_file.exists():
    samples = cptac["samples"].join(pd.read_csv(split_file, index_col=0)[["split"]])
else:
    samples = cptac["samples"].join(patient_split(cptac["samples"], seed=0))
assert samples.groupby("patient_id").split.nunique().max() == 1
ref = reference_stats(log2, samples.index[(samples.split == "train") & (samples.label == 0)])
z = to_z(log2, ref)
K = PropagationKernel.build(net.tables, k=a.k, tau=a.tau, mode="two-way")
out = train_and_save(z, samples, K, net.nodes, P.models / "network", ref, g2a, feature_set=a.feature_set)
print(f"{log2.shape[0]} samples, {z.shape[1]:,} proteins, feature set '{a.feature_set}' ({out['features'].shape[1]} features)")
print(json.dumps(out["metrics"], indent=1))
