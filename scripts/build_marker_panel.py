"""Learn the cohort-level lipid/metabolite marker panel from the TRAINING split (see network/marker_panel.py).

    python scripts/build_marker_panel.py

Uses the saved network stream (models/network: reference, kernel, patient split), so the activities are
exactly the ones the app computes. Writes models/network/marker_panel.csv + marker_panel.json; the app's
metabolic report then draws its candidate markers from this panel.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.network import HyperbolicNetwork  # noqa: E402
from hyperonco.network.biology import CuratedBiology  # noqa: E402
from hyperonco.network.marker_panel import learn_marker_panel  # noqa: E402
from hyperonco.network.propagation import PropagationKernel  # noqa: E402
from hyperonco.realdata.app_state import load_network_stream  # noqa: E402
from hyperonco.realdata.config import Paths  # noqa: E402
from hyperonco.realdata.cptac_data import load_saved  # noqa: E402
from hyperonco.realdata.network_stream import to_z  # noqa: E402
from hyperonco.realdata.uniprot import map_columns  # noqa: E402

P = Paths(ROOT)
net = HyperbolicNetwork.load(P.network_model)
ns = load_network_stream(P, net)
if ns is None:
    raise SystemExit("No network stream in models/network: run scripts/train_network_stream.py first.")
samples = ns["samples"]
data = load_saved(P.cptac)
proteins = list(net.nodes.index[net.nodes.type == "protein"])
log2, _ = map_columns(data["proteomics"].loc[samples.index], ns["gene_to_acc"], proteins)
z = to_z(log2, ns["reference"])
K: PropagationKernel = ns["kernel"]
activity, coverage = K.propagate(z)

panel, summary = learn_marker_panel(activity, coverage, samples)
bio = CuratedBiology.from_network(net)
if len(panel):
    panel.insert(0, "name", [bio.name(n) for n in panel.index])
    panel.insert(1, "type", net.nodes.type.reindex(panel.index).values)
    panel.insert(2, "module", net.nodes.module.reindex(panel.index).values if "module" in net.nodes else None)
    panel = panel.sort_values("train_auroc", ascending=False)
out = P.models / "network"
panel.to_csv(out / "marker_panel.csv")
(out / "marker_panel.json").write_text(json.dumps(summary, indent=2))

print("nodes passing each step:", " -> ".join(f"{k} {v}" for k, v in summary["steps"].items()))
print(f"panel: {len(panel)} markers "
      f"({(panel.direction == 'up').sum() if len(panel) else 0} up, {(panel.direction == 'down').sum() if len(panel) else 0} down)")
if "test_auroc_median" in summary:
    print(f"held-out test AUROC per marker: median {summary['test_auroc_median']:.3f}, min {summary['test_auroc_min']:.3f}")
cols = [c for c in ["name", "type", "direction", "train_auroc", "stability", "represents", "test_auroc"] if c in panel]
print(panel[cols].head(15).to_string())
