"""Network built from given coordinates + curated biology layer (edges, tissue map, metabolic report)."""
import numpy as np
import pandas as pd
import pytest

from hyperonco.network import HyperbolicNetwork, hyperbolic_distance
from hyperonco.network.biology import CuratedBiology
from hyperonco.network.propagation import PropagationKernel
from hyperonco.realdata.network_stream import stream_features
from hyperonco.preview.state import network_block


@pytest.fixture()
def files(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for kind, n, pre in (("metabolite", 12, "pubchem:"), ("lipid", 20, "SLM:"), ("protein", 40, "P")):
        for i in range(n):
            rows.append({"id": f"{pre}{i:05d}", "category": kind, "r": rng.uniform(15, 19), "theta": rng.uniform(0, 2 * np.pi)})
    nodes = pd.DataFrame(rows)
    prot = nodes[nodes.category == "protein"].id.tolist()
    other = nodes[nodes.category != "protein"]
    edges = [{"id1": prot[i % 40], "category1": "protein", "id2": o.id, "category2": o.category,
              "edge_category": " PheWeb" if o.category == "lipid" else "PubChem"} for i, o in enumerate(other.itertuples())]
    edges += [{"id1": prot[i], "category1": "protein", "id2": prot[i + 1], "category2": "protein", "edge_category": "HIPPIE"} for i in range(39)]
    tissue = pd.DataFrame({"protein": prot[:30] + prot[30:], "tissue_location": ["lung"] * 30 + ["liver"] * 10})
    p = {k: tmp_path / f"{k}.csv" for k in ("nodes", "edges", "tissue")}
    nodes.to_csv(p["nodes"], index=False); pd.DataFrame(edges).to_csv(p["edges"], index=False); tissue.to_csv(p["tissue"], index=False)
    return p


def test_from_coordinates_exact_distances_and_roundtrip(files, tmp_path):
    net = HyperbolicNetwork.from_coordinates(files["nodes"], files["edges"], files["tissue"])
    D = net.tables.get("lipid", "protein")
    a, b = D.index[3], D.columns[7]
    n = net.nodes
    assert D.loc[a, b] == pytest.approx(float(hyperbolic_distance(n.r[a], n.theta[a], n.r[b], n.theta[b])), rel=1e-5)
    assert set(net.curated_edges.edge_category) == {"PheWeb", "PubChem", "HIPPIE"}          # whitespace stripped
    net.find_modules(k=3)
    net.save(tmp_path / "model")
    assert not list((tmp_path / "model").glob("*_distance.pkl"))                    # distances recomputed, not stored
    net2 = HyperbolicNetwork.load(tmp_path / "model")
    assert net2.tables.get("lipid", "protein").loc[a, b] == pytest.approx(D.loc[a, b])
    assert len(net2.curated_edges) == len(net.curated_edges) and len(net2.tissue) == 40 and "module" in net2.nodes


def test_metabolic_report_and_node_features(files):
    net = HyperbolicNetwork.from_coordinates(files["nodes"], files["edges"], files["tissue"])
    net.find_modules(k=3)
    bio = CuratedBiology.from_network(net)
    assert bio.available and bio.tissue_status("P00000") == "lung" and bio.tissue_status("P00035") == "not in lung"
    chk = bio.geometry_check()
    assert {"auroc_short_distance", "median_angle_link_deg"} <= set(chk.columns)
    prot = net.nodes.index[net.nodes.type == "protein"]
    z = pd.DataFrame(0.0, index=["s1", "s2"], columns=prot)
    z.loc["s1", prot[:30]] = 3.0                                  # every lung protein raised -> every node up, enzymes agree
    z.loc["s1", "P00035"] = 6.0                                   # raised, not a lung protein
    z.loc["s2"] = np.nan                                          # no proteomics
    K = PropagationKernel.build(net.tables, k=3, tau=3.0, mode="two-way")
    act, cov, mods, dys, _ = network_block(z, K, net.nodes)
    f = stream_features(act, mods, dys, "nodes")
    assert f.shape[1] == act.shape[1] + 1 and f.loc["s1"].notna().all() and f.loc["s2"].isna().all()
    rep = bio.metabolic_report(act.loc["s1"], cov.loc["s1"], z.loc["s1"], top=5, min_coverage=0.0)
    assert rep["ectopic_proteins"][0]["protein"] == "P00035"
    assert any(e["supported"] for e in rep["up"]) and rep["modules"]


def test_lipid_classes_and_enrichment():
    from hyperonco.network.annotation import _bh, enrichment, lipid_class
    assert lipid_class("1-hexadecanoyl-2-...-phosphoethanolamine", "PE(16:0/16:1(9Z))", None) == "phosphatidylethanolamine"
    assert lipid_class(None, "LPC(16:0)", None) == "lysophosphatidylcholine"
    assert lipid_class("Ceramide (d18:1(4E))", float("nan"), None) == "ceramide"
    assert lipid_class("1-acyl-sn-glycero-3-phosphocholine", None, None) == "lysophosphatidylcholine"
    assert lipid_class("hexadecanoate", None, None) == "fatty acid"
    universe = {f"p{i}" for i in range(1000)}
    pathway = {f"p{i}" for i in range(50)}
    E = enrichment({"A": {f"p{i}" for i in range(40)} | {f"p{i}" for i in range(500, 560)}, "B": {f"p{i}" for i in range(600, 700)}},
                   {"pw": pathway}, universe)
    a = E[E.module == "A"].iloc[0]
    assert a.k == 40 and a.fold > 5 and a.fdr < 1e-10 and "B" not in set(E.module)     # B has <3 overlap -> not tested
    assert list(_bh([0.01, 0.04, 0.03])) == [0.03, 0.04, 0.04]
