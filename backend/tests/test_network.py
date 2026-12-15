import numpy as np
import pandas as pd
import pytest

from hyperonco.network import HyperbolicNetwork, hyperbolic_distance
from hyperonco.network.embedding import fit_coordinates
from hyperonco.network.loader import NetworkTables


def synthetic_tables(n_a=40, n_b=60, seed=1):
    """Two node types placed in 4 angular clusters at large radius, like a real embedding."""
    rng = np.random.default_rng(seed)
    centres = np.array([0.3, 1.9, 3.4, 5.0])
    ca, cb = rng.integers(0, 4, n_a), rng.integers(0, 4, n_b)
    ta, tb = centres[ca] + rng.normal(0, 0.12, n_a), centres[cb] + rng.normal(0, 0.12, n_b)
    ra, rb = rng.uniform(14, 19, n_a), rng.uniform(14, 19, n_b)
    d = hyperbolic_distance(ra[:, None], ta[:, None], rb[None, :], tb[None, :])
    a_ids = [f"pubchem:{i}" for i in range(n_a)]
    b_ids = [f"SLM:{i:09d}" for i in range(n_b)]
    df = pd.DataFrame(d, index=a_ids, columns=b_ids)
    truth = pd.Series(np.r_[ca, cb], index=a_ids + b_ids)
    return NetworkTables({("metabolite", "lipid"): df}), truth


def test_distance_symmetry_and_zero():
    assert hyperbolic_distance(5, 1.0, 5, 1.0) == pytest.approx(0, abs=1e-6)
    assert hyperbolic_distance(3, 0.2, 7, 2.0) == pytest.approx(hyperbolic_distance(7, 2.0, 3, 0.2))
    # large-radius approximation d ~ r1 + r2 + 2 ln sin(dtheta/2)
    approx = 15 + 16 + 2 * np.log(np.sin(1.0 / 2))
    assert hyperbolic_distance(15, 0, 16, 1.0) == pytest.approx(approx, abs=1e-3)


def test_gradient_matches_finite_differences():
    tables, _ = synthetic_tables(6, 7)
    df = tables.blocks[("metabolite", "lipid")]
    # reach into the closure by fitting 0 iterations is awkward; recompute loss directly
    from hyperonco.network import embedding as E
    blocks = [(list(df.index), list(df.columns), df.values)]
    captured = {}
    orig = E.minimize

    def spy(fun, x0, **kw):
        captured["fun"], captured["x0"] = fun, x0
        return orig(fun, x0, **{**kw, "options": {"maxiter": 1}})

    E.minimize = spy
    try:
        fit_coordinates(blocks, tables.node_types, n_restarts=1)
    finally:
        E.minimize = orig
    f, x = captured["fun"], captured["x0"] + 0.01
    _, g = f(x)
    eps = 1e-6
    num = np.array([(f(x + eps * e)[0] - f(x - eps * e)[0]) / (2 * eps) for e in np.eye(len(x))])
    assert np.allclose(g, num, rtol=1e-3, atol=1e-6)


def test_fit_recovers_distances_and_modules():
    tables, truth = synthetic_tables()
    net = HyperbolicNetwork(tables)
    res = net.fit(n_restarts=2, verbose=False)
    assert res.pearson_r > 0.95
    net.find_modules(k=4)
    # recovered modules should match the planted clusters (up to relabelling)
    ct = pd.crosstab(net.nodes["module"], truth.reindex(net.nodes.index))
    purity = ct.max(axis=1).sum() / ct.values.sum()
    assert purity > 0.9


def test_nearest_save_load(tmp_path):
    tables, _ = synthetic_tables()
    net = HyperbolicNetwork(tables)
    net.fit(n_restarts=1, verbose=False)
    net.find_modules(k=4)
    near = net.nearest("pubchem:0", k=5)
    assert len(near) == 5 and near["distance"].is_monotonic_increasing
    net.save(tmp_path)
    net2 = HyperbolicNetwork.load(tmp_path)
    assert net2.nodes.shape == net.nodes.shape
    assert net2.tables.get("lipid", "metabolite").shape == (60, 40)
    edges = net2.edges(quantile=0.05)
    assert {"source", "target", "weight"} <= set(edges.columns) and len(edges) > 0


def test_loader_orients_files_with_unprefixed_protein_ids(tmp_path):
    from hyperonco.network.loader import load_network
    lip = ["SLM:000000001", "SLM:000000002"]
    met = ["pubchem:1", "pubchem:2", "pubchem:3"]
    prot = ["P49327", "FASN", "Q13085"]                      # no prefix, as in many real files
    pd.DataFrame(np.ones((3, 2)), index=met, columns=lip).to_csv(tmp_path / "ml.csv")
    pd.DataFrame(np.ones((3, 2)), index=prot, columns=lip).to_csv(tmp_path / "lp.csv")    # flipped
    pd.DataFrame(np.ones((3, 3)), index=met, columns=prot).to_csv(tmp_path / "mp.csv")
    t = load_network(tmp_path / "ml.csv", tmp_path / "lp.csv", tmp_path / "mp.csv")
    assert t.get("lipid", "protein").shape == (2, 3)
    assert set(t.nodes_of("protein")) == set(prot)
    pd.DataFrame(np.ones((2, 2)), index=["a", "b"], columns=["c", "d"]).to_csv(tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="Prefix the IDs"):
        load_network(tmp_path / "bad.csv")


def test_place_nodes_recovers_planted_proteins():
    from hyperonco.network.embedding import place_nodes
    from hyperonco.network.geometry import pairwise_distance
    rng = np.random.default_rng(3)
    anchors = pd.DataFrame({"r": rng.uniform(16, 20, 200), "theta": rng.uniform(0, 2 * np.pi, 200)},
                           index=[f"SLM:{i}" for i in range(200)])
    rp, tp = rng.uniform(16, 19, 300), rng.uniform(0, 2 * np.pi, 300)
    D = pd.DataFrame(pairwise_distance(anchors.r.values, anchors.theta.values, rp, tp) + rng.normal(0, 0.2, (200, 300)),
                     index=anchors.index, columns=[f"P{i}" for i in range(300)])
    coords, rmse = place_nodes(anchors, D)
    ang = np.abs(np.angle(np.exp(1j * (coords.theta.values - tp))))
    assert np.median(np.degrees(ang)) < 1 and np.median(np.abs(coords.r.values - rp)) < 0.1
    assert np.median(rmse) < 0.3
