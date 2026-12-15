"""Drug repurposing: salt merging, action types, interaction filter, knock-down simulation, mimicry."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyperonco.drugs.repurpose import KnockdownSimulator, action_of, base_name, keep_interaction, tanimoto_matches  # noqa: E402
from hyperonco.drugs.service import novelty  # noqa: E402
from hyperonco.network.propagation import PropagationKernel  # noqa: E402


def test_base_name_merges_salts():
    assert base_name("EFLORNITHINE HYDROCHLORIDE") == "eflornithine"
    assert base_name("PEMETREXED DISODIUM") == "pemetrexed"
    assert base_name("Imatinib mesylate") == "imatinib"


def test_action_and_filter():
    assert action_of(["inhibitor"]) == "inhibits"
    assert action_of(["agonist"]) == "activates"
    assert action_of([]) == "unknown" and action_of(["inhibitor", "agonist"]) == "unknown"
    assert keep_interaction(["ChEMBL"], []) and keep_interaction(["NCI"], ["inhibitor"])
    assert not keep_interaction(["NCI", "DTC"], [])


def test_novelty():
    assert novelty({"lung_cancer_trials": 40, "pubmed_lung_cancer": 900}) == "established in lung cancer"
    assert novelty({"lung_cancer_trials": 2, "pubmed_lung_cancer": 3}) == "explored in lung cancer"
    assert novelty({"lung_cancer_trials": 0, "pubmed_lung_cancer": 4}) == "new for lung cancer"
    assert novelty({}) == "not checked"


def _toy():
    rng = np.random.default_rng(0)
    prots, nodes = [f"P{i}" for i in range(6)], [f"n{i}" for i in range(4)]
    W = pd.DataFrame(rng.random((4, 6)) * (rng.random((4, 6)) > 0.4), index=nodes, columns=prots)
    W.iloc[:, 0] = [1.0, 0.5, 0, 0]
    kern = PropagationKernel(W, 3.0, 5, "nearest")
    Z = pd.DataFrame(rng.normal(size=(60, 6)), columns=prots)
    y = (Z["P0"] + 0.3 * rng.normal(size=60) > 0).astype(int)
    act, _ = kern.propagate(Z)
    r = pd.Series([0.1, 0.2, 0.3, 0.4], index=nodes)
    h = np.exp(-(r - r.min()) / 2).values
    X = act.fillna(0).copy()
    X["dysregulation"] = (act.abs().fillna(0).values * h).sum(1) / (act.notna().values * h).sum(1)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    return kern, {"model": model, "features": list(X.columns)}, r


def test_knockdown_matches_full_repropagation():
    kern, bundle, r = _toy()
    sim = KnockdownSimulator(kern.weights, bundle, r)
    z = pd.Series([2.0, -1.0, 0.5, np.nan, 1.0, -0.5], index=kern.weights.columns)
    act = kern.propagate(z.to_frame().T)[0].iloc[0]
    drugs = [{"drug": "inh", "targets": [{"uniprot": "P0", "action": "inhibits"}]},
             {"drug": "act", "targets": [{"uniprot": "P1", "action": "activates"}]},
             {"drug": "wrongway", "targets": [{"uniprot": "P1", "action": "inhibits"}]},      # lowered target: inhibitor can't fix
             {"drug": "unmeasured", "targets": [{"uniprot": "P3", "action": "inhibits"}]}]
    res = sim.simulate(z, act, drugs)
    for name, prot in (("inh", "P0"), ("act", "P1")):
        z2 = z.copy(); z2[prot] = 0.0
        a2 = kern.propagate(z2.to_frame().T)[0]
        expect = sim._logit(a2.reindex(columns=kern.weights.index).values)[0]
        assert abs(res.loc[name, "new_logit"] - expect) < 1e-9
        assert res.loc[name, "targets_corrected"] == 1
    assert res.loc["wrongway", "delta_logit"] == 0 and res.loc["unmeasured", "targets_corrected"] == 0
    assert res.loc["inh", "delta_logit"] < 0          # P0 drives the tumour label in the toy model


def test_tanimoto_mimicry():
    m = tanimoto_matches({"methotrexate": "CN(CC1=CN=C2C(=N1)C(=NC(=N2)N)N)C3=CC=C(C=C3)C(=O)NC(CCC(=O)O)C(=O)O",
                          "aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O"},
                         {"folate": "C1=CC(=CC=C1C(=O)NC(CCC(=O)O)C(=O)O)NCC2=CN=C3C(=N2)C(=O)NC(=N3)N"}, min_sim=0.4)
    assert [x["drug"] for x in m] == ["methotrexate"]


def test_annotate_mimicry_finds_the_mechanistic_link():
    from hyperonco.drugs.repurpose import annotate_mimicry
    pairs = [{"metabolite": "pubchem:135398658", "drug": "methotrexate", "tanimoto": 0.72},
             {"metabolite": "pubchem:135398658", "drug": "lookalike", "tanimoto": 0.80}]
    out = annotate_mimicry(pairs,
                           drug_targets={"methotrexate": {"P00374": "inhibits"}, "lookalike": {"Q99999": "inhibits"}},
                           met_enzymes={"pubchem:135398658": ["P00374", "P04818"]},
                           enzyme_gene={"P00374": "DHFR"})
    assert [m["drug"] for m in out] == ["methotrexate", "lookalike"]      # mechanism outranks higher similarity
    assert out[0]["shared_enzymes"] == [{"uniprot": "P00374", "gene": "DHFR", "action": "inhibits"}]
    assert out[0]["n_metabolite_enzymes"] == 2 and out[0]["support"].startswith("acts on")
    assert out[1]["n_shared_enzymes"] == 0 and out[1]["support"].startswith("structure only")


def test_base_name_keeps_drugs_that_are_counterions():
    assert base_name("ARGININE") == "arginine" and base_name("ARGININE HYDROCHLORIDE") == "arginine"
    assert base_name("CALCIUM") == "calcium"
