"""Patient-aligned CPTAC histology: slide<->sample matching, download completeness, learned fusion, subtype votes."""
import numpy as np
import pandas as pd

from hyperonco.realdata.cptac_histology import slide_table
from hyperonco.realdata.scoring import RealScoring


def test_slide_table_ids_split_and_completeness(tmp_path):
    sel = pd.DataFrame({"patient_id": ["C3L-1", "C3L-1", "C3N-2"], "series_uid": ["u1", "u2", "u3"],
                        "tissue": ["tumour", "normal", "tumour"], "cohort": ["LUAD", "LUAD", "LSCC"],
                        "split": ["train", "train", "test"], "series_size_MB": [1.0, 1.0, 2.0], "label": [1, 0, 1]})
    sel.to_csv(tmp_path / "sel.csv", index=False)
    for pid, uid, mb in (("C3L-1", "u1", 1.0), ("C3L-1", "u2", 1.0), ("C3N-2", "u3", 1.0)):      # u3 only half there
        d = tmp_path / "slides" / pid / f"SM_{uid}"
        d.mkdir(parents=True)
        (d / "a.dcm").write_bytes(b"0" * int(mb * 1e6))
    t = slide_table(tmp_path / "sel.csv", tmp_path / "slides", tmp_path / "feat")
    assert list(t.index) == ["LUAD:C3L-1", "LUAD:C3L-1.N"]             # same ids as the proteomics samples
    assert t.loc["LUAD:C3L-1", "label"] == 1 and t.loc["LUAD:C3L-1.N", "label"] == 0
    assert (t.split == "train").all() and t.path.str.endswith(".dcm").all()


def test_learned_fusion_and_subtype_votes():
    rng = np.random.default_rng(0)
    n = 200
    ids = [f"S{i}" for i in range(n)]
    y = pd.Series(rng.integers(0, 2, n), index=ids)
    groups = pd.Series([f"P{i // 2}" for i in range(n)], index=ids)
    split = pd.Series(np.where(np.arange(n) < 100, "calibration", "test"), index=ids)
    net_strength = 0.4 + 2.0 * y.values                               # network weakly informative
    he_strength = -3 + 6.0 * y.values                                 # histology strongly informative
    X = {"network": pd.DataFrame({"f": net_strength + rng.normal(0, 1, n)}, index=ids),
         "histology": pd.DataFrame({"slide_logit": he_strength + rng.normal(0, 1, n), "tumour_tile_share": 0.5,
                                    "subtype_logit": rng.normal(0, 1, n)}, index=ids)}

    class M:                                                           # stand-in network model: P = sigmoid(f - 1.4)
        def predict_proba(self, f):
            p = 1 / (1 + np.exp(-(f.values[:, 0] - 1.4)))
            return np.c_[1 - p, p]
    bundle = {"model": M(), "subtype": M(), "features": ["f"], "prevalence": 0.5}
    m = RealScoring(bundle).calibrate(X, y, split, groups=groups)
    assert m.fusion_mode.startswith("learned")
    assert m.weights["histology"] > m.weights["network"] > 0          # learns which stream to trust
    assert m.metrics["n_calibration"] < 100                           # conformal used the OTHER half only
    out = m.explain(X, "S150")
    assert set(out["p_lusc_sources"]) == {"proteomics", "H&E"} and 0 < out["p_lusc"] < 1
    fixed = RealScoring(bundle).calibrate(X, y, split)                 # no groups -> fixed naive-Bayes sum
    assert fixed.fusion_mode.startswith("fixed")
