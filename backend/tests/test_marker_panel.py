"""Cohort marker panel: selects separating, consistent nodes on train only and reports held-out AUROC."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyperonco.network.marker_panel import learn_marker_panel, shifted  # noqa: E402


def _cohort(seed=0, n_pat=60):
    rng = np.random.default_rng(seed)
    rows, ids = [], []
    for i in range(n_pat):
        split = ["train", "train", "calibration", "test"][i % 4]
        for label in (0, 1):
            ids.append(f"P{i}{'' if label else '.N'}")
            rows.append({"patient_id": f"P{i}", "label": label, "split": split})
    s = pd.DataFrame(rows, index=ids)
    y = s.label.values
    act = pd.DataFrame(rng.normal(size=(len(s), 6)), index=ids, columns=[f"n{j}" for j in range(6)])
    act["n0"] += 3 * y                       # strong, consistent up marker
    act["n1"] = act["n0"] + rng.normal(scale=0.05, size=len(s))   # near-copy of n0 -> collapsed
    act["n2"] -= 3 * y                       # strong down marker
    act["n3"] += 0.3 * y                     # weak: fails separation
    cov = pd.DataFrame(1.0, index=ids, columns=act.columns)
    cov["n5"] = 0.1                          # poorly covered: excluded
    return act, cov, s


def test_panel_selects_strong_consistent_markers_and_collapses_copies():
    act, cov, s = _cohort()
    panel, info = learn_marker_panel(act, cov, s, {"n_boot": 50})
    assert set(panel.index) == {"n0", "n2"} or set(panel.index) == {"n1", "n2"}
    assert panel.loc[panel.index.difference(["n2"])[0], "represents"] == 2
    assert panel.loc["n2", "direction"] == "down"
    assert (panel.test_auroc > 0.9).all() and info["steps"]["coverage"] == 5


def test_panel_ignores_held_out_labels():
    act, cov, s = _cohort()
    p1, _ = learn_marker_panel(act, cov, s, {"n_boot": 50})
    s2 = s.copy()
    held = s2.split != "train"
    s2.loc[held, "label"] = 1 - s2.loc[held, "label"]          # scramble held-out labels
    p2, _ = learn_marker_panel(act, cov, s2, {"n_boot": 50})
    assert list(p1.index) == list(p2.index)
    assert (p2.test_auroc < 0.1).all()                          # ...which only the held-out check sees


def test_shifted_is_positive_beyond_normal_band():
    act, cov, s = _cohort()
    panel, _ = learn_marker_panel(act, cov, s, {"n_boot": 50})
    tum = act.loc[s.index[(s.label == 1) & (s.split == "test")][0]]
    nor = act.loc[s.index[(s.label == 0) & (s.split == "test")][0]]
    assert (shifted(panel, tum) > 0).sum() >= (shifted(panel, nor) > 0).sum()
