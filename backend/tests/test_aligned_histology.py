"""Patient-aligned CPTAC histology: slide<->sample matching, download completeness, learned fusion, subtype votes."""
import inspect

import numpy as np
import pandas as pd
import pytest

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


def test_encode_slide_rejects_cache_from_a_different_encoder(tmp_path):
    """A cached .npz written by another encoder must not be served to a model of a different width.

    Regression: installing the Phikon models (768-d) left ResNet50 intake caches (2048-d) on disk;
    encode_slide returned them unchanged and ABMIL failed inside LayerNorm with a 500.
    """
    import numpy as np

    from hyperonco.histology.encoder import encode_slide

    out = tmp_path / "NEW-001.npz"
    np.savez_compressed(out, features=np.zeros((5, 2048), dtype=np.float16),
                        coords=np.zeros((5, 2)), grid=np.zeros((5, 2), dtype=int), meta=np.zeros(3))

    # matching width: served from cache, slide never opened (path does not exist, so opening would raise)
    assert encode_slide("missing.svs", None, None, out, expect_dim=2048, quiet=True) == out

    # mismatched width: must NOT return the stale cache. It falls through to re-encoding, which here
    # fails on the missing slide file - any failure is correct; silently serving 2048-d features is not.
    with pytest.raises(Exception):
        encode_slide("missing.svs", None, None, out, expect_dim=768, quiet=True)


def test_encode_slide_without_expect_dim_keeps_old_behaviour(tmp_path):
    """Callers that pass no expect_dim still get the plain 'cache exists -> reuse' shortcut."""
    import numpy as np

    from hyperonco.histology.encoder import encode_slide

    out = tmp_path / "s.npz"
    np.savez_compressed(out, features=np.zeros((3, 768), dtype=np.float16),
                        coords=np.zeros((3, 2)), grid=np.zeros((3, 2), dtype=int), meta=np.zeros(3))
    assert encode_slide("missing.svs", None, None, out, quiet=True) == out


def test_tile_cap_is_shared_by_intake_and_the_batch_encoder():
    """One definition of the cap: the models were trained on bags this size, so intake must match."""
    from hyperonco.histology.tiling import MAX_TILES, tissue_grid

    assert MAX_TILES == 300
    assert inspect.signature(tissue_grid).parameters["max_tiles"].default == MAX_TILES


def test_progress_reports_counts_and_an_estimate():
    from hyperonco import progress

    assert progress.snapshot() == {"active": False}
    progress.start("encoding tiles", 300)
    progress.update(60)
    s = progress.snapshot()
    assert s["active"] and s["done"] == 60 and s["total"] == 300 and s["percent"] == 20.0
    assert s["eta_s"] is not None and s["eta_s"] >= 0          # 20% done -> an estimate exists
    progress.finish()
    assert progress.snapshot() == {"active": False}


def test_progress_eta_is_absent_before_the_first_batch():
    """Dividing by done == 0 would raise; the UI shows elapsed-only until the first batch lands."""
    from hyperonco import progress

    progress.start("finding tissue on the slide", 1)
    assert progress.snapshot()["eta_s"] is None
    progress.finish()


def test_progress_eta_uses_the_whole_encoding_time(monkeypatch):
    """The ETA must be measured from the START of encoding, not from the first completed batch.

    Regression: progress.start() fired on the first on_batch call, after that batch had already run,
    so elapsed was ~0 with 64 tiles done and the estimate came out ~5x too optimistic.
    """
    import time

    from hyperonco import progress

    progress.start("encoding tiles", 300)        # as encode_slide now does, before batch 1
    time.sleep(0.2)
    progress.update(64)
    s = progress.snapshot()
    rate = s["done"] / s["elapsed_s"]
    assert rate < 500, "elapsed must cover the time the batch actually took"
    assert s["eta_s"] > s["elapsed_s"], "236 tiles left should take longer than the 64 already done"
    progress.finish()
