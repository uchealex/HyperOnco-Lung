from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hyperonco.network.loader import NetworkTables
from hyperonco.network.propagation import PropagationKernel
from hyperonco.text.notes import extract, redact

ROOT = Path(__file__).resolve().parents[2]


def test_propagation_matches_hand_calculation():
    d = pd.DataFrame([[1.0, 2.0, 5.0], [3.0, 3.0, 3.0]], index=["SLM:1", "SLM:2"], columns=["P1", "P2", "P3"])
    k = PropagationKernel.build(NetworkTables({("lipid", "protein"): d}), k=2, tau=1.0)
    z = pd.DataFrame([[1.0, -1.0, 9.0]], index=["pt"], columns=["P1", "P2", "P3"])
    act, cov = k.propagate(z)
    w = np.array([1.0, np.exp(-1.0)])
    assert act.loc["pt", "SLM:1"] == pytest.approx((w[0] * 1 + w[1] * -1) / w.sum())   # P3 is not among the 2 nearest
    assert act.loc["pt", "SLM:2"] == pytest.approx(0.0)                                   # ties: P1, P2 equal weight
    z.loc["pt", "P2"] = np.nan                                                            # missing protein is skipped
    act, cov = k.propagate(z)
    assert act.loc["pt", "SLM:1"] == pytest.approx(1.0) and cov.loc["pt", "SLM:1"] == pytest.approx(1 / w.sum())


def test_leakage_guard_and_extraction():
    note = "Never smoker. CT: 18 mm spiculated nodule. Biopsy confirms adenocarcinoma. Stage IIB disease. Cough."
    clean, removed = redact(note)
    assert "adenocarcinoma" not in clean.lower() and "stage" not in clean.lower() and len(removed) == 2
    f = extract(clean)
    assert f["pack_years"] == 0 and f["nodule_mm"] == 18 and f["spiculated"] == 1 and f["cough"] == 1
    assert extract("2.4 cm mass in the right upper lobe")["nodule_mm"] == 24


@pytest.fixture(scope="module")
def state():
    if not (ROOT / "data/network/model/network_meta.json").exists():
        pytest.skip("run notebook 01 or scripts/fit_network.py first")
    from hyperonco.preview.state import build_state
    return build_state(ROOT)


def test_fusion_contributions_add_up(state):
    from scipy.special import expit
    pid = state.cohort.clinical.index[0]
    r = state.results[pid]
    logit = r["baseline_logit"] + sum(r["contributions"].values())
    assert expit(logit) == pytest.approx(r["probability"], rel=1e-6)
    assert r["score"] == round(100 * r["probability"])
    assert state.model.metrics["test_auroc_fused"] >= max(
        v for k, v in state.model.metrics.items() if k.startswith("test_auroc_") and k != "test_auroc_fused") - 0.02


def test_api_and_assistant(state):
    from fastapi.testclient import TestClient
    from hyperonco.preview.server import create_app
    c = TestClient(create_app(state))
    for path in ["/", "/api/overview", "/api/patients", "/api/network", "/api/monitoring"]:
        assert c.get(path).status_code == 200
    pid = c.get("/api/patients").json()[0]["id"]
    assert c.get(f"/api/patient/{pid}").status_code == 200
    assert c.get("/api/patient/NOPE").status_code == 404
    a = c.post("/api/chat", json={"question": "Should we operate?", "patient_id": pid}).json()
    assert a["intent"] == "treatment" and "can't recommend treatment" in a["answer"]
    a = c.post("/api/chat", json={"question": "Which proteins drive it?", "patient_id": pid}).json()
    assert [t["tool"] for t in a["trace"]][:2] == ["get_score", "get_network_drivers"]
    assert c.get("/api/monitoring").json()["audit"][0]["question"] == "Which proteins drive it?"


def test_intake_scores_new_patient_and_validates(state):
    from fastapi.testclient import TestClient
    from hyperonco.preview.server import create_app
    c = TestClient(create_app(state))
    ex = c.get("/api/example", params={"kind": "tumour"}).json()
    r = c.post("/api/intake", json=ex)
    assert r.status_code == 200
    pid = r.json()["patient_id"]
    p = c.get(f"/api/patient/{pid}").json()
    assert p["summary"]["new"] and set(p["result"]["streams_used"]) == {"network", "histology", "notes", "clinical"}
    assert p["note"]["removed"] or "carcinoma" not in p["note"]["original"].lower()   # leakage guard ran
    # note-only patient: score uses just the streams provided
    r = c.post("/api/intake", json={"age": 60, "sex": "M", "note": "Never smoker. CT: 6 mm smooth nodule."})
    assert c.get(f"/api/patient/{r.json()['patient_id']}").json()["result"]["streams_used"] == ["notes", "clinical"]
    # bad inputs give readable 422 errors
    assert c.post("/api/intake", json={"age": 60, "sex": "M", "proteomics_csv": "protein,log2\nFOO,1\nBAR,2"}).status_code == 422
    assert c.post("/api/intake", json={"age": 60, "sex": "X"}).status_code == 422
    assert c.post("/api/intake", json={"age": 60, "sex": "M", "patient_id": pid}).status_code == 422
    # confirmed diagnosis flows to monitoring
    c.post(f"/api/patient/{pid}/outcome", json={"outcome": "tumour"})
    assert c.get("/api/monitoring").json()["confirmed"][0]["patient_id"] == pid


def test_index_is_revalidated_so_ui_changes_are_not_hidden_by_the_browser_cache(state):
    """The UI is one HTML file. Without Cache-Control the browser applies heuristic freshness and keeps
    serving a stale copy after the app restarts, hiding every UI change until a hard reload."""
    from fastapi.testclient import TestClient
    from hyperonco.preview.server import create_app
    c = TestClient(create_app(state))
    r = c.get("/")
    assert r.status_code == 200
    assert "no-cache" in r.headers.get("cache-control", "")


def test_intake_page_separates_scored_from_recorded_only():
    """Age/sex and the note are recorded, not scored (scoring.py not_scored). The form must not
    present them as evidence: one row of ticks read as if all four streams fed the score."""
    from pathlib import Path

    import hyperonco.preview.server as srv

    html = (Path(srv.__file__).parent / "static" / "index.html").read_text()
    assert "Scored:" in html and "Recorded only:" in html
    assert "each extra source adds evidence" not in html        # contradicted the split
    assert "Evidence for this score:" not in html               # the old, misleading label


def test_clopper_pearson_and_rule_of_three():
    """The bounds must stay valid at k = 0, where the normal approximation collapses to [0, 0]."""
    from hyperonco.scoring.reliability import clopper_pearson, rule_of_three

    lo, hi = clopper_pearson(0, 88)
    assert lo == 0.0 and 0.03 < hi < 0.05          # 0/88 still allows ~3-4% error
    lo, hi = clopper_pearson(1, 88)
    assert lo < 0.011 < hi and 0.05 < hi < 0.07    # the observed 1/88 sits inside its own interval
    assert abs(rule_of_three(88) - 3 / 88) < 0.005
    assert rule_of_three(0) == 1.0                 # no data bounds nothing


def test_decision_quality_reports_margin_sign_and_errors():
    """A negative margin means the classes overlap, which is what any error at the cut implies."""
    import numpy as np

    from hyperonco.scoring.reliability import decision_quality

    y = np.array([0, 0, 1, 1])
    clean = decision_quality(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert clean["errors"] == 0 and clean["margin"] > 0
    overlap = decision_quality(y, np.array([0.1, 0.7, 0.4, 0.9]))      # one of each on the wrong side
    assert overlap["errors"] == 2 and overlap["margin"] < 0
    assert decision_quality(np.array([1, 1]), np.array([0.9, 0.8])) is None    # one class: no AUROC sense
    missing = decision_quality(y, np.array([0.1, np.nan, 0.8, 0.9]))
    assert missing["n"] == 3                                            # patients without the stream drop out


def test_monitoring_api_exposes_bounds_and_margins(state):
    from fastapi.testclient import TestClient
    from hyperonco.preview.server import create_app
    d = TestClient(create_app(state)).get("/api/monitoring").json()
    r = d["reliability"]["fused"]
    assert r["ci_low"] <= r["error_rate"] <= r["ci_high"]
    assert r["n"] == d["n_test"] and "margin" in r and "zero_error_bound" in r
