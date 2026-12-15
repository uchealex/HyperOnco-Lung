"""PubMed literature evidence: name cleaning, kinase exclusions, tiers, cached counting (no network)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hyperonco.network.literature import CANCER_Q, LUNG_Q, PubMed, clean_name, phrase, term_evidence, tier  # noqa: E402


def test_clean_name():
    assert clean_name("L-(-)-Ornithine") == "ornithine"
    assert clean_name("Alpha-D-Glucose") == "glucose"
    assert clean_name("Datp") == "dATP"
    assert clean_name("Indole-3-Acetic Acid") == "Indole-3-Acetic Acid"


def test_phrase_excludes_kinase_senses():
    assert phrase("ornithine") == '"ornithine"[tiab]'
    q = phrase("tyrosine")
    assert q.startswith('("tyrosine"[tiab] NOT (') and '"tyrosine kinase"[tiab]' in q


def test_tier():
    assert tier({"n_total": 0}) == "no PubMed papers found for this term"
    assert tier({"n_total": 50, "n_lung": 0}) == "no lung cancer papers"
    assert tier({"n_total": 50, "n_lung": 3}) == "few lung cancer papers"
    assert tier({"n_total": 500, "n_lung": 40}) == "studied in lung cancer"
    assert tier({"n_total": 5000, "n_lung": 150}) == "well studied in lung cancer"


def test_term_evidence_from_cache(tmp_path):
    pm = PubMed(tmp_path / "c.json")
    t = '"sarcosine"[tiab]'
    pm.cache = {f"0|{t}": [2000, []], f"0|{t} AND {CANCER_Q}": [300, []], f"3|{t} AND {LUNG_Q}": [12, ["1", "2", "3"]],
                f"0|{t} AND {LUNG_Q} AND (plasma[tiab] OR serum[tiab] OR blood[tiab] OR circulating[tiab])": [2, []]}
    e = term_evidence(pm, "sarcosine")
    assert (e["n_total"], e["n_cancer"], e["n_lung"], e["n_lung_blood"]) == (2000, 300, 12, 2)
    assert e["top_lung_pmids"] == ["1", "2", "3"] and e["tier"] == "studied in lung cancer"
