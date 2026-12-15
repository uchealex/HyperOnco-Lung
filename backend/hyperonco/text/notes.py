"""Doctor's notes: leakage guard + risk-factor extraction.

Two steps, in this order:
1. redact()  removes statements that reveal the diagnosis (biopsy result, histological
             subtype, staging). Pathology reports and later notes contain the answer;
             letting the model read it would make the score look far better than it is.
2. extract() turns the remaining text into features.

This rule-based extractor is the offline fallback. In milestone 4 a local LLM does the
extraction with the same output schema, and the rules stay as a cross-check.
"""
from __future__ import annotations

import re

DIAGNOSIS_TERMS = [
    r"adeno\s*carcinoma", r"squamous[\s-]+cell\s+carcinoma", r"carcinoma", r"malignan\w*",
    r"\bnsclc\b", r"\bsclc\b", r"small[\s-]+cell", r"metasta\w*", r"\bT[0-4][a-c]?N[0-3]M[01][a-c]?\b",
    r"stage\s+(?:[IV]+[ABC]?|[1-4])\b", r"\bLUAD\b", r"\bLUSC\b", r"neoplasm", r"tumou?r\s+confirmed",
]
_diag = re.compile("|".join(DIAGNOSIS_TERMS), re.I)

SYMPTOM_PATTERNS = {
    "cough": r"\bcough",
    "haemoptysis": r"ha?emoptysis|coughing (?:up )?blood",
    "weight_loss": r"weight loss|lost weight",
    "dyspnoea": r"dyspn(?:o)?ea|short(?:ness)? of breath",
    "chest_pain": r"chest pain",
}


def redact(text: str) -> tuple[str, list[str]]:
    """Drop every sentence containing a diagnosis term. Returns (clean_text, removed_sentences)."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    keep, removed = [], []
    for s in sentences:
        (removed if _diag.search(s) else keep).append(s)
    return " ".join(keep), removed


def extract(text: str) -> dict:
    """Structured risk factors from (already redacted) text. Missing values are None."""
    t = text.lower()
    out: dict = {}
    m = re.search(r"(\d+(?:\.\d+)?)\s*pack[\s-]*years?", t)
    out["pack_years"] = float(m.group(1)) if m else (0.0 if "never smoker" in t else None)
    out["smoker_ever"] = None if out["pack_years"] is None else int(out["pack_years"] > 0)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mm|cm)\s+[\w-]*\s*(?:nodule|mass|lesion|opacity)", t)
    out["nodule_mm"] = (float(m.group(1)) * (10 if m.group(2) == "cm" else 1)) if m else None
    out["spiculated"] = int(bool(re.search(r"spiculat", t))) if out["nodule_mm"] is not None else None
    for k, p in SYMPTOM_PATTERNS.items():
        out[k] = int(bool(re.search(p, t)))
    out["copd"] = int("copd" in t or "emphysema" in t)
    return out


def evidence_spans(text: str) -> list[tuple[int, int, str]]:
    """Character spans (start, end, label) for highlighting extracted facts in the UI."""
    spans = []
    pats = {"smoking": r"\d+\s*pack[\s-]*years?|never smoker", "nodule": r"\d+\s*(?:mm|cm)\s+[\w-]*\s*nodule",
            "spiculated": r"spiculated", **SYMPTOM_PATTERNS, "copd": r"copd|emphysema"}
    for label, p in pats.items():
        for m in re.finditer(p, text, re.I):
            spans.append((m.start(), m.end(), label))
    return sorted(spans)
