"""Risk-factor extraction from notes with the local LLM, cross-checked against the rules.

The LLM reads the already-redacted note (leakage guard first, always) and returns JSON with
the same fields as the rule-based extractor. For every field we keep:
    value         the final value (LLM if valid, otherwise rule)
    llm, rule     both raw answers
    agree         whether they match; disagreements are shown to the clinician
"""
from __future__ import annotations

from .notes import extract as rule_extract

FIELDS = {
    "pack_years": "number of pack-years smoked (0 for never smokers, null if not stated)",
    "nodule_mm": "largest nodule or mass diameter in millimetres (convert cm to mm), null if not stated",
    "spiculated": "1 if the nodule/mass is described as spiculated, 0 if described otherwise, null if not stated",
    "haemoptysis": "1 if haemoptysis / coughing blood is reported, else 0",
    "weight_loss": "1 if unintentional weight loss is reported, else 0",
    "cough": "1 if cough is reported, else 0",
    "dyspnoea": "1 if dyspnoea / shortness of breath is reported, else 0",
    "chest_pain": "1 if chest pain is reported, else 0",
    "copd": "1 if COPD or emphysema is mentioned, else 0",
}

SYSTEM = ("You extract clinical risk factors from a doctor's note. Answer ONLY with a JSON object with exactly these keys:\n"
          + "\n".join(f'- "{k}": {v}' for k, v in FIELDS.items())
          + "\nUse only information stated in the note. Do not guess.")


def _clean(k, v):
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if k in ("pack_years", "nodule_mm"):
        return x if 0 <= x <= 300 else None
    return int(x >= 0.5)


def llm_extract(text: str, client) -> dict:
    """Returns {"features": {...final...}, "detail": {field: {llm, rule, agree}}, "method": "llm"|"rules", "error": ...}."""
    rule = rule_extract(text)
    try:
        raw = client.json_chat(SYSTEM, f"Note:\n{text}")
        llm = {k: _clean(k, raw.get(k)) for k in FIELDS}
        method, err = "llm", None
    except Exception as e:  # noqa: BLE001
        llm, method, err = {k: None for k in FIELDS}, "rules", f"LLM unavailable ({e.__class__.__name__}); rules used"
    final, detail = {}, {}
    for k in FIELDS:
        r, l = rule.get(k), llm.get(k)
        val = l if l is not None else r
        agree = (r is None and l is None) or (r is not None and l is not None and abs(float(r) - float(l)) < 1e-6)
        final[k], detail[k] = val, {"llm": l, "rule": r, "agree": bool(agree)}
    final["smoker_ever"] = None if final["pack_years"] is None else int(final["pack_years"] > 0)
    return {"features": final, "detail": detail, "method": method, "error": err}
