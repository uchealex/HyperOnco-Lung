"""Pathology report text for TCGA patients (context for clinicians + the assistant; NOT scored).

Two sources:
  1. GDC pathology report PDFs (gdc.report_manifest / download_reports). Many are scans
     without a text layer; those yield little or no text here (no OCR is attempted).
  2. TCGA-Reports (Kefeli et al., 2024): OCR-processed text of ~9,500 TCGA pathology reports,
     released as a CSV (see the paper / its GitHub repository for the current download link).
     If you download it, point load_tcga_reports_csv() at the file.
Output: data/real/gdc/reports_text.csv with columns patient_id, text.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

TCGA_ID = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")


def pdf_texts(manifest: pd.DataFrame, report_dir: Path, min_chars: int = 200) -> pd.DataFrame:
    from pypdf import PdfReader
    rows = []
    for r in manifest.itertuples():
        p = Path(report_dir) / r.file_name
        if not p.exists():
            continue
        try:
            text = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
        except Exception:  # noqa: BLE001
            text = ""
        text = re.sub(r"[ \t]+", " ", text).strip()
        rows.append({"patient_id": r.patient_id, "text": text if len(text) >= min_chars else None,
                     "chars": len(text), "file": r.file_name})
    df = pd.DataFrame(rows)
    return df


def load_tcga_reports_csv(path: Path) -> pd.DataFrame:
    """Read the TCGA-Reports CSV whatever its exact column names (an ID/filename column + a text column)."""
    df = pd.read_csv(path)
    text_col = next(c for c in df.columns if "text" in c.lower())
    id_col = next(c for c in df.columns if c != text_col and df[c].astype(str).str.contains("TCGA-").any())
    df["patient_id"] = df[id_col].astype(str).str.extract(f"({TCGA_ID.pattern})", expand=False)
    return df.dropna(subset=["patient_id"]).rename(columns={text_col: "text"})[["patient_id", "text"]]


def save_reports(df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    df = df.dropna(subset=["text"]).drop_duplicates("patient_id").set_index("patient_id")[["text"]]
    df.to_csv(out_csv)
    return df
