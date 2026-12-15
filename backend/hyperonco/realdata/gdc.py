"""TCGA lung data from the NCI Genomic Data Commons (GDC) API: clinical data, slide images, pathology reports.

API docs: https://docs.gdc.cancer.gov/API/Users_Guide/  (open-access files need no token)

Slides for the tumour-vs-normal histology model:
  experimental_strategy "Tissue Slide" = frozen-section slides, available for BOTH
  "Primary Tumor" and "Solid Tissue Normal" samples. We train on these, so tumour and
  normal slides were prepared the same way. (Diagnostic FFPE slides exist only for tumours;
  mixing them with frozen normals would teach the model "FFPE vs frozen", not "tumour vs normal".)
Slides are large (typically 50 MB to 1 GB each): always check the size estimate first.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .http import download, session

GDC = "https://api.gdc.cancer.gov"
PROJECTS = ["TCGA-LUAD", "TCGA-LUSC"]


def _flt(*parts):
    return {"op": "and", "content": [{"op": "in", "content": {"field": f, "value": v if isinstance(v, list) else [v]}}
                                     for f, v in parts]}


def _query(endpoint: str, filters: dict, fields: list[str], sess=None, page: int = 1000, expand: str | None = None):
    sess = sess or session()
    hits, start = [], 0
    while True:
        params = {"filters": json.dumps(filters), "fields": ",".join(fields), "format": "JSON",
                  "size": page, "from": start}
        if expand:
            params["expand"] = expand
        r = sess.get(f"{GDC}/{endpoint}", params=params, timeout=120)
        r.raise_for_status()
        data = r.json()["data"]
        hits += data["hits"]
        total = data["pagination"]["total"]
        start += page
        if start >= total:
            return hits


def clinical(projects=PROJECTS, sess=None) -> pd.DataFrame:
    """One row per TCGA case: project, age, sex, smoking, primary diagnosis."""
    fields = ["submitter_id", "project.project_id", "demographic.gender", "demographic.age_at_index",
              "exposures.pack_years_smoked", "exposures.tobacco_smoking_status", "diagnoses.primary_diagnosis",
              "diagnoses.ajcc_pathologic_stage"]
    hits = _query("cases", _flt(("project.project_id", list(projects))), fields, sess=sess)
    rows = []
    for h in hits:
        demo = h.get("demographic") or {}
        exp = (h.get("exposures") or [{}])[0]
        dx = (h.get("diagnoses") or [{}])[0]
        rows.append({"patient_id": h["submitter_id"], "project": h["project"]["project_id"],
                     "age": demo.get("age_at_index"), "sex": {"male": "M", "female": "F"}.get(str(demo.get("gender")).lower()),
                     "pack_years": exp.get("pack_years_smoked"), "smoking": exp.get("tobacco_smoking_status"),
                     "primary_diagnosis": dx.get("primary_diagnosis"), "stage": dx.get("ajcc_pathologic_stage")})
    return pd.DataFrame(rows).set_index("patient_id")


def slide_manifest(projects=PROJECTS, strategy: str = "Tissue Slide", sess=None) -> pd.DataFrame:
    """All open-access SVS slides of the given kind, with sample type (tumour / normal) and size."""
    flt = _flt(("cases.project.project_id", list(projects)), ("data_format", "SVS"),
               ("experimental_strategy", strategy), ("access", "open"))
    fields = ["file_id", "file_name", "file_size", "md5sum", "cases.submitter_id", "cases.project.project_id",
              "cases.samples.sample_type", "cases.samples.submitter_id"]
    hits = _query("files", flt, fields, sess=sess)
    rows = []
    for h in hits:
        case = (h.get("cases") or [{}])[0]
        st = [s.get("sample_type") for s in case.get("samples") or []]
        rows.append({"file_id": h["file_id"], "file_name": h["file_name"], "size_mb": h["file_size"] / 1e6,
                     "md5": h.get("md5sum"), "patient_id": case.get("submitter_id"),
                     "project": (case.get("project") or {}).get("project_id"), "sample_type": st[0] if st else None})
    df = pd.DataFrame(rows)
    df["tissue"] = df.sample_type.map(lambda s: "tumour" if s == "Primary Tumor" else ("normal" if s == "Solid Tissue Normal" else "other"))
    return df[df.tissue != "other"].reset_index(drop=True)


def choose_slides(manifest: pd.DataFrame, per_class: int = 40, max_mb: float = 600, seed: int = 0) -> pd.DataFrame:
    """Balanced subset: per_class tumour + per_class normal slides, at most one per patient and class,
    skipping very large files, spread over LUAD and LUSC."""
    rng = np.random.default_rng(seed)
    m = manifest[manifest.size_mb <= max_mb].copy()
    m = m.sample(frac=1, random_state=int(rng.integers(1 << 31))).drop_duplicates(["patient_id", "tissue"])
    picks = []
    for tissue in ("tumour", "normal"):
        g = m[m.tissue == tissue]
        per_proj = [g[g.project == p].head(per_class // 2 + per_class % 2) for p in sorted(g.project.unique())]
        picks.append(pd.concat(per_proj).head(per_class))
    return pd.concat(picks).reset_index(drop=True)


def download_slides(selection: pd.DataFrame, out_dir: Path, sess=None) -> list[Path]:
    """Download the selected slides. A file that still fails after retries is skipped and reported;
    run the cell again to resume it (finished files are skipped automatically)."""
    sess = sess or session()
    paths, failed = [], []
    for i, row in enumerate(selection.itertuples(), 1):
        print(f"[{i}/{len(selection)}] {row.file_name} ({row.size_mb:,.0f} MB, {row.tissue})")
        try:
            paths.append(download(f"{GDC}/data/{row.file_id}", Path(out_dir) / row.file_name,
                                  expected_md5=row.md5, sess=sess))
        except IOError as e:
            print(f"  ✗ skipped for now: {e}")
            failed.append(row.file_name)
    print(f"\nfinished: {len(paths)} of {len(selection)} slides on disk" +
          (f"; {len(failed)} failed, run this cell again to resume them" if failed else ""))
    return paths


def report_manifest(projects=PROJECTS, sess=None) -> pd.DataFrame:
    """Open-access pathology report PDFs (one per case, mostly)."""
    flt = _flt(("cases.project.project_id", list(projects)), ("data_type", "Pathology Report"), ("access", "open"))
    hits = _query("files", flt, ["file_id", "file_name", "file_size", "md5sum", "cases.submitter_id"], sess=sess)
    return pd.DataFrame([{"file_id": h["file_id"], "file_name": h["file_name"], "size_mb": h["file_size"] / 1e6,
                          "md5": h.get("md5sum"), "patient_id": (h.get("cases") or [{}])[0].get("submitter_id")}
                         for h in hits])


def download_reports(manifest: pd.DataFrame, out_dir: Path, sess=None) -> list[Path]:
    sess = sess or session()
    return [download(f"{GDC}/data/{r.file_id}", Path(out_dir) / r.file_name, expected_md5=r.md5, sess=sess, quiet=True)
            for r in manifest.itertuples()]
