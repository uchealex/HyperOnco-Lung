"""CPTAC lung proteomics (LUAD + LSCC) via the `cptac` Python package (Payne lab).

`pip install cptac`. The first call downloads the data files (a few hundred MB) from the
CPTAC data release; later calls use the local cache.

What we keep:
  proteomics  samples x gene symbols, log2 ratio to the TMT reference channel ('umich' source,
              the harmonised CPTAC pipeline). Tumour samples are named by patient
              (e.g. C3L-00001); normal adjacent tissue (NAT) ends in '.N'.
  samples     sample_id, patient_id, cohort (LUAD/LSCC), tissue (tumour/normal), label (1/0)
  clinical    patient-level age, sex, smoking (whatever the clinical table provides)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

NORMAL_SUFFIXES = (".N", ".C")


def _gene_level(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse cptac's (Name, Database_ID) column MultiIndex to gene symbols (mean of isoforms)."""
    if isinstance(df.columns, pd.MultiIndex):
        names = df.columns.get_level_values("Name") if "Name" in df.columns.names else df.columns.get_level_values(0)
        df = df.copy()
        df.columns = names
    df = df.loc[:, df.columns.notna()]
    df.columns = df.columns.astype(str)
    return df.T.groupby(level=0).mean().T


def _pick(cols, patterns):
    for p in patterns:
        for c in cols:
            if re.fullmatch(p, str(c), flags=re.I):
                return c
    for p in patterns:
        for c in cols:
            if re.search(p, str(c), flags=re.I):
                return c
    return None


def tidy_clinical(clin: pd.DataFrame) -> pd.DataFrame:
    """Pick age, sex and smoking columns from a CPTAC clinical table, whatever their exact names."""
    cols = list(clin.columns)
    out = pd.DataFrame(index=clin.index.astype(str).str.replace(r"\.(N|C)$", "", regex=True))
    age = _pick(cols, [r"age", r"age_at_diagnosis", r"age.*"])
    sex = _pick(cols, [r"sex", r"gender"])
    smoke = _pick(cols, [r"tobacco_smoking_history", r"smok.*", r"tobacco.*"])
    pack = _pick(cols, [r"number_of_pack_years_smoked", r"pack.?years.*", r".*pack.*year.*"])
    out["age"] = pd.to_numeric(clin[age].values, errors="coerce") if age else np.nan
    if sex:
        s = clin[sex].astype(str).str.lower().str[0].map({"m": "M", "f": "F"})
        out["sex"] = s.values
    else:
        out["sex"] = np.nan
    out["smoking"] = clin[smoke].astype(str).values if smoke else np.nan
    out["pack_years"] = pd.to_numeric(clin[pack].values, errors="coerce") if pack else np.nan
    out = out[~out.index.duplicated()]
    out.attrs["source_columns"] = {"age": age, "sex": sex, "smoking": smoke, "pack_years": pack}
    return out


def load_cptac_lung(out_dir: Path, source: str = "umich", cptac_module=None, quiet: bool = False) -> dict:
    """Download (first time) and tidy CPTAC-LUAD and CPTAC-LSCC proteomics + clinical. Saves to out_dir."""
    if cptac_module is None:
        import cptac as cptac_module
    out_dir = Path(out_dir)
    prot, samples, clin = [], [], []
    for cohort, cls in (("LUAD", "Luad"), ("LSCC", "Lscc")):
        if not quiet:
            print(f"CPTAC {cohort}: loading proteomics ({source}) …")
        ds = getattr(cptac_module, cls)()
        p = _gene_level(ds.get_proteomics(source=source))
        p.index = p.index.astype(str)
        tissue = np.where(p.index.str.endswith(NORMAL_SUFFIXES), "normal", "tumour")
        samples.append(pd.DataFrame({"sample_id": [f"{cohort}:{i}" for i in p.index],
                                     "patient_id": [f"{cohort}:{re.sub(r'[.](N|C)$', '', i)}" for i in p.index],
                                     "cohort": cohort, "tissue": tissue, "label": (tissue == "tumour").astype(int)}))
        p.index = [f"{cohort}:{i}" for i in p.index]
        prot.append(p)
        try:
            c = tidy_clinical(ds.get_clinical(source="mssm"))
        except Exception as e:  # noqa: BLE001  (clinical is optional)
            if not quiet:
                print(f"  clinical table not available ({e}); continuing without it")
            c = pd.DataFrame(columns=["age", "sex", "smoking", "pack_years"])
        c.index = [f"{cohort}:{i}" for i in c.index]
        clin.append(c)
        if not quiet:
            print(f"  {p.shape[0]} samples ({(tissue == 'tumour').sum()} tumour, {(tissue == 'normal').sum()} normal) × {p.shape[1]:,} proteins")
    proteomics = pd.concat(prot)               # union of genes; a gene missing in one cohort is NaN there
    samples = pd.concat(samples, ignore_index=True).set_index("sample_id")
    clinical = pd.concat(clin)
    out_dir.mkdir(parents=True, exist_ok=True)
    proteomics.astype("float32").to_pickle(out_dir / "proteomics_gene_log2.pkl")
    samples.to_csv(out_dir / "samples.csv")
    clinical.to_csv(out_dir / "clinical.csv")
    return {"proteomics": proteomics, "samples": samples, "clinical": clinical}


def load_saved(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    return {"proteomics": pd.read_pickle(out_dir / "proteomics_gene_log2.pkl").astype(float),
            "samples": pd.read_csv(out_dir / "samples.csv", index_col=0),
            "clinical": pd.read_csv(out_dir / "clinical.csv", index_col=0)}


def patient_split(samples: pd.DataFrame, frac=(0.6, 0.2, 0.2), seed: int = 0) -> pd.Series:
    """Train / calibration / test split BY PATIENT, stratified by cohort.

    A patient's tumour and normal samples always land in the same split; otherwise the model
    could recognise the patient rather than the tissue (patient-level leakage).
    """
    rng = np.random.default_rng(seed)
    split = {}
    for _, g in samples.groupby("cohort"):
        pts = np.array(sorted(g.patient_id.unique()))
        rng.shuffle(pts)
        n1, n2 = int(frac[0] * len(pts)), int((frac[0] + frac[1]) * len(pts))
        for i, p in enumerate(pts):
            split[p] = "train" if i < n1 else ("calibration" if i < n2 else "test")
    return samples.patient_id.map(split).rename("split")
