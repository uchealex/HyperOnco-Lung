"""Readable names for network nodes and biological labels for the angular modules M1..Mk.

Names
  metabolites  PubChem title (PUG REST), e.g. pubchem:668 -> "Dihydroxyacetone Phosphate"
  lipids       SwissLipids name + abbreviation + class (REST API), e.g. SLM:000000661 -> "PE(16:0/16:1(9Z))",
               plus a readable lipid class (phosphatidylethanolamine, ceramide, fatty acid, ...)
  proteins     gene symbol from the UniProt mapping already used for CPTAC (data/real/uniprot/mapping.csv)
Downloads are cached in data/network/annotation/, so this runs online once and offline afterwards.

Module labels (enrichment, not hand-picked)
  proteins     hypergeometric test of each module's proteins against Reactome pathways (all levels),
               background = network proteins with any Reactome annotation; Benjamini-Hochberg FDR.
               Label = the most enriched specific pathways (15-500 proteins) with FDR < 0.05, and the
               Reactome top-level area they belong to.
  lipids       the same test for readable lipid classes among the module's lipids.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/Title/JSON"
SWISSLIPIDS = "https://www.swisslipids.org/api/index.php/entity/{}"
UA = {"User-Agent": "HyperOnco-annotation/1.0 (research prototype)"}


# ---------------------------------------------------------------------------------------------- downloads
def fetch_pubchem_titles(ids: list[str], cache: Path, sess=None) -> pd.Series:
    """pubchem:<CID> -> title. Cached in cache (CSV: id,name)."""
    import requests
    sess = sess or requests.Session()
    have = pd.read_csv(cache, dtype=str).set_index("id").name if Path(cache).exists() else pd.Series(dtype=str)
    todo = [i for i in ids if i not in have.index]
    rows = {}
    for s in range(0, len(todo), 150):
        chunk = todo[s:s + 150]
        cids = [i.split(":", 1)[1] for i in chunk]
        r = sess.post(PUBCHEM, data={"cid": ",".join(cids)}, headers=UA, timeout=60)
        r.raise_for_status()
        for p in r.json().get("PropertyTable", {}).get("Properties", []):
            rows[f"pubchem:{p['CID']}"] = p.get("Title")
        time.sleep(0.3)                                   # PubChem asks for <= 5 requests/s
    out = pd.concat([have, pd.Series(rows, dtype=str)])
    out.index.name = "id"
    out.rename("name").reset_index().to_csv(cache, index=False)
    return out


def _parse_swisslipid(d: dict) -> dict:
    syn = d.get("synonyms") or []
    abbr = next((s["name"] for s in syn if s.get("type") == "abbreviation"), None)
    cls = None
    for p in ((d.get("classification") or {}).get("parents") or {}).values():
        if isinstance(p, dict) and p.get("parent_type") == "has_class":
            cls = p.get("entity_name")
            break
    level = ((d.get("classification") or {}).get("level_name") or "").split(":")[0]
    return {"id": d.get("entity_id"), "name": d.get("entity_name"), "abbreviation": abbr, "swisslipids_class": cls,
            "level": level}


def fetch_swisslipids(ids: list[str], cache: Path, workers: int = 4, sess=None) -> pd.DataFrame:
    """SLM ids -> name, abbreviation, SwissLipids class, level. Cached as JSON lines (one lipid per line)."""
    import requests
    cache = Path(cache)
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    todo = [i for i in ids if i not in done]
    sess = sess or requests.Session()

    def get(i):
        for attempt in range(4):
            try:
                r = sess.get(SWISSLIPIDS.format(i), headers=UA, timeout=60)
                if r.status_code == 200:
                    return _parse_swisslipid(r.json()) | {"id": i}
                if r.status_code == 404:
                    return {"id": i, "name": None, "abbreviation": None, "swisslipids_class": None, "level": None}
            except Exception:  # noqa: BLE001  (network hiccup: retry)
                pass
            time.sleep(2 ** attempt)
        return None

    with ThreadPoolExecutor(workers) as ex, cache.open("a") as fh:
        for i, rec in enumerate(ex.map(get, todo), 1):
            if rec:
                done[rec["id"]] = rec
                fh.write(json.dumps(rec) + "\n")
            if i % 100 == 0:
                print(f"  SwissLipids {i}/{len(todo)}", flush=True)
    return pd.DataFrame([done[i] for i in ids if i in done]).set_index("id")


# ---------------------------------------------------------------------------------------------- lipid classes
_ABBR = [  # abbreviation prefix -> readable class (order matters: lyso before diacyl)
    (r"^LPC", "lysophosphatidylcholine"), (r"^LPE", "lysophosphatidylethanolamine"),
    (r"^LPS", "lysophosphatidylserine"), (r"^LPI", "lysophosphatidylinositol"), (r"^LPA", "lysophosphatidic acid"),
    (r"^LPG", "lysophosphatidylglycerol"), (r"^PC", "phosphatidylcholine"), (r"^PE", "phosphatidylethanolamine"),
    (r"^PS", "phosphatidylserine"), (r"^PIP", "phosphoinositide"), (r"^PI", "phosphatidylinositol"),
    (r"^PG", "phosphatidylglycerol"), (r"^PA", "phosphatidic acid"), (r"^CL", "cardiolipin"),
    (r"^SM", "sphingomyelin"), (r"^(Hex|Glc|Gal|Lac)Cer", "glycosylceramide"), (r"^Cer", "ceramide"),
    (r"^SPB|^SPH", "sphingoid base"), (r"^TG", "triacylglycerol"), (r"^DG", "diacylglycerol"), (r"^MG", "monoacylglycerol"),
    (r"^CE", "cholesteryl ester"), (r"^FA|^FFA", "fatty acid"), (r"^CAR|^AcCa", "acylcarnitine"), (r"^NAE", "N-acylethanolamine"),
]
_NAME = [  # keywords in name / SwissLipids class -> readable class
    ("ganglioside", "ganglioside"), ("sulfatide", "sulfatide"), ("cardiolipin", "cardiolipin"),
    ("glycosylceramide", "glycosylceramide"), ("glucosylceramide", "glycosylceramide"), ("galactosylceramide", "glycosylceramide"),
    ("sphingomyelin", "sphingomyelin"), ("ceramide", "ceramide"), ("sphing", "sphingoid base"),
    ("1-acyl-sn-glycero-3-phosphocholine", "lysophosphatidylcholine"), ("2-acyl-sn-glycero-3-phosphocholine", "lysophosphatidylcholine"),
    ("1-acyl-sn-glycero-3-phosphoethanolamine", "lysophosphatidylethanolamine"), ("phosphocholine", "phosphatidylcholine"),
    ("glycero-3-phosphoethanolamine", "phosphatidylethanolamine"), ("phosphoethanolamine", "phosphatidylethanolamine"),
    ("phospho-l-serine", "phosphatidylserine"), ("phosphoserine", "phosphatidylserine"),
    ("phosphoinositol", "phosphatidylinositol"), ("inositol", "phosphatidylinositol"), ("phosphoglycerol", "phosphatidylglycerol"),
    ("glycero-3-phosphate", "phosphatidic acid"), ("triacylglycerol", "triacylglycerol"), ("triacyl-sn-glycerol", "triacylglycerol"),
    ("diacylglycerol", "diacylglycerol"), ("diacyl-sn-glycerol", "diacylglycerol"), ("monoacylglycerol", "monoacylglycerol"),
    ("cholesteryl", "cholesteryl ester"), ("cholest", "sterol"), ("sterol", "sterol"), ("coa", "acyl-CoA"),
    ("carnitine", "acylcarnitine"), ("prostaglandin", "eicosanoid"), ("leukotriene", "eicosanoid"),
    ("eicosa", "eicosanoid"), ("hete", "eicosanoid"), ("oic acid", "fatty acid"), ("oate", "fatty acid"), ("fatty acid", "fatty acid"),
]


def lipid_class(name: str | None, abbreviation: str | None, swisslipids_class: str | None) -> str:
    name, abbreviation, swisslipids_class = (x if isinstance(x, str) and x else None for x in (name, abbreviation, swisslipids_class))
    if abbreviation:
        for pat, cls in _ABBR:
            if re.match(pat, abbreviation) and cls:
                return cls
    text = " ".join(x for x in (swisslipids_class, name) if x).lower()
    for key, cls in _NAME:
        if key in text:
            return cls
    return "other lipid"


# ---------------------------------------------------------------------------------------------- names
def node_names(nodes: pd.DataFrame, pubchem: pd.Series, lipids: pd.DataFrame, gene_of: dict) -> pd.DataFrame:
    """One row per node: id, type, name (short, readable), long_name, lipid_class."""
    rows = []
    for nid, t in nodes.type.items():
        if t == "metabolite":
            nm = pubchem.get(nid)
            nm = nm if isinstance(nm, str) and nm else None
            rows.append({"id": nid, "name": nm or nid, "long_name": nm, "lipid_class": None})
        elif t == "lipid":
            r = lipids.loc[nid] if nid in lipids.index else None
            name = r["name"] if r is not None else None
            abbr = r["abbreviation"] if r is not None else None
            cls = lipid_class(name, abbr, r["swisslipids_class"] if r is not None else None)
            short = abbr if isinstance(abbr, str) and abbr else (name if isinstance(name, str) and len(name) <= 48 else None)
            rows.append({"id": nid, "name": short or (name[:45] + "…" if isinstance(name, str) else nid),
                         "long_name": name, "lipid_class": cls})
        else:
            g = gene_of.get(nid)
            g = g if isinstance(g, str) and g else None
            rows.append({"id": nid, "name": g or nid, "long_name": None, "lipid_class": None})
    return pd.DataFrame(rows).set_index("id")


# ---------------------------------------------------------------------------------------------- enrichment
def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def enrichment(members: dict[str, set], sets: dict[str, set], universe: set, min_size=15, max_size=500) -> pd.DataFrame:
    """Hypergeometric over-representation of every set in every module; BH-FDR within each module."""
    from scipy.stats import hypergeom
    N = len(universe)
    sets = {k: v & universe for k, v in sets.items()}
    sets = {k: v for k, v in sets.items() if min_size <= len(v) <= max_size}
    rows = []
    for mod, mem in members.items():
        mem = mem & universe
        n = len(mem)
        part = []
        for name, s in sets.items():
            k = len(mem & s)
            if k < 3:
                continue
            p = hypergeom.sf(k - 1, N, len(s), n)
            part.append({"module": mod, "set": name, "k": k, "set_size": len(s), "module_size": n,
                         "fold": (k / n) / (len(s) / N), "p": p})
        if part:
            d = pd.DataFrame(part)
            d["fdr"] = _bh(d.p.values)
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["module", "set", "k", "set_size", "module_size", "fold", "p", "fdr"])


def reactome_sets(folder: Path) -> tuple[dict, dict, dict]:
    """(pathway id -> proteins, pathway id -> name, pathway id -> top-level area name) for human Reactome."""
    m = pd.read_csv(folder / "uniprot2reactome_human.tsv", sep="\t", header=None, names=["protein", "pid", "name"])
    names = pd.read_csv(folder / "reactome_pathways_human.tsv", sep="\t", header=None, names=["pid", "name"]).set_index("pid").name.to_dict()
    rel = pd.read_csv(folder / "reactome_relation_human.tsv", sep="\t", header=None, names=["parent", "child"])
    parent = rel.groupby("child").parent.first().to_dict()

    def top(p):
        seen = set()
        while p in parent and p not in seen:
            seen.add(p)
            p = parent[p]
        return p
    sets = m.groupby("pid").protein.apply(set).to_dict()
    return sets, names, {p: names.get(top(p), "") for p in sets}


def module_annotation(nodes: pd.DataFrame, names: pd.DataFrame, reactome_dir: Path, fdr: float = 0.05,
                      n_terms: int = 3) -> tuple[dict, pd.DataFrame]:
    """Biological label per module from Reactome (proteins) and lipid-class (lipids) enrichment."""
    sets, pname, area = reactome_sets(reactome_dir)
    prot = nodes[nodes.type == "protein"]
    universe = set(prot.index) & set().union(*sets.values())
    members = {m: set(g.index) for m, g in prot.groupby("module")}
    E = enrichment(members, sets, universe)
    E["name"] = E.set.map(pname)
    E["area"] = E.set.map(area)
    E["kind"] = "Reactome pathway"

    lip = nodes[nodes.type == "lipid"].join(names[["lipid_class"]])
    lsets = lip.groupby("lipid_class").apply(lambda g: set(g.index)).to_dict()
    lsets.pop("other lipid", None)
    LE = enrichment({m: set(g.index) for m, g in lip.groupby("module")}, lsets, set(lip.index), min_size=3, max_size=10 ** 6)
    LE["name"], LE["area"], LE["kind"] = LE.set, "lipid class", "lipid class"
    table = pd.concat([E, LE], ignore_index=True)

    info = {}
    order = sorted(nodes.module.dropna().unique(), key=lambda s: int(str(s)[1:]))
    for m in order:
        e = E[(E.module == m) & (E.fdr < fdr)].sort_values(["fdr", "fold"], ascending=[True, False])
        l = LE[(LE.module == m) & (LE.fdr < fdr)].sort_values(["fdr", "fold"], ascending=[True, False])
        top_areas = e.groupby("area").size().sort_values(ascending=False) if len(e) else pd.Series(dtype=int)
        mets = nodes[(nodes.module == m) & (nodes.type == "metabolite")].index
        lips = nodes[(nodes.module == m) & (nodes.type == "lipid")].index
        lip_comp = names.loc[lips, "lipid_class"].value_counts()
        pw = e.drop_duplicates("name").head(n_terms)
        label_bits = list(pw.name) or ([f"{top_areas.index[0]}"] if len(top_areas) else [])
        lead_lipid = l.name.iloc[0] if len(l) else None
        title = (pw.name.iloc[0] if len(pw) else "no significant pathway") + (f" · {lead_lipid}" if lead_lipid else "")
        info[m] = {
            "title": title,
            "label": "; ".join(label_bits[:2]) if label_bits else "no significant pathway",
            "area": pw.area.iloc[0] if len(pw) else None,
            "areas": [a for a in top_areas.index[:3]],
            "pathways": [{"name": r.name, "area": r.area, "k": int(r.k), "set_size": int(r.set_size), "fold": round(float(r.fold), 2),
                          "fdr": float(f"{r.fdr:.2e}")} for r in pw.itertuples()],
            "lipid_classes": [{"name": r.name, "k": int(r.k), "fold": round(float(r.fold), 2), "fdr": float(f"{r.fdr:.2e}")}
                              for r in l.head(n_terms).itertuples()],
            "lipid_composition": {k: int(v) for k, v in lip_comp.head(4).items()},
            "example_metabolites": [names.loc[i, "name"] for i in nodes.loc[mets].sort_values("r").index[:4]],
            "n_significant_pathways": int(len(e.drop_duplicates("name"))),
        }
    return info, table
