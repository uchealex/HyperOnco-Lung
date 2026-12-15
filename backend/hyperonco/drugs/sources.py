"""Public drug-discovery APIs, with polite rate limits and an on-disk JSON cache (reruns only fetch what is new).

DGIdb (GraphQL)         drug-gene interactions: approval, action type, sources       https://dgidb.org/api/graphql
PubChem PUG REST        CID, structure, molecular properties by drug name             https://pubchem.ncbi.nlm.nih.gov/rest/pug
BindingDB REST          measured affinities (Ki/Kd/IC50/EC50, nM) of ligands per UniProt target
ClinicalTrials.gov v2   number of registered lung cancer trials testing the drug
Only public drug/gene/compound names and IDs are sent; never patient data.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import quote

import requests

UA = {"User-Agent": "Mozilla/5.0 hyperonco-research-client"}


class Cache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}
        self._n = 0

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        self.d[k] = v
        self._n += 1
        if self._n % 50 == 0:
            self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d))
        tmp.replace(self.path)


class Client:
    def __init__(self, cache: Cache, delay: float = 0.25):
        self.cache, self.delay, self._t = cache, delay, 0.0
        self.s = requests.Session()
        self.s.headers.update(UA)

    def _wait(self):
        w = self.delay - (time.time() - self._t)
        if w > 0:
            time.sleep(w)
        self._t = time.time()

    def request(self, method: str, url: str, key: str, ok404: bool = True, **kw):
        if key in self.cache.d:
            return self.cache.d[key]
        for attempt in range(5):
            self._wait()
            try:
                r = self.s.request(method, url, timeout=60, **kw)
            except requests.RequestException:
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 404 and ok404:
                self.cache.put(key, None)
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 400 and ok404:      # PubChem: name not found / bad input
                self.cache.put(key, None)
                return None
            r.raise_for_status()
            try:
                v = r.json()
            except ValueError:                   # 200 with HTML / empty body (BindingDB does this for some targets)
                v = None
            self.cache.put(key, v)
            return v
        return None                                  # give up quietly (not cached: retried next run)


# ------------------------------------------------------------------------------------------------ DGIdb
DGIDB = "https://dgidb.org/api/graphql"
DGIDB_Q = """{ genes(names: %s) { nodes { name interactions { drug { name conceptId approved }
  interactionScore interactionTypes { type directionality } sources { sourceDbName } publications { pmid } } } } }"""


def dgidb_genes(c: Client, genes: list[str], batch: int = 100) -> dict:
    """gene symbol -> list of interactions (all drugs; filtering happens later)."""
    out = {}
    for i in range(0, len(genes), batch):
        chunk = sorted(genes[i:i + batch])
        key = "dgidb|" + ",".join(chunk)
        d = c.request("POST", DGIDB, key, json={"query": DGIDB_Q % json.dumps(chunk)})
        for g in ((d or {}).get("data") or {}).get("genes", {}).get("nodes", []):
            out[g["name"]] = g["interactions"]
    return out


# ------------------------------------------------------------------------------------------------ PubChem
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PROPS = "MolecularFormula,MolecularWeight,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount,RotatableBondCount,InChIKey,SMILES"


def pubchem_by_name(c: Client, name: str) -> dict | None:
    d = c.request("GET", f"{PUG}/compound/name/{quote(name)}/property/{PROPS}/JSON", "pc_name|" + name.lower())
    rows = ((d or {}).get("PropertyTable") or {}).get("Properties") or []
    return rows[0] if rows else None


def pubchem_by_cids(c: Client, cids: list[int], batch: int = 150) -> dict:
    out = {}
    for i in range(0, len(cids), batch):
        chunk = cids[i:i + batch]
        d = c.request("POST", f"{PUG}/compound/cid/property/SMILES,InChIKey,MolecularWeight/JSON",
                      "pc_cids|" + ",".join(map(str, chunk)), data={"cid": ",".join(map(str, chunk))})
        for r in ((d or {}).get("PropertyTable") or {}).get("Properties") or []:
            out[int(r["CID"])] = r
    return out


def lipinski(p: dict) -> dict:
    """Rule-of-five and Veber checks from PubChem properties."""
    mw, logp = float(p.get("MolecularWeight") or 0), p.get("XLogP")
    hbd, hba = int(p.get("HBondDonorCount") or 0), int(p.get("HBondAcceptorCount") or 0)
    tpsa, rot = float(p.get("TPSA") or 0), int(p.get("RotatableBondCount") or 0)
    v = [mw > 500, logp is not None and float(logp) > 5, hbd > 5, hba > 10]
    return {"lipinski_violations": int(sum(v)), "veber_ok": tpsa <= 140 and rot <= 10}


# ------------------------------------------------------------------------------------------------ BindingDB
BDB = "https://bindingdb.org/rest/getLigandsByUniprots"


def bindingdb_target(c: Client, uniprot: str, cutoff_nm: int = 100000) -> list[dict]:
    d = c.request("GET", f"{BDB}?uniprot={uniprot}&cutoff={cutoff_nm}&response=application/json", f"bdb|{uniprot}|{cutoff_nm}")
    if not d:
        return []
    r = d.get("getLindsByUniprotsResponse") or d.get("getLigandsByUniprotsResponse") or {}
    a = r.get("affinities") or []
    return a if isinstance(a, list) else [a]


def affinity_nm(s) -> float | None:
    """'2600' -> 2600.0; '>30000' -> None (censored values are not used)."""
    s = str(s).strip()
    if not s or s[0] in "<>~":
        return None
    try:
        return float(s)
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------ ClinicalTrials.gov
CTG = "https://clinicaltrials.gov/api/v2/studies"


def lung_cancer_trials(c: Client, drug: str) -> int | None:
    d = c.request("GET", f"{CTG}?query.cond={quote('lung cancer')}&query.intr={quote(drug)}&countTotal=true&pageSize=1",
                  "ctg|" + drug.lower())
    return None if d is None else int(d.get("totalCount") or 0)
