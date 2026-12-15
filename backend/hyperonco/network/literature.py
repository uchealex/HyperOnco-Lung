"""Literature evidence from PubMed (NCBI E-utilities) for the monitoring markers and the network annotation.

For a search term t (a metabolite name, a lipid class, a module's lipid class or pathway):
    n_total  papers mentioning t in title/abstract
    n_cancer ... AND cancer            (MeSH Neoplasms or cancer/tumour/carcinoma in title/abstract)
    n_lung   ... AND lung cancer       (MeSH Lung Neoplasms or lung cancer/adenocarcinoma/NSCLC/... in title/abstract)
    n_blood  ... AND lung cancer AND blood/serum/plasma   (studied as a circulating marker in lung cancer)
Plain counts (no comparison with PubMed base rates). They measure how much a term has been STUDIED together
with (lung) cancer, not whether it is a validated biomarker.
Lipid species names rarely appear in abstracts, so lipids are searched at CLASS level (e.g. "sphingomyelin").
Only public compound/pathway names are sent to NCBI; never patient data.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
CANCER_Q = '(neoplasms[mh] OR cancer*[tiab] OR tumor*[tiab] OR tumour*[tiab] OR carcinoma*[tiab] OR malignan*[tiab])'
LUNG_Q = ('("lung neoplasms"[mh] OR "lung cancer"[tiab] OR "lung cancers"[tiab] OR "lung adenocarcinoma"[tiab] OR '
          '"lung squamous"[tiab] OR NSCLC[tiab] OR "non-small cell lung"[tiab] OR "small cell lung"[tiab] OR "lung tumor"[tiab] OR "lung tumour"[tiab])')
BLOOD_Q = '(plasma[tiab] OR serum[tiab] OR blood[tiab] OR circulating[tiab])'
FIX = {"datp": "dATP", "dctp": "dCTP", "dgtp": "dGTP", "dttp": "dTTP", "atp": "ATP", "adp": "ADP", "nad": "NAD", "nadh": "NADH"}


# Reactome pathway title -> the biological concept it names, as title/abstract phrases (OR).
# Reactome titles rarely appear verbatim in abstracts, and PubMed's automatic term mapping of plain titles is noisy
# ("Translation" also matches "translational research"). Pathways not listed fall back to pathway_concept().
PATHWAY_TERMS = {
    "Processing of Intronless Pre-mRNAs": ["mRNA processing", "pre-mRNA processing", "intronless"],
    "Processing of Capped Intronless Pre-mRNA": ["mRNA processing", "pre-mRNA processing", "intronless"],
    "RNA Polymerase II Transcription Termination": ["transcription termination", "mRNA 3' end processing", "polyadenylation"],
    "Proteasome assembly": ["proteasome", "proteasomes"],
    "Cross-presentation of soluble exogenous antigens (endosomes)": ["cross-presentation", "antigen cross-presentation"],
    "Vpu mediated degradation of CD4": ["Vpu"],
    "Aerobic respiration and respiratory electron transport": ["electron transport chain", "oxidative phosphorylation", "mitochondrial respiration"],
    "Respiratory electron transport": ["electron transport chain", "oxidative phosphorylation", "mitochondrial respiration"],
    "Complex I biogenesis": ["mitochondrial complex I", "respiratory complex I", "NADH dehydrogenase"],
    "Extracellular matrix organization": ["extracellular matrix"],
    "ECM proteoglycans": ["proteoglycan", "proteoglycans"],
    "Degradation of the extracellular matrix": ["matrix degradation", "matrix metalloproteinase", "matrix metalloproteinases"],
    "RNA Polymerase II Pre-transcription Events": ["transcription initiation", "RNA polymerase II"],
    "RUNX1 interacts with co-factors whose precise effect on RUNX1 targets is not known": ["RUNX1"],
    "Formation of RNA Pol II elongation complex": ["transcription elongation", "transcriptional elongation"],
    "Chromatin organization": ["chromatin remodeling", "chromatin remodelling", "chromatin organization"],
    "Chromatin modifying enzymes": ["histone modification", "histone modifications", "histone methyltransferase", "histone deacetylase", "histone acetyltransferase"],
    "CHD3, CHD4, CHD5 subfamily": ["CHD4", "CHD3", "CHD5", "NuRD"],
    "Mitochondrial ribosome-associated quality control": ["mitochondrial translation", "mitochondrial ribosome", "mitoribosome"],
    "Mitochondrial translation initiation": ["mitochondrial translation", "mitochondrial ribosome", "mitoribosome"],
    "Mitochondrial translation elongation": ["mitochondrial translation", "mitochondrial ribosome", "mitoribosome"],
    "RHO GTPase cycle": ["Rho GTPase", "Rho GTPases"],
    "CDC42 GTPase cycle": ["Cdc42"],
    "RHOA GTPase cycle": ["RhoA"],
    "Transcriptional regulation of white adipocyte differentiation": ["adipocyte differentiation", "adipogenesis"],
    "Adipogenesis": ["adipocyte differentiation", "adipogenesis"],
    "RSV-host interactions": ["respiratory syncytial virus"],
    "Signaling by Interleukins": ["interleukin", "interleukins"],
    "Negative regulation of the PI3K/AKT network": ["PI3K/AKT", "PI3K-AKT", "PI3K/Akt signaling"],
    "Interleukin-3, Interleukin-5 and GM-CSF signaling": ["interleukin-3", "interleukin-5", "GM-CSF"],
    "Major pathway of rRNA processing in the nucleolus and cytosol": ["rRNA processing", "ribosome biogenesis", "ribosomal RNA processing"],
    "rRNA processing in the nucleus and cytosol": ["rRNA processing", "ribosome biogenesis", "ribosomal RNA processing"],
    "rRNA processing": ["rRNA processing", "ribosome biogenesis", "ribosomal RNA processing"],
    "Translation": ["mRNA translation", "protein synthesis", "translation initiation", "translational control"],
    "Clathrin-mediated endocytosis": ["clathrin-mediated endocytosis", "clathrin"],
    "Cytosolic tRNA aminoacylation": ["aminoacyl-tRNA synthetase", "aminoacyl-tRNA synthetases", "tRNA aminoacylation"],
}


def pathway_concept(name: str) -> list[str]:
    """Fallback for pathways not in PATHWAY_TERMS: drop Reactome boilerplate, keep the core noun phrase."""
    n = re.sub(r"\s*\(.*?\)", "", name)
    n = re.sub(r"^(?:Processing|Signaling|Signalling|Regulation|Negative regulation|Positive regulation|Formation|Degradation|"
               r"Biosynthesis|Metabolism|Activation|Transport) (?:of|by) (?:the )?", "", n, flags=re.I)
    n = re.sub(r"\s+(?:cycle|pathway|network|events?|organization|organisation)$", "", n, flags=re.I)
    return [n.strip()]


def concept_query(phrases: list[str]) -> str:
    q = " OR ".join(f'"{x.replace(chr(34), "")}"[tiab]' for x in phrases)
    return f"({q})" if len(phrases) > 1 else q


def clean_name(name: str) -> str:
    """'L-(-)-Ornithine' -> 'ornithine', 'Alpha-D-Glucose' -> 'glucose' (stereo prefixes rarely appear in abstracts)."""
    n = name.strip()
    n = re.sub(r"^(?:[LD]-)?\([+-]\)-", "", n)
    n = re.sub(r"^(?:alpha|beta|α|β)-(?:[LD]-)?", "", n, flags=re.I)
    n = re.sub(r"^[LD]-(?=[A-Za-z])", "", n)
    if n.lower() in FIX:
        return FIX[n.lower()]
    return n.lower() if n[:1].isupper() and n[1:].islower() else n


# words whose cancer literature is dominated by another meaning (kinases), excluded from the term's search
EXCLUDE = {
    "tyrosine": ['"tyrosine kinase"', '"tyrosine kinases"', '"tyrosine phosphorylation"', '"tyrosine phosphatase"'],
    "phosphatidylinositol": ['"phosphatidylinositol 3-kinase"', '"phosphatidylinositol-3-kinase"', '"phosphatidylinositol 3 kinase"', "PI3K"],
    "phosphoinositide": ['"phosphoinositide 3-kinase"', '"phosphoinositide-3-kinase"', '"phosphoinositide 3 kinase"', "PI3K"],
}


def phrase(term: str) -> str:
    t = term.replace('"', "")
    q = f'"{t}"[tiab]'
    ex = EXCLUDE.get(t.lower())
    return f"({q} NOT ({' OR '.join(e + '[tiab]' for e in ex)}))" if ex else q


class PubMed:
    """Minimal E-utilities client: counts and top PMIDs, polite rate limit, on-disk cache."""

    def __init__(self, cache: Path, api_key: str | None = None):
        self.cache_file = Path(cache)
        self.cache = json.loads(self.cache_file.read_text()) if self.cache_file.exists() else {}
        self.key = api_key or os.environ.get("NCBI_API_KEY")
        self.delay = 0.11 if self.key else 0.35          # NCBI: 3 requests/s without a key, 10 with
        self.sess = requests.Session()
        self._t = 0.0

    def _get(self, path: str, params: dict) -> dict:
        wait = self.delay - (time.time() - self._t)
        if wait > 0:
            time.sleep(wait)
        p = {"db": "pubmed", "retmode": "json", "tool": "hyperonco", **params}
        if self.key:
            p["api_key"] = self.key
        for attempt in range(5):
            self._t = time.time()
            r = self.sess.get(f"{EUTILS}/{path}", params=p, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return {}

    def search(self, term: str, retmax: int = 0) -> tuple[int, list[str]]:
        key = f"{retmax}|{term}"
        if key not in self.cache:
            d = self._get("esearch.fcgi", {"term": term, "retmax": retmax, "sort": "relevance"})["esearchresult"]
            self.cache[key] = [int(d["count"]), d.get("idlist", [])]
        c, ids = self.cache[key]
        return c, ids

    def titles(self, pmids: list[str]) -> dict:
        todo = [p for p in pmids if f"title|{p}" not in self.cache]
        for i in range(0, len(todo), 150):
            d = self._get("esummary.fcgi", {"id": ",".join(todo[i:i + 150])}).get("result", {})
            for p in todo[i:i + 150]:
                r = d.get(p, {})
                self.cache[f"title|{p}"] = {"title": r.get("title", ""), "year": (r.get("pubdate") or "")[:4],
                                            "journal": r.get("source", "")}
        return {p: self.cache[f"title|{p}"] for p in pmids}

    def save(self):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(json.dumps(self.cache))


def term_evidence(pm: PubMed, term: str, n_top: int = 3, query: str | None = None) -> dict:
    """Counts for one term; `query` overrides the default title/abstract phrase search (used for pathway concepts)."""
    t = query or phrase(term)
    n, _ = pm.search(t)
    nc, _ = pm.search(f"{t} AND {CANCER_Q}")
    nl, ids = pm.search(f"{t} AND {LUNG_Q}", retmax=n_top)
    nb, _ = pm.search(f"{t} AND {LUNG_Q} AND {BLOOD_Q}")
    e = {"term": term, "query": t, "n_total": n, "n_cancer": nc, "n_lung": nl, "n_lung_blood": nb, "top_lung_pmids": ids}
    e["tier"] = tier(e)
    return e


def tier(e: dict) -> str:
    """Plain-language label from the lung cancer paper count."""
    if not e or e.get("n_total", 0) == 0:
        return "no PubMed papers found for this term"
    nl = e["n_lung"]
    if nl >= 100:
        return "well studied in lung cancer"
    if nl >= 10:
        return "studied in lung cancer"
    if nl > 0:
        return "few lung cancer papers"
    return "no lung cancer papers"
