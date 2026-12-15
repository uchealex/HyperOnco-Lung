"""Network-guided drug repurposing: in-silico target normalisation scored by the network classifier.

Idea. The network stream infers each lipid/metabolite's activity from nearby proteins through a linear kernel
(activity = z·Wᵀ / den, den = which proteins are measured) and a logistic regression reads that inferred metabolic
state as tumour vs normal. For an approved drug with known targets we ask: if its targets were brought back to
normal-lung levels in THIS tumour, how much would the inferred metabolic state move back toward normal?

    inhibitor / antagonist ...   raised targets  z > 0  ->  0      (cannot correct a lowered target)
    activator / agonist ...      lowered targets z < 0  ->  0
    action not recorded          treated as inhibitor, flagged "assumed"

Δactivity = Δz·Wᵀ / den (den unchanged: the same proteins are measured), new features -> classifier ->
Δlogit (negative = toward normal). Also: how many shifted marker-panel lipids/metabolites return inside the
normal band. Everything is a hypothesis generator: target normalisation is not pharmacology (dose, exposure,
selectivity and resistance are not modelled), and the classifier was trained to separate tissue types, not to
predict drug response.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

INHIBIT = {"inhibitor", "antagonist", "blocker", "negative modulator", "inverse agonist", "antisense oligonucleotide",
           "suppressor", "inhibitory allosteric modulator", "channel blocker", "cleavage", "degrader", "antibody",
           "antagonist,inhibitor", "partial antagonist", "allosteric antagonist", "gating inhibitor", "neutralizer"}
ACTIVATE = {"agonist", "activator", "positive modulator", "positive allosteric modulator", "inducer", "stimulator",
            "potentiator", "partial agonist", "opener", "cofactor", "chaperone", "stabilizer"}
# curated drug-target sources in DGIdb; interactions seen only in text-mined sources (e.g. NCI, DTC) are dropped
CURATED = {"ChEMBL", "GuideToPharmacology", "TTD", "DrugBank", "Drug Repurposing Hub", "TdgClinicalTrial", "TEND",
           "FDA", "CIViC", "CGI", "OncoKB", "MyCancerGenome", "MyCancerGenomeClinicalTrial", "CancerCommons", "ClearityFoundationClinicalTrial",
           "ClearityFoundationBiomarkers", "COSMIC", "JAX-CKB", "PharmGKB", "DoCM"}
SALTS = (r"\b(hydrochloride|dihydrochloride|hydrobromide|sodium|disodium|potassium|calcium|magnesium|mesylate|dimesylate|"
         r"besylate|maleate|fumarate|tartrate|bitartrate|citrate|succinate|sulfate|sulphate|phosphate|acetate|tosylate|"
         r"lactate|malate|hyclate|monohydrate|dihydrate|trihydrate|hydrate|anhydrous|bromide|chloride|nitrate|"
         r"meglumine|tromethamine|lysine|arginine|benzoate|gluconate|pamoate|propionate|valerate|dipropionate|"
         r"furoate|hemifumarate|hemisulfate|free base)\b")


def base_name(name: str) -> str:
    """'EFLORNITHINE HYDROCHLORIDE' -> 'eflornithine' (salt and hydrate forms merged)."""
    toks = re.sub(r"[,()]", " ", name.lower().replace("free base", "")).split()
    keep = [t for t in toks if not re.fullmatch(SALTS, t)]
    return " ".join(keep) if keep else toks[0] if toks else name.lower()   # drug IS the counterion: arginine, calcium


def action_of(types: list[str]) -> str:
    t = {x.lower().strip() for x in types if x}
    inh, act = bool(t & INHIBIT), bool(t & ACTIVATE)
    if inh and not act:
        return "inhibits"
    if act and not inh:
        return "activates"
    return "unknown"


def keep_interaction(sources: list[str], types: list[str]) -> bool:
    """Curated source, or a recorded action type (text-mined, untyped links are too noisy)."""
    return bool(set(sources) & CURATED) or bool([x for x in types if x])


class KnockdownSimulator:
    """Batch in-silico target normalisation for one patient (all drugs in one matrix product)."""

    def __init__(self, weights: pd.DataFrame, bundle: dict, node_r: pd.Series, panel: pd.DataFrame | None = None):
        self.W = weights                                   # nodes x proteins
        self.proteins = pd.Index(weights.columns)
        self.nodes = pd.Index(weights.index)
        self.model = bundle["model"]
        self.features = bundle["features"]
        r = node_r.reindex(self.nodes)
        self.h = np.exp(-(r - r.min()) / 2).values       # same weights as propagation.dysregulation_index
        self.panel = panel

    def _logit(self, act: np.ndarray) -> np.ndarray:
        """act: (n, nodes) with NaN for unreached nodes -> classifier log-odds, as in stream_features('nodes')."""
        a = np.abs(act)
        mask = ~np.isnan(a)
        with np.errstate(invalid="ignore", divide="ignore"):
            dys = (np.nan_to_num(a) * self.h).sum(1) / (mask * self.h).sum(1)
        X = pd.DataFrame(np.nan_to_num(act), columns=self.nodes)
        X["dysregulation"] = dys
        return self.model.decision_function(X.reindex(columns=self.features, fill_value=0.0))

    def delta_z(self, z: pd.Series, drugs: list[dict]):
        """Sparse (n_drugs, n_proteins) change in protein z when each drug normalises its targets."""
        from scipy import sparse
        zz = z.reindex(self.proteins).values
        col = {p: i for i, p in enumerate(self.proteins)}
        rows, cols, vals = [], [], []
        for i, d in enumerate(drugs):
            for t in d["targets"]:
                j = col.get(t["uniprot"])
                if j is None or not np.isfinite(zz[j]):
                    continue
                v, act = zz[j], t["action"]
                if (act in ("inhibits", "unknown") and v > 0) or (act == "activates" and v < 0):
                    rows.append(i); cols.append(j); vals.append(-v)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(drugs), len(self.proteins)))

    def simulate(self, z: pd.Series, activity: pd.Series, drugs: list[dict]) -> pd.DataFrame:
        """One row per drug: base and new network log-odds, Δlogit, panel markers normalised."""
        zz = z.reindex(self.proteins)
        measured = zz.notna().astype(float).values
        den = self.W.values @ measured                     # nodes
        D = self.delta_z(z, drugs)
        num = np.asarray((D @ self.W.values.T))
        with np.errstate(invalid="ignore", divide="ignore"):
            dact = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        base = activity.reindex(self.nodes).values[None, :]
        new = base + dact
        b = float(self._logit(base)[0])
        nl = self._logit(new)
        out = pd.DataFrame({"base_logit": b, "new_logit": nl, "delta_logit": nl - b,
                            "targets_corrected": np.diff(D.indptr)}, index=[d["drug"] for d in drugs])
        if self.panel is not None and len(self.panel):
            pi = self.nodes.get_indexer(self.panel.index)
            ok = pi >= 0
            up = (self.panel.direction == "up").values[ok]
            q05, q95 = self.panel.normal_q05.values[ok], self.panel.normal_q95.values[ok]

            def n_shift(a):
                a = a[:, pi[ok]]
                return np.where(up, a > q95, a < q05).sum(1)
            before = int(n_shift(np.nan_to_num(base))[0])
            out["panel_shifted_before"] = before
            out["panel_normalised"] = before - n_shift(np.nan_to_num(new))
        return out


def tanimoto_matches(drug_smiles: dict, met_smiles: dict, min_sim: float = 0.5, radius: int = 2, n_bits: int = 2048) -> list[dict]:
    """Structural similarity (Morgan fingerprints) between drugs and network metabolites: metabolite-mimetic drugs."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

    def fps(d):
        out = {}
        for k, s in d.items():
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            if m is not None and m.GetNumHeavyAtoms() >= 4:
                out[k] = gen.GetFingerprint(m)
        return out
    D, M = fps(drug_smiles), fps(met_smiles)
    dk, dv = list(D), list(D.values())
    res = []
    for mk, mf in M.items():
        sims = DataStructs.BulkTanimotoSimilarity(mf, dv)
        for j in np.where(np.asarray(sims) >= min_sim)[0]:
            res.append({"metabolite": mk, "drug": dk[j], "tanimoto": round(float(sims[j]), 3)})
    return res


def annotate_mimicry(pairs: list[dict], drug_targets: dict, met_enzymes: dict, enzyme_gene: dict) -> list[dict]:
    """Add the mechanistic half of the mimicry hypothesis.

    A drug that merely *looks* like a metabolite is a weak hypothesis. It becomes a strong one when the drug is
    already known to act on an enzyme that makes or uses that metabolite: that is competition at the real site,
    the antimetabolite principle (methotrexate resembles folate AND inhibits DHFR, a folate enzyme).

    drug_targets   drug -> {uniprot: action}            (DGIdb, approved + curated)
    met_enzymes    metabolite node -> [uniprot, ...]    (curated protein-metabolite links)
    enzyme_gene    uniprot -> gene symbol
    """
    out = []
    for m in pairs:
        tg = drug_targets.get(m["drug"], {})
        enz = met_enzymes.get(m["metabolite"], [])
        shared = [u for u in enz if u in tg]
        out.append({**m,
                    "shared_enzymes": [{"uniprot": u, "gene": enzyme_gene.get(u, u), "action": tg[u]} for u in shared[:4]],
                    "n_shared_enzymes": len(shared),
                    "n_metabolite_enzymes": len(enz),
                    "support": ("acts on this metabolite's own enzyme" if shared else
                                "structure only (no known action on its enzymes)")})
    # mechanistically supported pairs first, then by similarity
    out.sort(key=lambda m: (-m["n_shared_enzymes"], -m["tanimoto"]))
    return out
