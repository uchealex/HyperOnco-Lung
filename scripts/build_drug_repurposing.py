"""Drug repurposing table: approved drugs whose targets sit in the network, scored by in-silico target normalisation.

    python scripts/build_drug_repurposing.py [--top 300]

1. DGIdb: approved drugs interacting with any measured network protein (curated sources or a recorded action type),
   salt forms merged, action per target (inhibits / activates / unknown).
2. Cohort simulation on the held-out CPTAC tumours (calibration + test, never used to train the network model):
   for each drug, normalise its abnormal targets, propagate through the kernel, re-score with the network classifier.
   Mean Δlogit overall and per subtype; share of tumours where the drug corrects at least one target.
3. For the --top drugs by cohort effect: PubChem properties (+ rule of five), BindingDB measured affinity of the drug on
   each of its targets (structure match by InChIKey skeleton), lung cancer trials (ClinicalTrials.gov), PubMed
   drug + lung cancer publications.
4. Metabolite-mimetic drugs: Morgan-fingerprint similarity between all approved drugs found and network metabolites.
Writes models/drugs/drug_repurposing.json; API responses cached in data/drugs/api_cache.json (reruns are fast).
"""
import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.drugs.repurpose import (KnockdownSimulator, action_of, annotate_mimicry, base_name,  # noqa: E402
                                       keep_interaction, tanimoto_matches)
from hyperonco.drugs.sources import (Cache, Client, affinity_nm, bindingdb_target, dgidb_genes, lipinski,  # noqa: E402
                                     lung_cancer_trials, pubchem_by_cids, pubchem_by_name)
from hyperonco.network.literature import LUNG_Q, PubMed  # noqa: E402
from hyperonco.realdata.app_state import build_real_state  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=300, help="drugs enriched with PubChem/BindingDB/trials/PubMed")
a = ap.parse_args()
t0 = time.time()
say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731

st = build_real_state(ROOT, use_llm=False)
ns = st.network_stream
W = ns["kernel"].weights
smp = ns["samples"]
z_all, act_all = st.protein_z, st.activity
bio = st.biology
enzymes = set(bio.links.protein)
acc_to_gene = {}
for g, acc in ns["gene_to_acc"].items():
    acc_to_gene.setdefault(acc, g)
measured_share = z_all.notna().mean()
prots = [p for p in W.columns if measured_share.get(p, 0) >= 0.5 and p in acc_to_gene]
say(f"{len(prots):,} network proteins measured in >= 50% of held-out samples ({len(enzymes & set(prots))} curated metabolic enzymes)")

cache = Cache(ROOT / "data/drugs/api_cache.json")
c = Client(cache, delay=0.25)

# ---------------------------------------------------------------- 1. DGIdb
genes = sorted({acc_to_gene[p] for p in prots})
gene_to_p = {acc_to_gene[p]: p for p in prots}
inter = dgidb_genes(c, genes)
cache.save()
drugs = {}
n_raw = n_kept = 0
for g, rows in inter.items():
    p = gene_to_p.get(g)
    if p is None:
        continue
    for r in rows:
        n_raw += 1
        if not r["drug"]["approved"]:
            continue
        types = [t["type"] for t in r["interactionTypes"] if t.get("type")]
        sources = [s["sourceDbName"] for s in r["sources"]]
        if not keep_interaction(sources, types):
            continue
        n_kept += 1
        b = base_name(r["drug"]["name"])
        d = drugs.setdefault(b, {"drug": b, "names": set(), "concept_ids": set(), "targets": {}})
        d["names"].add(r["drug"]["name"])
        d["concept_ids"].add(r["drug"]["conceptId"])
        t = d["targets"].setdefault(p, {"uniprot": p, "gene": g, "types": set(), "sources": set(), "score": 0.0, "n_pubs": 0,
                                        "curated_enzyme": p in enzymes})
        t["types"].update(types)
        t["sources"].update(sources)
        t["score"] = max(t["score"], float(r.get("interactionScore") or 0))
        t["n_pubs"] += len(r.get("publications") or [])
for d in drugs.values():
    for t in d["targets"].values():
        t["action"] = action_of(list(t["types"]))
        t["types"], t["sources"] = sorted(t["types"]), sorted(t["sources"])
    d["targets"] = sorted(d["targets"].values(), key=lambda t: -t["score"])
    d["names"], d["concept_ids"] = sorted(d["names"]), sorted(d["concept_ids"])
drug_list = sorted(drugs.values(), key=lambda d: d["drug"])
say(f"DGIdb: {n_raw:,} interactions for {len(inter):,} genes; {n_kept:,} approved + curated/typed -> {len(drug_list):,} drugs")

# ---------------------------------------------------------------- 2. cohort simulation on held-out tumours
sim = KnockdownSimulator(W, ns["bundle"], st.nodes["r"], getattr(bio, "panel", None))
tum = [pid for pid in act_all.index if pid in smp.index and smp.loc[pid, "label"] == 1 and act_all.loc[pid].notna().any()]
res = []
for pid in tum:
    r = sim.simulate(z_all.loc[pid], act_all.loc[pid], drug_list)
    r["patient"], r["cohort"] = pid, smp.loc[pid, "cohort"]
    res.append(r)
R = pd.concat(res).rename_axis("drug").reset_index()
g = R.groupby("drug")
cohort = pd.DataFrame({"mean_delta_logit": g.delta_logit.mean(), "share_corrected": g.targets_corrected.apply(lambda s: float((s > 0).mean())),
                       "mean_panel_normalised": g.panel_normalised.mean() if "panel_normalised" in R else 0.0})
for sub in ("LUAD", "LSCC"):
    cohort[f"mean_delta_logit_{sub}"] = R[R.cohort == sub].groupby("drug").delta_logit.mean()
cohort = cohort.sort_values("mean_delta_logit")
cohort["rank"] = np.arange(1, len(cohort) + 1)
say(f"simulated {len(drug_list):,} drugs on {len(tum)} held-out tumours; "
    f"{int((cohort.mean_delta_logit < 0).sum())} move the metabolic state toward normal on average")

# ---------------------------------------------------------------- 3. enrich the top drugs (+ PubChem for all, for mimicry)
pm = PubMed(ROOT / "data/network/annotation/pubmed_cache.json")
top = set(cohort.index[: a.top])
for i, d in enumerate(drug_list, 1):
    pc = pubchem_by_name(c, d["drug"]) or next((pubchem_by_name(c, n) for n in d["names"] if pubchem_by_name(c, n)), None)
    d["pubchem"] = pc and {k: pc.get(k) for k in ("CID", "MolecularFormula", "MolecularWeight", "XLogP", "TPSA", "HBondDonorCount",
                                                  "HBondAcceptorCount", "RotatableBondCount", "InChIKey", "SMILES")}
    if d["pubchem"]:
        d["pubchem"].update(lipinski(d["pubchem"]))
    if d["drug"] in top:
        d["lung_cancer_trials"] = lung_cancer_trials(c, d["drug"])
        n, _ = pm.search(f'"{d["drug"]}"[tiab] AND {LUNG_Q}')
        d["pubmed_lung_cancer"] = n
    if i % 100 == 0:
        cache.save(); pm.save()
        say(f"  PubChem/trials/PubMed {i}/{len(drug_list)}")
cache.save(); pm.save()

from rdkit import Chem, RDLogger  # noqa: E402
RDLogger.DisableLog("rdApp.*")


def skel(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToInchiKey(m).split("-")[0] if m is not None else None


targets_top = sorted({t["uniprot"] for d in drug_list if d["drug"] in top for t in d["targets"]})
say(f"BindingDB: {len(targets_top)} targets of the top {a.top} drugs")
best_by_target = {}
for i, u in enumerate(targets_top, 1):
    rows = bindingdb_target(c, u)
    by_key = defaultdict(list)
    n_potent = 0
    for r in rows:
        nm = affinity_nm(r.get("affinity"))
        if nm is None or nm <= 0:
            continue
        n_potent += nm <= 1000
        k = skel(r.get("smile"))
        if k:
            by_key[k].append((nm, r.get("affinity_type"), r.get("pmid")))
    best_by_target[u] = {"by_key": by_key, "n_ligands": len(rows), "n_sub_um": int(n_potent)}
    if i % 50 == 0:
        cache.save()
        say(f"  BindingDB {i}/{len(targets_top)}")
cache.save()
for d in drug_list:
    k = (d.get("pubchem") or {}).get("InChIKey", "").split("-")[0] or None
    for t in d["targets"]:
        bt = best_by_target.get(t["uniprot"])
        if not bt:
            continue
        t["target_ligands_bindingdb"], t["target_ligands_sub_um"] = bt["n_ligands"], bt["n_sub_um"]
        hits = bt["by_key"].get(k) if k else None
        if hits:
            nm, typ, pmid = min(hits, key=lambda x: x[0])
            t["affinity"] = {"nM": nm, "type": typ, "p_affinity": round(9 - math.log10(nm), 2), "n_measurements": len(hits), "pmid": pmid}

# ---------------------------------------------------------------- 4. metabolite-mimetic drugs
# Structure: approved drugs resembling a network metabolite. Mechanism: does that drug already act on an
# enzyme of the same metabolite? (methotrexate ~ folate AND inhibits DHFR). Lipid species are not included:
# they are not drug-like and have no PubChem structure in the network.
met_nodes = [n for n in W.index if str(n).startswith("pubchem:")]
mets = pubchem_by_cids(c, [int(n.split(":")[1]) for n in met_nodes])
cache.save()
met_smiles = {f"pubchem:{k}": v.get("SMILES") for k, v in mets.items()}
drug_smiles = {d["drug"]: d["pubchem"]["SMILES"] for d in drug_list if d.get("pubchem") and d["pubchem"].get("SMILES")}
mim = tanimoto_matches(drug_smiles, met_smiles, min_sim=0.5)
met_key = {f"pubchem:{k}": (v.get("InChIKey") or "").split("-")[0] for k, v in mets.items()}
drug_key = {d["drug"]: ((d.get("pubchem") or {}).get("InChIKey") or "").split("-")[0] for d in drug_list}
for m in mim:
    m["identical"] = bool(met_key.get(m["metabolite"]) and met_key.get(m["metabolite"]) == drug_key.get(m["drug"]))
drug_targets = {d["drug"]: {t["uniprot"]: t["action"] for t in d["targets"]} for d in drug_list}
met_enzymes = {n: bio.enzymes(n) for n in met_nodes}
mim = annotate_mimicry(mim, drug_targets, met_enzymes, acc_to_gene)
n_mech = sum(m["n_shared_enzymes"] > 0 for m in mim)
say(f"metabolite mimicry: {len(mim)} drug-metabolite pairs with Tanimoto >= 0.5 "
    f"({len(met_smiles)} metabolites, {len(drug_smiles)} drugs with structures); "
    f"{n_mech} also act on an enzyme of that metabolite")

# ---------------------------------------------------------------- save
for d in drug_list:
    if d["drug"] in cohort.index:
        d["cohort"] = {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in cohort.loc[d["drug"]].items()}
out = {"built": time.strftime("%Y-%m-%d"),
       "n_held_out_tumours": len(tum),
       "counts": {"dgidb_interactions": n_raw, "kept_interactions": n_kept, "drugs": len(drug_list), "enriched": a.top,
                  "mimicry_pairs": len(mim), "mimicry_mechanistic": n_mech},
       "sources": {"DGIdb": "https://dgidb.org", "PubChem": "https://pubchem.ncbi.nlm.nih.gov", "BindingDB": "https://bindingdb.org",
                   "ClinicalTrials.gov": "https://clinicaltrials.gov", "PubMed": "https://pubmed.ncbi.nlm.nih.gov"},
       "method": ("Approved drugs with curated or typed DGIdb interactions on measured network proteins. In-silico target "
                  "normalisation: inhibitors bring raised targets (z>0) to 0, activators bring lowered targets to 0, unknown "
                  "action is treated as inhibition; the change propagates through the network kernel to the inferred "
                  "lipid/metabolite activity and is re-scored by the network classifier (Δlogit < 0 = toward normal). "
                  "Cohort statistics on held-out tumours. Hypotheses only: no dose, exposure, selectivity or resistance."),
       "drugs": drug_list, "mimicry": mim}
(ROOT / "models/drugs").mkdir(parents=True, exist_ok=True)
(ROOT / "models/drugs/drug_repurposing.json").write_text(json.dumps(out, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
say("wrote models/drugs/drug_repurposing.json")

show = cohort.head(15).join(pd.Series({d["drug"]: d for d in drug_list}, name="d"))
print("\nmetabolite-mimetic drugs that also act on an enzyme of the metabolite:")
for m in [x for x in mim if x["n_shared_enzymes"]][:12]:
    nm = bio.name(m["metabolite"])
    print(f"  {m['drug'][:26]:<26} ~ {nm[:26]:<26} T {m['tanimoto']:.2f}  via "
          + ", ".join(f"{e['gene']}({e['action'][0]})" for e in m["shared_enzymes"]))

print("\ntop drugs by mean Δlogit on held-out tumours (targets corrected share, LUAD / LSCC Δ, lung trials, PubMed lung):")
for name, r in show.iterrows():
    d = r["d"]
    tg = ", ".join(f"{t['gene']}({t['action'][0]})" for t in d["targets"][:4])
    print(f"  {name[:26]:<26} Δ {r.mean_delta_logit:+.3f}  share {r.share_corrected:.2f}  LUAD {r.mean_delta_logit_LUAD:+.3f} LSCC {r.mean_delta_logit_LSCC:+.3f}"
          f"  trials {d.get('lung_cancer_trials')}  pubmed {d.get('pubmed_lung_cancer')}  [{tg}]")
