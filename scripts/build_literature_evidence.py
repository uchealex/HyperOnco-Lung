"""PubMed literature evidence for the monitoring-marker panel and the network module annotation.

    python scripts/build_literature_evidence.py          (optional: export NCBI_API_KEY=... for 10 requests/s)

Terms: each panel marker (metabolites by cleaned name, lipids by class), and for each module its enriched
lipid classes and top Reactome pathways. Writes models/network/literature_evidence.json; the PubMed responses
are cached in data/network/annotation/pubmed_cache.json, so reruns only query new terms.
"""
import ast
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from hyperonco.network import HyperbolicNetwork  # noqa: E402
from hyperonco.network.literature import (BLOOD_Q, CANCER_Q, LUNG_Q, PATHWAY_TERMS, PubMed, clean_name,  # noqa: E402
                                         concept_query, pathway_concept, term_evidence)
from hyperonco.realdata.config import Paths  # noqa: E402

P = Paths(ROOT)
net = HyperbolicNetwork.load(P.network_model)
names = pd.read_csv(P.network_model / "node_names.csv", index_col=0)
panel = pd.read_csv(P.models / "network" / "marker_panel.csv", index_col=0)
minfo = getattr(net, "module_info", {}) or {}
as_list = lambda v: v if isinstance(v, list) else (ast.literal_eval(v) if isinstance(v, str) and v.startswith("[") else [])

pm = PubMed(ROOT / "data/network/annotation/pubmed_cache.json")

# ---------------------------------------------------------------- terms
# lipids whose automatic class is missing or too coarse for a literature search (name pattern -> searched class)
LIPID_TERM = [(r"^TAG\(O-|^TG\(O-", "triacylglycerol"), (r"^Gb3|globoside gb3|globotriaosyl", "globotriaosylceramide"),
              (r"galactosyl-sn-glycerol|galactosyldiacylglycerol|^MGDG", "galactosyldiacylglycerol"),
              (r"^MAG\b|^MG\(|monoacylglycerol|1\(3\)-acylglycerol", "monoacylglycerol"), (r"prostaglandin", "eicosanoid")]


def lipid_term(n):
    text = " ".join(str(x) for x in (names.name.get(n), names.long_name.get(n)) if isinstance(x, str))
    for pat, cls in LIPID_TERM:
        if re.search(pat, text, flags=re.I):
            return cls, "lipid class"
    cls = names.lipid_class.get(n)
    if isinstance(cls, str) and cls != "other lipid":
        return cls, "lipid class"
    return names.long_name.get(n) or names.name.get(n), "lipid"


markers = {}
for n, r in panel.iterrows():
    t = r.get("type") or ("lipid" if str(n).startswith("SLM:") else "metabolite")
    term, level = lipid_term(n) if t == "lipid" else (clean_name(str(names.name.get(n, r["name"]))), "compound")
    markers[n] = {"term": term, "level": level}
# modules: their most enriched Reactome pathways (protein side of the module), each searched as the biological
# concept it names (PATHWAY_TERMS); pathways naming the same concept are merged.
modules, pathway_q = {}, {}
for m, info in minfo.items():
    terms, seen = [], set()
    for pw in as_list(info.get("pathways"))[:3]:
        pw = {**pw, "name": " ".join(pw["name"].split())}
        q = concept_query(PATHWAY_TERMS.get(pw["name"]) or pathway_concept(pw["name"]))
        if q in seen:
            next(t for t in terms if t["query"] == q)["merged"].append(pw["name"])
            continue
        seen.add(q)
        pathway_q[pw["name"]] = q
        terms.append({"term": pw["name"], "kind": "pathway", "query": q, "fdr": pw.get("fdr"), "fold": pw.get("fold"), "merged": []})
    modules[m] = terms

unique = sorted({v["term"] for v in markers.values()} | set(pathway_q))
print(f"{len(unique)} unique terms ({len(markers)} panel markers, {len(modules)} modules); ~{4 * len(unique)} PubMed queries")
ev = {}
for i, t in enumerate(unique, 1):
    ev[t] = term_evidence(pm, t, query=pathway_q.get(t))
    if i % 10 == 0:
        pm.save()
        print(f"  {i}/{len(unique)}", flush=True)
pmids = sorted({p for e in ev.values() for p in e["top_lung_pmids"]})
titles = pm.titles(pmids)
pm.save()

out = {"queries": {"cancer": CANCER_Q, "lung_cancer": LUNG_Q, "blood": BLOOD_Q},
       "terms": ev, "markers": markers, "modules": modules, "papers": titles,
       "built": time.strftime("%Y-%m-%d"),
       "note": ("PubMed title/abstract co-mention counts (NCBI E-utilities): papers mentioning the term, and of those, papers "
                "about cancer, lung cancer, and lung cancer with blood/serum/plasma. Counts show how much a term has been "
                "studied with lung cancer, not validated biomarker status.")}
(P.models / "network" / "literature_evidence.json").write_text(json.dumps(out, indent=1))

print("\npanel markers (term -> total / cancer / lung / lung+blood, tier):")
for n, mk in markers.items():
    e = ev[mk["term"]]
    print(f"  {str(panel.loc[n, 'name'])[:30]:<30} {mk['term'][:28]:<28} {e['n_total']:>7} {e['n_cancer']:>6} {e['n_lung']:>5} {e['n_lung_blood']:>4}  "
          f"{e['tier']}")
print("\nmodules:")
for m, ts in sorted(modules.items(), key=lambda kv: int(kv[0][1:])):
    print(f"  {m}: " + "; ".join(f"{t['term'][:40]} (cancer {ev[t['term']]['n_cancer']}, lung {ev[t['term']]['n_lung']})" for t in ts))
