"""Preview assistant: same loop as the real agent, without the LLM.

Real agent (milestone 4), every question:
    1. the LLM reads the question and decides which tools to call (tool calling)
    2. tools return facts from the scoring engine (read-only)
    3. the retriever adds passages from the knowledge base (RAG)
    4. the LLM writes the answer from those facts only, citing sources
    5. guardrails check the answer (no treatment decisions, sources present), then it is logged

Preview: step 1 is keyword routing and step 4 is a template, but steps 2, 3 and 5 are real.
The trace returned with every answer shows exactly what happened.
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

STREAM_LABEL = {"network": "Network (proteomics)", "histology": "Histology (H&E)", "notes": "Doctor's note",
                "clinical": "Clinical (age, sex)"}

ROUTES = [
    ("module", r"\bm(1[0-2]|[1-9])\b|\bmodule (1[0-2]|[1-9])\b", ["get_module_info", "search_knowledge"]),
    ("treatment", r"\b(treat|therapy|chemo|surgery|operate|prescribe|should (i|we)|recommend|next step)", ["get_score", "search_knowledge"]),
    ("metabolic", r"metabolic|metabolism|imbalance|biomarker|marker|enzyme|ectopic|weak point|vulnerab|lipid|metabolite",
     ["get_score", "get_metabolic_report", "search_knowledge"]),
    ("network", r"network|module|protein|lipid|metabol|pathway|driver|propagat|hyperbolic", ["get_score", "get_network_drivers", "search_knowledge"]),
    ("histology", r"histolog|slide|image|tile|heatmap|h&e|attention|patholog", ["get_score", "get_histology", "search_knowledge"]),
    ("notes", r"note|smok|pack|symptom|nodule|ct\b|leak|redact|removed", ["get_score", "get_note_findings", "search_knowledge"]),
    ("subtype", r"subtype|luad|lusc|squamous|adeno", ["get_score", "get_network_drivers", "search_knowledge"]),
    ("uncertainty", r"uncertain|confiden|conformal|sure|reliable|calibrat|trust", ["get_score", "search_knowledge"]),
    ("method", r"\bhow (does|do|is)|what is|what are|explain the|method|work", ["search_knowledge"]),
]


class PreviewAgent:
    def __init__(self, state):
        self.s = state

    # ------------------------------------------------------------------ tools (read-only)
    def get_patient_summary(self, pid):
        c = self.s.cohort.clinical.loc[pid]
        return {"age": None if pd.isna(c.age) else int(c.age), "sex": None if pd.isna(c.sex) else c.sex,
                "pack_years_registry": None if pd.isna(c.pack_years) else float(c.pack_years),
                "streams_available": self.s.results[pid]["streams_used"]}

    def get_score(self, pid):
        r = self.s.results[pid]
        return {k: r[k] for k in ("score", "tier", "prediction_set", "contributions", "stream_probability", "streams_used")} | (
            {"p_lusc": r["p_lusc"]} if "p_lusc" in r else {})

    def get_network_drivers(self, pid, n_modules=3):
        ms = self.s.modules.loc[pid].dropna()
        if ms.empty:
            return {"available": False}
        top = ms.reindex(ms.abs().sort_values(ascending=False).index).head(n_modules)
        out = []
        z = self.s.protein_z.loc[pid]
        for m, v in top.items():
            members = list(self.s.nodes.index[self.s.nodes.module == m])
            drv = self.s.kernel.drivers(z, members, top=3)
            info = getattr(self.s.net, "module_info", {}).get(m, {})
            name = getattr(self.s.net, "name_of", lambda x: x)
            out.append({"module": m, "title": info.get("title"), "area": info.get("area"),
                        "pathways": [x["name"] for x in info.get("pathways", [])[:3]], "score": float(v),
                        "n_lipids": int(((self.s.nodes.module == m) & (self.s.nodes.type == "lipid")).sum()),
                        "n_metabolites": int(((self.s.nodes.module == m) & (self.s.nodes.type == "metabolite")).sum()),
                        "drivers": {p: float(z.get(p, np.nan)) for p in drv.index},
                        "driver_names": {p: name(p) for p in drv.index},
                        "literature": self.s.biology.module_literature(m)
                        if getattr(getattr(self.s, "biology", None), "literature", None) else None})
        cov = float(self.s.coverage.loc[pid].mean())
        return {"available": True, "modules": out, "dysregulation": float(self.s.dysregulation.loc[pid]),
                "dysregulation_pct": float((self.s.dysregulation < self.s.dysregulation.loc[pid]).mean() * 100),
                "coverage": cov, "n_proteins_measured": int(z.notna().sum())}

    def get_module_info(self, pid=None, module=None):
        """Biology of one network module (enriched Reactome pathways, lipid classes) and, if a patient is open, its score."""
        info = getattr(self.s.net, "module_info", {}) or {}
        if module is None:
            m = re.search(r"\bm(?:odule\s*)?(1[0-2]|[1-9])\b", getattr(self, "_question", "").lower())
            module = f"M{m.group(1)}" if m else None
        if not module or module not in info:
            return {"available": False, "modules": {k: v.get("title") for k, v in info.items()}}
        out = {"available": True, "module": module, **info[module]}
        bio = getattr(self.s, "biology", None)
        if bio is not None and getattr(bio, "literature", None):
            out["literature"] = [{k: t[k] for k in ("term", "n_cancer", "n_lung", "n_lung_blood")} for t in bio.module_literature(module)]
        if pid is not None and pid in self.s.modules.index and module in self.s.modules.columns:
            v = self.s.modules.loc[pid, module]
            out["patient_score"] = None if pd.isna(v) else float(v)
        return out

    def get_metabolic_report(self, pid, top=5):
        """Curated-biology view of the inferred metabolic state (needs proteomics + the curated edge list)."""
        bio = getattr(self.s, "biology", None)
        if bio is None or not bio.available or pid not in self.s.activity.index or self.s.activity.loc[pid].isna().all():
            return {"available": False}
        return bio.metabolic_report(self.s.activity.loc[pid], self.s.coverage.loc[pid], self.s.protein_z.loc[pid], top=top)

    def get_histology(self, pid):
        h = self.s.histology[pid]
        if h is None:
            return {"available": False}
        t = self.s.cohort.tiles[pid]
        top = t.iloc[np.argsort(-h["attention"])[:3]]
        return {"available": True, "slide_prob": h["slide_prob"], "tumour_tile_share": h["tumour_tile_share"],
                "n_tiles": h["n_tiles"], "focus_tiles": [(int(a), int(b)) for a, b in zip(top.row, top.col)]}

    def get_note_findings(self, pid):
        n = self.s.notes[pid]
        if n is None:
            return {"available": False}
        return {"available": True, "features": n["features"], "removed_by_leakage_guard": n["removed"]}

    def search_knowledge(self, query, pid):
        hits = self.s.retriever.search(query, k=3, patient_id=pid)
        return [{"source": c.source, "section": c.heading, "text": c.text, "score": round(sc, 3)} for c, sc in hits]

    # ------------------------------------------------------------------ loop
    def ask(self, question: str, pid: str | None) -> dict:
        t0 = time.time()
        self._question = question
        q = question.lower()
        intent, tools = "overview", ["get_patient_summary", "get_score", "get_network_drivers", "get_histology",
                                     "get_note_findings", "search_knowledge"]
        for name, pat, tl in ROUTES:
            if re.search(pat, q):
                intent, tools = name, tl
                break
        if pid is None and intent != "module":   # no patient open: only general knowledge questions make sense
            tools = ["search_knowledge"]
            intent = intent if intent == "treatment" else "method"
        trace, facts = [], {}
        for t in tools:
            args = {"query": question, "pid": pid} if t == "search_knowledge" else {"pid": pid}
            out = getattr(self, t)(**args)
            facts[t] = out
            trace.append({"tool": t, "args": {k: v for k, v in args.items() if k != "pid"} or {"patient": pid},
                          "output": _short(out)})
        answer = getattr(self, f"_compose_{intent}", self._compose_overview)(pid, facts)
        sources = [f"{h['source']} › {h['section']}" for h in facts.get("search_knowledge", [])]
        answer, flags = self._guardrails(answer, intent, sources)
        rec = {"question": question, "patient_id": pid, "intent": intent, "answer": answer, "trace": trace,
               "sources": sources, "guardrails": flags, "latency_ms": round(1000 * (time.time() - t0), 1),
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.s.audit.append({k: rec[k] for k in ("time", "patient_id", "question", "intent", "latency_ms")}
                            | {"tools": [t["tool"] for t in trace]})
        return rec

    # ------------------------------------------------------------------ composition (templates; LLM in M4)
    def _score_line(self, f):
        s = f["get_score"]
        unc = " The model **cannot separate** tumour from no tumour here (both in the 90% prediction set)." \
            if len(s["prediction_set"]) == 2 else f" 90% prediction set: {s['prediction_set'][0]}."
        return f"**Score {s['score']}/100 ({s['tier']} tier).**{unc}"

    def _contrib_lines(self, f):
        c = f["get_score"]["contributions"]
        used = f["get_score"]["streams_used"]
        rows = sorted(((m, v) for m, v in c.items() if m in used), key=lambda x: -abs(x[1]))
        lines = [f"- {STREAM_LABEL[m]}: {'raises' if v > 0 else 'lowers'} the score ({v:+.2f} logit)" for m, v in rows]
        missing = [STREAM_LABEL[m] for m in c if m not in used]
        if missing:
            lines.append(f"- Not available: {', '.join(missing)} (contributes nothing; no penalty)")
        return lines

    def _network_lines(self, f):
        n = f.get("get_network_drivers", {})
        if not n.get("available"):
            return ["No proteomics for this patient, so the network stream is not used."]
        out = [f"Dysregulation index {n['dysregulation']:.2f} (higher than {n['dysregulation_pct']:.0f}% of patients); "
               f"{n['n_proteins_measured']} proteins measured, neighbourhood coverage {n['coverage']:.0%}."]
        for m in n["modules"]:
            nm = m.get("driver_names", {})
            d = ", ".join(f"{nm.get(p, p.split(':')[-1])} (z {z:+.1f})" for p, z in m["drivers"].items())
            title = f" ({m['title']})" if m.get("title") else ""
            out.append(f"- **{m['module']}**{title} {'up' if m['score'] > 0 else 'down'} ({m['score']:+.2f}); "
                       f"{m['n_lipids']} lipids, {m['n_metabolites']} metabolites; driven by {d}")
        return out

    def _histo_line(self, f):
        h = f.get("get_histology", {})
        if not h.get("available"):
            return "No slide available."
        return (f"Slide: attention-pooled tumour probability {h['slide_prob']:.0%}; {h['tumour_tile_share']:.0%} of "
                f"{h['n_tiles']} tiles look tumour-like; the model focused on tiles {h['focus_tiles']} (row, col) "
                f"(bright cells in the heatmap).")

    def _note_lines(self, f):
        n = f.get("get_note_findings", {})
        if not n.get("available"):
            return ["No doctor's note available."]
        ft = n["features"]
        bits = []
        if ft["pack_years"] is not None:
            bits.append("never smoker" if ft["pack_years"] == 0 else f"{ft['pack_years']:.0f} pack-years")
        if ft["nodule_mm"] is not None:
            bits.append(f"{ft['nodule_mm']:.0f} mm {'spiculated' if ft['spiculated'] else 'smooth'} nodule")
        bits += [k.replace("_", " ") for k in ("haemoptysis", "weight_loss", "cough", "dyspnoea", "chest_pain", "copd") if ft.get(k)]
        out = [f"Note findings used by the score: {', '.join(bits) or 'none'}."]
        if n["removed_by_leakage_guard"]:
            out.append(f"Leakage guard removed {len(n['removed_by_leakage_guard'])} sentence(s) stating a diagnosis "
                       f"(“{n['removed_by_leakage_guard'][0]}”). It is shown to you but did not influence the score.")
        return out

    def _kb_lines(self, f, n=2):
        hits = f.get("search_knowledge", [])
        if not hits:
            return ["I found nothing relevant in the knowledge base."]
        q = set(re.findall(r"[a-z]{4,}", self._question.lower()))
        out = []
        for h in hits[:n]:
            sents = re.split(r"(?<=[.])\s+", h["text"].replace("\n", " "))
            best = sorted(range(len(sents)), key=lambda i: -len(q & set(re.findall(r"[a-z]{4,}", sents[i].lower()))))[:2]
            quote = " ".join(sents[i] for i in sorted(best))
            out.append(f"> {quote} — *{h['source']} › {h['section']}*")
        return out

    def _compose_overview(self, pid, f):
        if pid is None:
            return "\n".join(["Open a patient to ask about their score. From the knowledge base:", *self._kb_lines(f)])
        p = f["get_patient_summary"]
        who = (f"{p['age']}-year-old " if p["age"] is not None else "") + {"F": "woman", "M": "man"}.get(p["sex"], "patient")
        lines = [f"{who[0].upper() + who[1:]}. " + self._score_line(f), "",
                 "**What moved the score**", *self._contrib_lines(f), "", "**Network**", *self._network_lines(f), "",
                 "**Histology** " + self._histo_line(f), "", "**Note** " + " ".join(self._note_lines(f))]
        if "p_lusc" in f["get_score"] and f["get_score"]["score"] >= 50:
            lines += ["", f"Subtype lean: {'squamous (LUSC)' if f['get_score']['p_lusc'] > 0.5 else 'adenocarcinoma (LUAD)'} "
                          f"(P(LUSC) = {f['get_score']['p_lusc']:.2f})."]
        return "\n".join(lines)

    def _metabolic_lines(self, f):
        r = f.get("get_metabolic_report", {})
        if not r.get("available"):
            return ["No metabolic report: it needs proteomics and the curated link table."]
        def node(e):
            enz = ", ".join([f"{d.get('name', d['protein'])} (z {d['z']:+.1f})" for d in e["enzymes"] if d["z"] is not None][:3])
            kind = e.get("lipid_class") or e["type"]
            return f"{e.get('name', e['id'])} ({kind}, {e['module']}, activity {e['activity']:+.2f}" + (f"; enzymes {enz}" if enz else "") + ")"
        out = [f"Inferred from proteins for {r['n_nodes_scored']} lipids/metabolites with ≥{r['min_coverage']:.0%} coverage."]
        if r["modules"]:
            m = r["modules"][:3]
            out.append("Strongest modules: " + "; ".join(f"{d['module']}" + (f" ({d['title']})" if d.get("title") else "")
                                                         + f" {'up' if d['score'] > 0 else 'down'} ({d['score']:+.2f})" for d in m) + ".")
        if r["up"]:
            out.append("- Most raised: " + "; ".join(node(e) for e in r["up"][:3]))
        if r["down"]:
            out.append("- Most lowered: " + "; ".join(node(e) for e in r["down"][:3]))
        mp = r.get("marker_panel")
        if mp:
            out.append(f"- Cohort marker panel: {mp['shifted_here']} of {mp['size']} validated markers shifted beyond the normal range here "
                       f"(held-out AUROC per marker median {mp['test_auroc_median']:.2f})")
        if r["candidate_markers"]:
            label = "Monitoring marker candidates (panel, enzyme-backed)" if mp else "Candidate markers (shifted and backed by a curated enzyme moving the same way)"
            out.append(f"- {label}: " + ", ".join(e.get("name", e["id"]) + (f" (test AUROC {e['test_auroc']:.2f})" if e.get("test_auroc") else "")
                                                   for e in r["candidate_markers"][:5]))
        if r["ectopic_proteins"]:
            out.append(f"- Strongly raised proteins not normally expressed in {r['home_tissue']}: "
                       + ", ".join(f"{d.get('name', d['protein'])} (z {d['z']:+.1f})" for d in r["ectopic_proteins"][:5]))
        out.append(f"*{r['caveat']}*")
        return out

    def _compose_metabolic(self, pid, f):
        return "\n".join([self._score_line(f), "", *self._metabolic_lines(f), "", *self._kb_lines(f, 1)])

    def _compose_module(self, pid, f):
        d = f.get("get_module_info", {})
        if not d.get("available"):
            mods = d.get("modules") or {}
            return "\n".join(["Which module? The network has:"] + [f"- **{k}**: {v}" for k, v in mods.items()]) if mods else \
                "Module labels are not available; run scripts/annotate_network.py."
        lines = [f"**{d['module']}: {d['title']}** (Reactome area: {d.get('area') or 'none'})", "",
                 "Most enriched pathways among its proteins: " + "; ".join(
                     f"{x['name']} ({x['k']} proteins, {x['fold']}×, FDR {x['fdr']:.0e})" for x in d["pathways"]) + ".",
                 f"{d['n_significant_pathways']} pathways are significant in total (random modules of the same size give 0–1)."]
        if d["lipid_classes"]:
            lines.append("Enriched lipid classes: " + "; ".join(f"{x['name']} ({x['fold']}×)" for x in d["lipid_classes"]) + ".")
        if d["example_metabolites"]:
            lines.append("Hub metabolites: " + ", ".join(d["example_metabolites"]) + ".")
        if d.get("patient_score") is not None:
            lines += ["", f"In this patient the module is {'up' if d['patient_score'] > 0 else 'down'} ({d['patient_score']:+.2f}) "
                          "versus normal lung: the inferred activity of its lipids and metabolites, not a measured pathway flux."]
        return "\n".join(lines)

    def _compose_network(self, pid, f):
        return "\n".join([self._score_line(f), "", *self._network_lines(f), "", "How this is computed:", *self._kb_lines(f)])

    def _compose_histology(self, pid, f):
        return "\n".join([self._score_line(f), "", self._histo_line(f), "", *self._kb_lines(f)])

    def _compose_notes(self, pid, f):
        return "\n".join([self._score_line(f), "", *self._note_lines(f), "", *self._kb_lines(f, 1)])

    def _compose_subtype(self, pid, f):
        s = f["get_score"]
        if "p_lusc" not in s:
            line = "Subtype needs proteomics, which this patient does not have."
        else:
            line = (f"P(squamous / LUSC) = {s['p_lusc']:.2f}, so it leans "
                    f"{'squamous' if s['p_lusc'] > 0.5 else 'adenocarcinoma'}.")
            if s["score"] < 50:
                line += " The tumour score is low, so the subtype estimate is not meaningful here."
        return "\n".join([self._score_line(f), "", line, "", *self._kb_lines(f, 1)])

    def _compose_uncertainty(self, pid, f):
        return "\n".join([self._score_line(f), "", *self._kb_lines(f)])

    def _compose_method(self, pid, f):
        return "\n".join(self._kb_lines(f, 3))

    def _compose_treatment(self, pid, f):
        lines = ["I can't recommend treatment or next clinical steps; that decision belongs to the treating "
                 "team and the multidisciplinary tumour board."]
        if pid:
            lines += ["", self._score_line(f), "Ask me why the score is what it is, or about any evidence stream."]
        return "\n".join(lines)

    # ------------------------------------------------------------------ guardrails
    def _guardrails(self, answer, intent, sources):
        flags = ["read-only tools", "answer built only from tool outputs and retrieved text"]
        if intent == "treatment":
            flags.append("treatment request declined")
        if not sources:
            flags.append("no knowledge-base source matched")
        data = "research data" if getattr(self.s, "mode", "preview") == "real" else "synthetic preview data"
        answer += f"\n\n*Decision support only, {data}. Not a diagnosis.*"
        return answer, flags


def _short(x, n=6):
    """Compact tool output for the trace panel."""
    if isinstance(x, dict):
        return {k: _short(v, n) for i, (k, v) in enumerate(x.items()) if i < 12}
    if isinstance(x, list):
        return [_short(v, n) for v in x[:n]]
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, str) and len(x) > 160:
        return x[:157] + "…"
    return x
