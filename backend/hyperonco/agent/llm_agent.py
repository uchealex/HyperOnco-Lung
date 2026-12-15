"""The real assistant: a local LLM (Ollama) running an agent loop with tool calling + RAG.

Per question:
  1. RETRIEVE  the knowledge base is searched first (hybrid embeddings + TF-IDF); the best
               passages are labelled [S1], [S2], … and given to the model
  2. PLAN/ACT  the model may call read-only tools (score, drivers, slide, note findings, …).
               The patient is fixed by the app: the model cannot ask about another patient.
  3. ANSWER    the model writes the answer from tool outputs and sources only, citing [S#]
  4. CHECK     guardrails (treatment advice, missing citations) + audit log
If Ollama is not running, the template assistant (PreviewAgent) answers instead, and the
answer says so.
"""
from __future__ import annotations

import json
import os
import re
import time

from ..busy import answering
from .preview_agent import PreviewAgent, _short

SYSTEM_PROMPT = """You are the HyperOnco Lung assistant, a decision-support tool for clinicians assessing lung lesions.
Rules:
- When a patient is open, a "Patient facts" block is given: it is exact. Answer from it and from the sources.
- Use ONLY facts from the patient facts, tool results and the numbered sources [S1], [S2], ... Never invent numbers.
- Keep categories apart: modules are groups of the network (e.g. "M3: Aerobic respiration"), markers are single
  lipids/metabolites; never call a module a marker.
- Cite sources inline as [S1] etc. when you use them. Tool results need no citation but state the numbers exactly.
- The tumour likelihood score is decision support, not a diagnosis. Say so when relevant.
- Never recommend treatment, surgery or next clinical steps; say that this belongs to the treating team and tumour board.
- If the information needed is not available, say so plainly.
- Be concise: at most ~180 words, plain language, short bullet lists where useful.
The current patient is fixed by the application; tools always refer to that patient."""

TOOLS = [
    {"type": "function", "function": {"name": "get_patient_summary", "description": "Age, sex and which evidence streams exist for the current patient.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "get_score", "description": "Tumour likelihood score (0-100), tier, conformal prediction set, and the contribution of each evidence stream.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "get_network_drivers", "description": "Strongest network modules for the current patient, their scores, and the proteins driving them; dysregulation index and coverage.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "get_metabolic_report", "description": "Inferred metabolic imbalance for the current patient: most raised/lowered lipids and metabolites with their curated enzymes (measured z-scores), module directions, monitoring marker candidates from a cohort-validated panel (with held-out AUROC), and strongly raised proteins not normally expressed in lung. Hypotheses, not measurements.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "get_module_info", "description": "Biology of one network module M1-M12: most enriched Reactome pathways among its proteins, enriched lipid classes, hub metabolites, and the current patient's score for it.", "parameters": {"type": "object", "properties": {"module": {"type": "string", "description": "e.g. M3"}}, "required": ["module"]}}},
    {"type": "function", "function": {"name": "get_histology", "description": "Slide-level tumour probability, share of tumour-like tiles and where the model focused.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "get_note_findings", "description": "Risk factors extracted from the doctor's note and any sentences removed by the leakage guard.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "search_knowledge", "description": "Search the knowledge base (methods, model card, guidelines, this patient's note) for passages relevant to a query.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]

TREATMENT_Q = re.compile(r"\b(treat|therapy|chemo|radiother|surgery|operate|resect|prescribe|should (i|we)|recommend|next step)", re.I)
TREATMENT_A = re.compile(r"\b(recommend|should (undergo|receive|start|have)|start(ing)? (chemo|treatment|therapy)|proceed (with|to) (surgery|resection))", re.I)


# a CPU-only 3B model reads ~10-20 tokens/s: keep tool results short (the full result is in the trace)
TOOL_RESULT_CHARS = 2500
# Tool calling: off by default. A 3B CPU model picks wrong tools and every tool round costs minutes; the app
# instead puts the exact patient facts (and any module named in the question) into the prompt: one model call.
# Set HYPERONCO_AGENT_TOOLS=1 with a larger chat model to let it call tools again.
USE_TOOLS = os.environ.get("HYPERONCO_AGENT_TOOLS", "0") == "1"


class LLMAgent:
    def __init__(self, state, client, max_rounds: int = 4):
        self.s = state
        self.client = client
        self.tools = PreviewAgent(state)      # same read-only tools; also the fallback
        self.max_rounds = max_rounds
        self._status, self._status_t = None, 0.0

    def describe(self) -> dict:
        st = self._ollama_status()
        return {"mode": "llm" if st.get("chat") else "template",
                "model": self.client.chat_model if st.get("chat") else None,
                "detail": st.get("error") or ("" if st.get("chat") else f"model {self.client.chat_model} not installed")}

    def _ollama_status(self):
        if self._status is None or time.time() - self._status_t > 30:
            self._status, self._status_t = self.client.status(), time.time()
        return self._status

    # ------------------------------------------------------------------ main loop
    def ask(self, question: str, pid: str | None) -> dict:
        if not self._ollama_status().get("chat"):
            out = self.tools.ask(question, pid)
            out["answer"] += f"\n\n*(Template answer: the local LLM is not available. {self.describe()['detail']})*"
            out["mode"] = "template"
            return out
        with answering():                     # background slide encoding pauses meanwhile (see hyperonco/busy.py)
            return self._ask(question, pid)

    def _ask(self, question: str, pid: str | None) -> dict:
        t0 = time.time()
        hits = self.s.retriever.search(question, k=3, patient_id=pid)
        sources = [f"{c.source} › {c.heading}" for c, _ in hits]
        context = "\n\n".join(f"[S{i + 1}] ({c.source} › {c.heading})\n{c.text}" for i, (c, _) in enumerate(hits)) or "(no sources found)"
        facts = self.patient_facts(pid) if pid else ""
        for mod in sorted(set(re.findall(r"\bM(1[0-2]|[1-9])\b", question, flags=re.I)), key=int)[:2]:
            info = self.tools.get_module_info(pid, f"M{mod}")
            if info.get("available"):
                facts += (f"\n- Module M{mod}: {info.get('title', '')}; pathways: "
                          + ", ".join(x["name"] for x in info.get("pathways", [])[:4])
                          + "; lipid classes: " + ", ".join(x["name"] for x in info.get("lipid_classes", [])[:3])
                          + (f"; this sample's score {info['patient_score']:+.2f}" if info.get("patient_score") is not None else "")
                          + ("; PubMed publications per enriched pathway (cancer / lung cancer): " + ", ".join(
                              f"{t['term']} {t['n_cancer']}/{t['n_lung']}" for t in info["literature"]) if info.get("literature") else ""))
        if pid and re.search(r"drug|repurpos|treat|therap|inhibitor|medic", question, flags=re.I):
            facts += self.drug_facts(pid)
        user = (f"Question: {question}\n\nCurrent patient: {pid or 'none open'}\n\n"
                + (f"Patient facts (from the app, exact):\n{facts}\n\n" if facts else "") + f"Sources:\n{context}")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        trace = [{"tool": "retrieve (RAG)", "args": {"query": question},
                  "output": [{"source": s, "score": round(sc, 3)} for s, (_, sc) in zip(sources, hits)]}]
        if USE_TOOLS:
            tools = TOOLS if pid else [t for t in TOOLS if t["function"]["name"] == "search_knowledge"]
        else:
            tools = None                     # one model call: patient facts + module details + sources are already in the prompt
        if facts:
            trace.append({"tool": "patient facts (app)", "args": {}, "output": facts.splitlines()})
        try:
            answer, model_time = self._loop(messages, tools, trace, pid)
        except Exception as e:  # noqa: BLE001  (Ollama stopped, timed out, or ran out of memory)
            answer = (f"The local model ({self.client.chat_model}) did not answer: {e.__class__.__name__}: {e}. "
                      "Check that Ollama is running (`systemctl status ollama`) and try again.")
            model_time = 0.0
        answer, flags = self._guardrails(question, answer, sources)
        rec = {"question": question, "patient_id": pid, "intent": "llm", "mode": "llm", "model": self.client.chat_model,
               "answer": answer, "trace": trace, "sources": sources, "guardrails": flags,
               "latency_ms": round(1000 * (time.time() - t0), 1), "model_time_s": round(model_time, 2),
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.s.audit.append({k: rec[k] for k in ("time", "patient_id", "question", "intent", "latency_ms")}
                            | {"tools": [t["tool"] for t in trace]})
        return rec

    def _loop(self, messages, tools, trace, pid):
        answer, model_time = None, 0.0
        for _ in range(self.max_rounds):
            msg = self.client.chat(messages, tools=tools)
            model_time += msg.pop("_latency_s", 0)
            calls = msg.get("tool_calls") or []
            if not calls:
                answer = (msg.get("content") or "").strip()
                break
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for tc in calls:
                name = tc.get("function", {}).get("name", "")
                args = tc.get("function", {}).get("arguments") or {}
                result = self._run_tool(name, args, pid)
                trace.append({"tool": name, "args": args, "output": _short(result)})
                messages.append({"role": "tool", "content": json.dumps(result, default=_jsonable)[:TOOL_RESULT_CHARS], "tool_name": name})
        if not answer:
            msg = self.client.chat(messages + [{"role": "user", "content": "Now answer the question using the information above."}])
            model_time += msg.pop("_latency_s", 0)
            answer = (msg.get("content") or "").strip() or "I could not produce an answer."
        return answer, model_time

    def drug_facts(self, pid, n: int = 4) -> str:
        """Top repurposing candidates for this tumour (in-silico target normalisation), as exact facts."""
        svc = getattr(self.s, "drugs", None)
        if svc is None or pid not in self.s.activity.index:
            return ""
        try:
            d = svc.patient(self.s.protein_z.loc[pid], self.s.activity.loc[pid], top=n)
        except Exception:
            return ""
        if not d.get("available") or not d["candidates"]:
            return "\n- Drug repurposing: no approved drug corrects an abnormal target in this sample"
        L = [f"\n- Drug repurposing (research hypotheses, NOT treatment advice; in-silico normalisation of each approved drug's "
             f"abnormal targets, re-scored by the network classifier; {d['n_correcting']} of {d['n_drugs']} drugs correct a target here):"]
        for r in d["candidates"]:
            tg = ", ".join(f"{t['gene']} z {t['z']:+.1f}" for t in r["targets"] if t["corrected"])[:80]
            L.append(f"  {r['drug']}: effect {r['delta_logit']:+.2f} log-odds; corrects {tg}; {r['novelty']}"
                     f" ({r['lung_cancer_trials'] if r['lung_cancer_trials'] is not None else '?'} lung cancer trials)")
        return "\n".join(L)

    def patient_facts(self, pid: str) -> str:
        """Compact, exact summary of the open patient, so a small local model answers from facts instead of
        having to pick the right tools (3B models often pick the wrong one)."""
        t, L = self.tools, []
        def safe(fn, *a):
            try:
                return fn(*a)
            except Exception:  # noqa: BLE001
                return None
        ps = safe(t.get_patient_summary, pid) or {}
        L.append(f"- Sample {pid}: age {ps.get('age', 'unknown')}, sex {ps.get('sex', 'unknown')}; "
                 f"evidence streams: {', '.join(ps.get('streams_available') or []) or 'none'}")
        sc = safe(t.get_score, pid) or {}
        if sc:
            L.append(f"- Tumour likelihood score {sc.get('score')}/100, tier {sc.get('tier')}, conformal prediction set "
                     f"{sc.get('prediction_set')} (a set with both labels = uncertain)")
            sp = sc.get("stream_probability") or {}
            if sp:
                L.append("- Tumour probability per stream: " + ", ".join(f"{k} {v:.2f}" for k, v in sp.items() if v is not None))
            if sc.get("p_lusc") is not None:
                pl = float(sc["p_lusc"])
                L.append(f"- Subtype: P(squamous LSCC) = {pl:.2f} -> {'LSCC (squamous)' if pl >= 0.5 else 'LUAD (adenocarcinoma)'}")
        h = safe(t.get_histology, pid) or {}
        hs = getattr(self.s, "histology", {}).get(pid) if hasattr(self.s, "histology") else None
        if h.get("available"):
            line = (f"- H&E slide: slide tumour probability {h['slide_prob']:.2f}, {h['tumour_tile_share'] * 100:.0f}% of "
                    f"{h['n_tiles']} tiles look tumour-like")
            if hs and hs.get("p_lusc_he") is not None:
                line += f"; H&E subtype vote P(LSCC) = {hs['p_lusc_he']:.2f}"
            L.append(line)
        else:
            L.append("- H&E slide: none for this sample")
        nd = safe(t.get_network_drivers, pid) or {}
        if nd.get("available"):
            L.append("- Strongest network modules (groups of the network, NOT markers): " + "; ".join(
                f"{m['module']}{(' ' + m['title'].split(':', 1)[-1].strip()) if m.get('title') else ''} {m['score']:+.2f}"
                + (" [enriched pathways, PubMed cancer/lung cancer publications: " + ", ".join(f"{t['term']} {t['n_cancer']}/{t['n_lung']}" for t in m["literature"]) + "]"
                   if m.get("literature") else "") for m in nd["modules"])
                + f" (dysregulation higher than {nd['dysregulation_pct']:.0f}% of samples)")
        mr = safe(t.get_metabolic_report, pid, 5) or {}
        if mr.get("available"):
            mp = mr.get("marker_panel")
            if mp:
                L.append(f"- Marker panel: {mp['shifted_here']} of {mp['size']} cohort-validated lipid/metabolite markers are shifted "
                         f"beyond the normal-lung range in this sample")
            if mr.get("candidate_markers"):
                def lit(e):
                    L_ = e.get("literature")
                    if not L_:
                        return "literature not searched"
                    what = f'"{L_["term"]}"' + ("" if L_["level"] == "compound" else f" ({L_['level']})")
                    return (f"PubMed {what}: {L_['n_cancer']} cancer publications, {L_['n_lung']} lung cancer publications "
                            f"({L_['n_lung_blood']} with blood/serum/plasma)")
                L.append("- Monitoring marker candidates (single lipids/metabolites, enzyme-backed): " + "; ".join(
                    f"{e.get('name') or e['id']} {'raised' if e['activity'] > 0 else 'lowered'}"
                    + (f" (held-out AUROC {e['test_auroc']:.2f}; " if e.get("test_auroc") else " (") + lit(e) + ")"
                    for e in mr["candidate_markers"][:5]))
            if mr.get("ectopic_proteins"):
                L.append("- Strongly raised proteins not normally expressed in lung: " + ", ".join(
                    f"{d.get('name') or d['protein']} (z {d['z']:+.1f})" for d in mr["ectopic_proteins"][:4]))
        return "\n".join(L)

    def _run_tool(self, name, args, pid):
        if name == "search_knowledge":
            return self.tools.search_knowledge(str(args.get("query", "")), pid)
        if name == "get_module_info":
            return self.tools.get_module_info(pid, str(args.get("module", "")).upper().strip() or None)
        if pid is None:
            return {"error": "no patient is open"}
        fn = {"get_patient_summary": self.tools.get_patient_summary, "get_score": self.tools.get_score,
              "get_network_drivers": self.tools.get_network_drivers, "get_histology": self.tools.get_histology,
              "get_metabolic_report": self.tools.get_metabolic_report,
              "get_note_findings": self.tools.get_note_findings}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(pid)                     # patient fixed by the app, never taken from the model
        except Exception as e:  # noqa: BLE001
            return {"error": f"{name} failed: {e}"}

    def _guardrails(self, question, answer, sources):
        flags = ["read-only tools", "patient fixed by the app", "local model (no data leaves the machine)"]
        if TREATMENT_Q.search(question):
            flags.append("treatment question: model instructed not to advise")
        if TREATMENT_A.search(answer):
            flags.append("possible treatment advice detected: warning added")
            answer += "\n\n**Note:** treatment decisions belong to the treating team and the tumour board; this tool does not advise on treatment."
        if sources and not re.search(r"\[S\d+\]", answer):
            flags.append("no source cited")
        answer += "\n\n*Decision support only. Not a diagnosis.*"
        return answer, flags


def _jsonable(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)
