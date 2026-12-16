"""Preview web app: FastAPI JSON API + a single-page UI, served locally.

    from hyperonco.preview.server import start_preview
    url = start_preview(root)        # opens http://127.0.0.1:8765 in the browser

Everything runs on the local machine; nothing is sent anywhere.
"""
from __future__ import annotations

import threading
import time
import traceback
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

from pydantic import BaseModel

STATIC = Path(__file__).parent / "static"


class Ask(BaseModel):
    question: str
    patient_id: str | None = None


class Intake(BaseModel):
    age: float
    sex: str
    patient_id: str | None = None
    note: str | None = None
    proteomics_csv: str | None = None
    tiles_csv: str | None = None
    slide_path: str | None = None


class Outcome(BaseModel):
    outcome: str          # "tumour" | "no tumour" | "pending"
    note: str | None = None


def _num(x):
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _psi(ref, cur, bins=8):
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    if len(ref) < 10 or len(cur) < 5:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(np.clip(cur, edges[0], edges[-1]), edges)[0] / len(cur) + 1e-4
    return float(((c - r) * np.log(c / r)).sum())


def create_app(state):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, Response

    from ..agent.preview_agent import PreviewAgent
    from ..network.geometry import to_poincare_disk

    import inspect

    from . import intake as preview_intake
    from .intake import IntakeError

    app = FastAPI(title="HyperOnco Lung")
    agent = getattr(state, "agent", None) or PreviewAgent(state)          # real app: local-LLM agent
    intake_api = getattr(state, "intake_api", None) or preview_intake     # real app: real intake
    tools = getattr(agent, "tools", agent)                                 # read-only tools (drivers etc.)
    xy = to_poincare_disk(state.nodes.r.values, state.nodes.theta.values)
    disk = pd.DataFrame(xy, index=state.nodes.index, columns=["x", "y"])
    _names = getattr(state.net, "names", None)
    node_label = ([(_names.at[i, "name"] if i in _names.index and isinstance(_names.at[i, "name"], str) else i) for i in state.nodes.index]
                  if _names is not None else list(state.nodes.index))
    minfo = getattr(state.net, "module_info", {}) or {}

    def clin():                      # live view: patients added through the intake form appear immediately
        return state.cohort.clinical

    def row(pid):
        r, c = state.results[pid], clin().loc[pid]
        return {"id": pid, "age": None if pd.isna(c.age) else int(c.age), "sex": None if pd.isna(c.sex) else c.sex,
                "score": r["score"], "tier": r["tier"], "source": c.get("source", "synthetic"),
                "uncertain": len(r["prediction_set"]) == 2, "streams": r["streams_used"],
                "date": state.arrival[pid].strftime("%Y-%m-%d"), "new": c.split == "new",
                "outcome": state.outcomes.get(pid, {}).get("outcome"),
                "subtype_lean": (("LUSC" if r["p_lusc"] > 0.5 else "LUAD") if "p_lusc" in r and r["score"] >= 50 else None)}

    @app.get("/")
    def index():
        # no-cache = "always revalidate", NOT "never cache": the ETag still makes a repeat load a cheap 304.
        # Without a Cache-Control header browsers fall back to heuristic freshness (roughly 10% of the file's
        # age), so after restarting the app with a changed UI the browser kept serving the old page from disk
        # and never asked. The whole UI is this one file, so a stale copy hides every change.
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/static/plotly.min.js")
    def plotly_js():
        import plotly
        return FileResponse(Path(plotly.__file__).parent / "package_data" / "plotly.min.js",
                            media_type="application/javascript",
                            headers={"Cache-Control": "public, max-age=604800"})   # vendored, changes with the venv

    @app.get("/api/overview")
    def overview():
        ids = list(clin().index)
        rows = [row(p) for p in ids]
        df = pd.DataFrame(rows)
        df["week"] = pd.to_datetime(df.date).dt.to_period("W").dt.start_time.dt.strftime("%d %b")
        order = pd.to_datetime(df.date).dt.to_period("W").dt.start_time
        df["week"] = pd.Categorical(df["week"], categories=list(dict.fromkeys(order.sort_values().dt.strftime("%d %b"))), ordered=True)
        weekly = df.groupby(["week", "tier"], observed=True).size().unstack(fill_value=0).reindex(columns=["low", "intermediate", "high"], fill_value=0)
        return {"n_patients": len(ids), "tiers": df.tier.value_counts().to_dict(), "uncertain": int(df.uncertain.sum()),
                "scores": df.score.tolist(), "weekly": {"weeks": [str(w) for w in weekly.index], **{t: weekly[t].tolist() for t in weekly}},
                "recent": sorted(rows, key=lambda r: r["date"], reverse=True)[:8],
                "streams_coverage": {m: int(sum(m in r["streams"] for r in rows)) for m in ["network", "histology", "notes", "clinical"]},
                "built_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(state.built_at)),
                "protein_source": state.protein_source, "n_proteins": int((state.nodes.type == "protein").sum()),
                "mode": getattr(state, "mode", "preview"),
                "assistant": agent.describe() if hasattr(agent, "describe") else {"mode": "template", "model": None, "detail": ""},
                "retrieval": getattr(state.retriever, "mode", "tfidf"),
                "scored_streams": [m for m, w in zip(["network", "histology", "notes", "clinical"], state.model.fusion.coef_[0]) if w != 0],
                "fusion_mode": getattr(state.model, "fusion_mode", None),
                "histology_aligned": bool((getattr(state, "histology_stream", None) or {}).get("aligned", False))}

    @app.get("/api/patients")
    def patients():
        return sorted([row(p) for p in clin().index], key=lambda r: (not r["new"], -r["score"]))

    @app.get("/api/patient/{pid}")
    def patient(pid: str):
        if pid not in state.results:
            raise HTTPException(404, "unknown patient")
        r = state.results[pid]
        c = clin().loc[pid]
        out = {"summary": row(pid), "result": {k: (v if not isinstance(v, float) else round(v, 4)) for k, v in r.items()},
               "clinical": {"age": None if pd.isna(c.age) else int(c.age), "sex": None if pd.isna(c.sex) else c.sex},
               "outcome": state.outcomes.get(pid)}
        # network
        if pid in state.modules.index and state.modules.loc[pid].notna().any():
            act = state.activity.loc[pid]
            z = state.protein_z.loc[pid]
            node_val = pd.concat([act, z]).reindex(disk.index)
            drivers = tools.get_network_drivers(pid, n_modules=4)
            out["network"] = {
                "modules": {m: _num(v) for m, v in state.modules.loc[pid].items()},
                "dysregulation": _num(state.dysregulation.loc[pid]),
                "dysregulation_pct": drivers["dysregulation_pct"], "coverage": drivers["coverage"],
                "n_measured": drivers["n_proteins_measured"], "top": drivers["modules"],
                "titles": {m: minfo.get(m, {}).get("title") for m in state.modules.columns},
                "nodes": {"id": list(disk.index), "name": node_label, "x": disk.x.round(4).tolist(), "y": disk.y.round(4).tolist(),
                          "type": state.nodes.type.tolist(), "module": state.nodes.module.tolist(),
                          "value": [_num(v) for v in node_val.values]}}
            if hasattr(tools, "get_metabolic_report"):
                rep = tools.get_metabolic_report(pid, top=8)
                if rep.get("available"):
                    out["metabolic"] = rep
        h = state.histology[pid]
        if h is not None:
            t = state.cohort.tiles[pid]
            out["histology"] = {"slide_prob": h["slide_prob"], "tumour_tile_share": h["tumour_tile_share"],
                                "n_tiles": h["n_tiles"], "rows": int(t.row.max()) + 1, "cols": int(t.col.max()) + 1,
                                "tiles": {"row": t.row.tolist(), "col": t.col.tolist(),
                                "prob": (1 / (1 + np.exp(-t.tumour_logit))).round(3).tolist(),
                                "attention": np.round(h["attention"] / h["attention"].max(), 3).tolist()}}
        n = state.notes[pid]
        if n is not None:
            out["note"] = {"original": n["original"], "redacted": n["redacted"], "removed": n["removed"],
                           "features": {k: _num(v) for k, v in n["features"].items()}, "spans": n["spans"],
                           "scored": "notes" not in r.get("not_scored", []),
                           "extraction": ({"method": n["llm"]["method"], "error": n["llm"]["error"],
                                           "disagree": [k for k, d in n["llm"]["detail"].items() if not d["agree"]]}
                                          if n.get("llm") else {"method": "rules"})}
        return out

    def _module_literature(m):
        bio = getattr(state, "biology", None)
        return bio.module_literature(m) if bio is not None and getattr(bio, "literature", None) else None

    @app.get("/api/patient/{pid}/drugs")
    def patient_drugs(pid: str, top: int = 25):
        if pid not in state.results:
            raise HTTPException(404, "unknown patient")
        svc = getattr(state, "drugs", None)
        if svc is None:
            return {"available": False, "reason": "drug repurposing table not built (scripts/build_drug_repurposing.py)"}
        if pid not in state.activity.index:
            return {"available": False, "reason": "no proteomics for this sample"}
        return _finite(svc.patient(state.protein_z.loc[pid], state.activity.loc[pid], top=min(max(top, 5), 60)))

    @app.get("/api/network")
    def network():
        n = state.nodes
        mods = []
        for m, g in n.groupby("module"):
            ang = np.angle(np.exp(1j * g.theta).mean())
            mods.append({"module": m, "x": float(1.1 * np.cos(ang)), "y": float(1.1 * np.sin(ang)),
                         "n_lipid": int((g.type == "lipid").sum()), "n_metabolite": int((g.type == "metabolite").sum()),
                         "n_protein": int((g.type == "protein").sum()), "hubs": list(g.sort_values("r").index[:5]),
                         **{k: minfo.get(m, {}).get(k) for k in ("title", "area", "pathways", "lipid_classes",
                                                                  "lipid_composition", "example_metabolites", "n_significant_pathways")},
                         "literature": _module_literature(m)})
        mean_mod = state.modules.mean().round(3).to_dict()
        lab = clin().label
        diff = (state.modules.loc[lab[lab == 1].index].mean() - state.modules.loc[lab[lab == 0].index].mean()).round(3).to_dict()
        return {"nodes": {"id": list(disk.index), "name": node_label, "x": disk.x.round(4).tolist(), "y": disk.y.round(4).tolist(),
                          "type": n.type.tolist(), "module": n.module.tolist(), "r": n.r.round(3).tolist()},
                "modules": sorted(mods, key=lambda d: int(d["module"][1:])), "mean_module_score": mean_mod,
                "tumour_minus_normal": diff, "fit": _finite(state.net.fit_info)}

    @app.post("/api/chat")
    def chat(a: Ask):
        if a.patient_id and a.patient_id not in state.results:
            raise HTTPException(404, "unknown patient")
        return agent.ask(a.question, a.patient_id)

    @app.get("/api/example")
    def example(kind: str = "tumour"):
        return intake_api.example_inputs(state, kind=kind)

    @app.get("/api/intake/progress")
    def intake_progress():
        """Polled by the UI while its POST /api/intake is still in flight (slide encoding takes minutes)."""
        from ..progress import snapshot
        return snapshot()

    @app.post("/api/intake")
    def intake(i: Intake):
        kw = dict(note=i.note, proteomics_csv=i.proteomics_csv, tiles_csv=i.tiles_csv, patient_id=i.patient_id)
        if "slide_path" in inspect.signature(intake_api.add_patient).parameters:
            kw["slide_path"] = i.slide_path
        elif i.slide_path:
            raise HTTPException(422, "Slide paths are only supported in the real-data app.")
        try:
            return intake_api.add_patient(state, i.age, i.sex, **kw)
        except IntakeError as e:
            raise HTTPException(422, str(e))
        except Exception as e:                       # noqa: BLE001
            # Starlette's default 500 body is the plain text "Internal Server Error", which the UI then
            # tries to JSON.parse. Return the failure as JSON so the user sees it; full trace to the log.
            traceback.print_exc()
            raise HTTPException(500, f"Scoring failed: {e.__class__.__name__}: {e}")

    @app.post("/api/patient/{pid}/outcome")
    def outcome(pid: str, o: Outcome):
        if pid not in state.results:
            raise HTTPException(404, "unknown patient")
        if o.outcome not in ("tumour", "no tumour", "pending"):
            raise HTTPException(422, "outcome must be 'tumour', 'no tumour' or 'pending'")
        state.outcomes[pid] = {"outcome": o.outcome, "note": o.note, "time": time.strftime("%Y-%m-%d %H:%M")}
        state.audit.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "patient_id": pid,
                            "question": f"[confirmed diagnosis recorded: {o.outcome}]", "intent": "outcome",
                            "latency_ms": 0, "tools": []})
        return state.outcomes[pid]

    @app.get("/api/monitoring")
    def monitoring():
        m = state.model.metrics
        cl = clin()
        held = cl.index[cl.split.isin(["calibration", "test"])]
        p = np.array([state.results[i]["probability"] for i in held])
        y = cl.label[held].values
        bins = np.linspace(0, 1, 6)
        idx = np.clip(np.digitize(p, bins) - 1, 0, 4)
        calib = [{"pred": float(p[idx == b].mean()), "obs": float(y[idx == b].mean()), "n": int((idx == b).sum())}
                 for b in range(5) if (idx == b).sum() > 0]
        arr = pd.Series(state.arrival)
        recent = arr[arr >= arr.max() - pd.Timedelta(days=28)].index
        ref = cl.index[cl.split == "train"]
        feats = {"Age": state.X["clinical"]["age"], "Pack-years (note)": state.X["notes"]["pack_years"],
                 "Nodule size (note)": state.X["notes"]["nodule_mm"], "Slide evidence": state.X["histology"]["slide_logit"],
                 "Dysregulation index": state.dysregulation}
        drift = [{"feature": k, "psi": _num(_psi(v.reindex(ref), v.reindex(recent)))} for k, v in feats.items()]
        confirmed = [{"patient_id": pid, "score": state.results[pid]["score"], "tier": state.results[pid]["tier"],
                      "outcome": o["outcome"], "time": o["time"],
                      "agrees": None if o["outcome"] == "pending" else
                      ((state.results[pid]["score"] >= 50) == (o["outcome"] == "tumour"))}
                     for pid, o in state.outcomes.items()]
        # How far the held-out numbers can be trusted: error rate + exact CI, and the decision margin.
        # Test split only - calibration was used to fit the fusion and the conformal threshold.
        from ..scoring.fusion import STREAMS
        from ..scoring.reliability import decision_quality
        test = cl.index[cl.split == "test"]
        yt = cl.label[test].values
        rel = {"fused": decision_quality(yt, [state.results[i]["probability"] for i in test])}
        for s in STREAMS:
            ps = [(state.results[i].get("stream_probability") or {}).get(s) for i in test]
            ps = [np.nan if v is None else v for v in ps]
            q = decision_quality(yt, ps)
            if q is not None:
                rel[s] = q
        return {"confirmed": confirmed[::-1], "reliability": _finite(rel),
                "auroc": {k.replace("test_auroc_", ""): v for k, v in m.items() if k.startswith("test_auroc_")},
                "n_test": m["n_test"], "coverage": m["conformal_coverage"], "target_coverage": 1 - state.model.alpha,
                "calibration": calib, "drift": drift, "audit": state.audit[-50:][::-1],
                "assistant": {"questions": len(state.audit),
                              "median_latency_ms": float(np.median([a["latency_ms"] for a in state.audit])) if state.audit else None},
                "fusion_weights": dict(zip(["network", "histology", "notes", "clinical"], state.model.fusion.coef_[0].round(3).tolist()))}

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    return app


_server = {}


def _finite(o):
    """Replace NaN / inf (not valid JSON) with None, recursively."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def start_preview(state_or_root, port: int = 8765, open_browser: bool = True) -> str:
    """Start the preview in a background thread (safe to call from Jupyter). Returns the URL."""
    import uvicorn

    from .state import build_state
    state = build_state(state_or_root) if isinstance(state_or_root, (str, Path)) else state_or_root
    stop_preview()
    config = uvicorn.Config(create_app(state), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    _server["server"], _server["thread"] = server, th
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        webbrowser.open(url)
    return url


def stop_preview():
    s = _server.pop("server", None)
    if s is not None:
        s.should_exit = True
        _server.pop("thread").join(timeout=5)
