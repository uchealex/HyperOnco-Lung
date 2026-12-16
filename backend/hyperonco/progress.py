"""Progress of the one long step in the app: encoding a new patient's slide.

Scoring a slide is ~300 tiles through Phikon (ViT-B) on CPU, which takes minutes on a laptop. The UI
polls `snapshot()` while its POST /api/intake is still in flight, so the user sees tiles done, a
percentage and an estimate instead of a page that looks hung.

Deliberately a single global slot, not a job registry: intake is one-at-a-time here (the encoder
saturates every core), so a second concurrent scoring run would be slower than useless.
"""
from __future__ import annotations

import threading
import time

_lock = threading.Lock()
_state: dict = {"active": False}


def start(what: str, total: int) -> None:
    with _lock:
        _state.clear()
        _state.update({"active": True, "what": what, "done": 0, "total": int(total), "t0": time.time()})


def update(done: int) -> None:
    with _lock:
        if _state.get("active"):
            _state["done"] = int(done)


def finish() -> None:
    with _lock:
        _state.clear()
        _state["active"] = False


def snapshot() -> dict:
    """What the UI polls: counts plus a seconds-remaining estimate from the rate so far."""
    with _lock:
        if not _state.get("active"):
            return {"active": False}
        done, total, t0 = _state["done"], _state["total"], _state["t0"]
        elapsed = time.time() - t0
        eta = (elapsed / done) * (total - done) if done > 0 else None
        return {"active": True, "what": _state["what"], "done": done, "total": total,
                "percent": round(100 * done / total, 1) if total else 0.0,
                "elapsed_s": round(elapsed, 1), "eta_s": round(eta, 1) if eta is not None else None}
