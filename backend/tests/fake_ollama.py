"""A tiny stand-in for the Ollama HTTP API (tags, chat with tool calls, JSON mode, embed), for offline tests."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np


def _vec(text, dim=64):
    v = np.zeros(dim)
    for w in re.findall(r"[a-z]{3,}", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    return (v / (np.linalg.norm(v) or 1)).tolist()


class Handler(BaseHTTPRequestHandler):
    log_message = lambda *a: None
    chat_log: list = []

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            return self._send({"models": [{"name": "llama3.2:3b"}, {"name": "nomic-embed-text:latest"}]})
        self._send({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            return self._send({"embeddings": [_vec(t) for t in body["input"]]})
        if self.path == "/api/chat":
            Handler.chat_log.append(body)
            msgs = body["messages"]
            if not msgs:                                   # warm-up call: load the model, no answer
                return self._send({"message": {"role": "assistant", "content": ""}})
            if body.get("format") == "json":
                note = msgs[-1]["content"].lower()
                m = re.search(r"(\d+)\s*pack", note); n = re.search(r"(\d+)\s*mm", note)
                return self._send({"message": {"role": "assistant", "content": json.dumps({
                    "pack_years": int(m.group(1)) if m else None, "nodule_mm": int(n.group(1)) if n else None,
                    "spiculated": int("spicul" in note), "haemoptysis": int("haemoptysis" in note), "weight_loss": 0,
                    "cough": int("cough" in note), "dyspnoea": 0, "chest_pain": 0, "copd": int("copd" in note)})}})
            tool_msgs = [m for m in msgs if m["role"] == "tool"]
            names = [t["function"]["name"] for t in body.get("tools", [])]
            if not tool_msgs and "get_score" in names:
                calls = [{"function": {"name": "get_score", "arguments": {}}}]
                if "network" in msgs[-1]["content"].lower() or "protein" in msgs[-1]["content"].lower():
                    calls.append({"function": {"name": "get_network_drivers", "arguments": "{}"}})   # string args, like some versions
                return self._send({"message": {"role": "assistant", "content": "", "tool_calls": calls}})
            facts = " ".join(m["content"][:200] for m in tool_msgs)
            score = re.search(r'"score": (\d+)', facts)
            text = f"The score is {score.group(1) if score else 'unknown'} based on the tool results [S1]."
            if "operate" in msgs[1]["content"].lower() if len(msgs) > 1 else False:
                text += " I recommend surgery."           # to exercise the guardrail
            return self._send({"message": {"role": "assistant", "content": text}})
        self._send({"error": "not found"}, 404)


def start(port=11500):
    srv = HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"
