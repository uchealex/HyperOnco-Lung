"""Local language models through Ollama (https://ollama.com). Nothing leaves the machine.

Install once:
    1. install Ollama (ollama.com/download), start it (it listens on http://localhost:11434)
    2. ollama pull llama3.2:3b          # chat model with tool calling; sized for a 4-core laptop CPU
                                        # (llama3.1:8b answers better but took ~15 min per question here)
    3. ollama pull nomic-embed-text     # embedding model for retrieval (RAG)

Settings can be overridden with environment variables:
    HYPERONCO_OLLAMA_URL   (default http://localhost:11434)
    HYPERONCO_CHAT_MODEL   (default llama3.2:3b)
    HYPERONCO_EMBED_MODEL  (default nomic-embed-text)
    HYPERONCO_NUM_CTX      (default 8192 tokens of context per request)
    HYPERONCO_LLM_TIMEOUT  (default 600 s per model call; an 8B model on a CPU needs minutes for long prompts)
    HYPERONCO_KEEP_ALIVE   (default 60m: how long Ollama keeps the chat model loaded between questions)
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import requests


@dataclass
class OllamaClient:
    url: str = field(default_factory=lambda: os.environ.get("HYPERONCO_OLLAMA_URL", "http://localhost:11434"))
    chat_model: str = field(default_factory=lambda: os.environ.get("HYPERONCO_CHAT_MODEL", "llama3.2:3b"))
    embed_model: str = field(default_factory=lambda: os.environ.get("HYPERONCO_EMBED_MODEL", "nomic-embed-text"))
    timeout: float = field(default_factory=lambda: float(os.environ.get("HYPERONCO_LLM_TIMEOUT", "600")))
    keep_alive: str = field(default_factory=lambda: os.environ.get("HYPERONCO_KEEP_ALIVE", "60m"))
    # context window in tokens; Ollama's default is small and silently truncates long prompts
    num_ctx: int = field(default_factory=lambda: int(os.environ.get("HYPERONCO_NUM_CTX", "8192")))

    # ------------------------------------------------------------------ status
    def models(self) -> list[str]:
        r = requests.get(f"{self.url}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def status(self) -> dict:
        """Which models are usable right now. Never raises."""
        try:
            names = self.models()
        except Exception as e:  # noqa: BLE001
            return {"server": False, "chat": False, "embed": False, "error": f"Ollama not reachable at {self.url} ({e.__class__.__name__})"}
        # "nomic-embed-text" matches any tag of it; "llama3.2:3b" must match exactly
        has = lambda m: m in names or (":" not in m and any(n.split(":")[0] == m for n in names))
        return {"server": True, "chat": has(self.chat_model), "embed": has(self.embed_model), "installed": names,
                "chat_model": self.chat_model, "embed_model": self.embed_model}

    def warm_up(self) -> None:
        """Load the chat model into memory now (in the background), so the first question does not wait for it."""
        import threading

        def go():
            try:
                requests.post(f"{self.url}/api/chat", json={"model": self.chat_model, "messages": [], "keep_alive": self.keep_alive},
                              timeout=self.timeout)
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=go, daemon=True).start()

    # ------------------------------------------------------------------ chat
    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False,
             temperature: float = 0.1) -> dict:
        """One chat turn. Returns the assistant message dict (content, optional tool_calls)."""
        body = {"model": self.chat_model, "messages": messages, "stream": False,
                "keep_alive": self.keep_alive, "options": {"temperature": temperature, "num_ctx": self.num_ctx}}
        if tools:
            body["tools"] = tools
        if json_mode:
            body["format"] = "json"
        t0 = time.time()
        r = requests.post(f"{self.url}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        msg = r.json().get("message", {})
        msg["_latency_s"] = round(time.time() - t0, 2)
        for tc in msg.get("tool_calls") or []:          # some versions return arguments as a JSON string
            fn = tc.get("function", {})
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"])
                except json.JSONDecodeError:
                    fn["arguments"] = {}
        return msg

    def json_chat(self, system: str, user: str) -> dict:
        """Ask for a JSON object; returns {} if the model's reply isn't valid JSON."""
        msg = self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], json_mode=True, temperature=0)
        try:
            out = json.loads(msg.get("content") or "{}")
            return out if isinstance(out, dict) else {}
        except json.JSONDecodeError:
            return {}

    # ------------------------------------------------------------------ embeddings
    def embed(self, texts: list[str], batch: int = 32) -> np.ndarray:
        """Unit-normalised embedding vectors, one row per text."""
        vecs = []
        for i in range(0, len(texts), batch):
            part = texts[i:i + batch]
            r = requests.post(f"{self.url}/api/embed", json={"model": self.embed_model, "input": part}, timeout=self.timeout)
            if r.status_code == 404:          # older Ollama: one text per call
                for t in part:
                    r1 = requests.post(f"{self.url}/api/embeddings", json={"model": self.embed_model, "prompt": t}, timeout=self.timeout)
                    r1.raise_for_status()
                    vecs.append(r1.json()["embedding"])
                continue
            r.raise_for_status()
            vecs += r.json()["embeddings"]
        v = np.asarray(vecs, dtype=float)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
