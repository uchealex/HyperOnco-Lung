"""A flag file that says "the assistant is answering", so background CPU jobs (slide encoding) can step aside.

On a 4-core laptop the local LLM and the tile encoder share physical cores (hyperthreads); `nice` does not
stop the encoder from halving the LLM's speed. The app sets the flag around each answer; the encoder
waits between tile batches while it is set. A flag older than STALE_S (app crashed mid-answer) is ignored.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

FLAG = Path(os.environ.get("HYPERONCO_BUSY_FLAG", Path(__file__).resolve().parents[2] / "data" / ".assistant_busy"))
STALE_S = 900


def assistant_busy() -> bool:
    try:
        return time.time() - FLAG.stat().st_mtime < STALE_S
    except OSError:
        return False


@contextmanager
def answering():
    try:
        FLAG.parent.mkdir(parents=True, exist_ok=True)
        FLAG.touch()
    except OSError:
        pass
    try:
        yield
    finally:
        try:
            FLAG.unlink()
        except OSError:
            pass


def wait_while_assistant_busy(poll_s: float = 2.0) -> None:
    while assistant_busy():
        time.sleep(poll_s)
