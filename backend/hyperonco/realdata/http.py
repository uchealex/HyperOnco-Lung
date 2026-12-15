"""HTTP helpers shared by the downloaders: retries, resumable downloads, checksums, progress."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENT = "HyperOnco-Lung/0.7 (research; contact: project owner)"


def session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET", "POST"))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = USER_AGENT
    return s


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


TRANSIENT = (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError,
             requests.exceptions.Timeout)


def _stream_once(url, dest, part, sess, chunk, quiet):
    """One attempt: continue from the .part file (HTTP Range) and append until the server stops."""
    start = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with sess.get(url, stream=True, timeout=120, headers=headers) as r:
        if r.status_code == 416:                     # range not satisfiable: the .part is already complete
            return
        r.raise_for_status()
        resume = bool(start) and r.status_code == 206
        mode = "ab" if resume else "wb"              # server ignored Range -> start over
        total = int(r.headers.get("Content-Length", 0)) + (start if resume else 0)
        got, t0 = (start if resume else 0), time.time()
        with open(part, mode) as f:
            for b in r.iter_content(chunk):
                f.write(b)
                got += len(b)
                if not quiet and total and time.time() - t0 > 2:
                    print(f"\r  {dest.name}: {got / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="")
                    t0 = time.time()
        if total and got < total:
            raise requests.exceptions.ChunkedEncodingError(f"connection closed early ({got:,} of {total:,} bytes)")


def download(url: str, dest: Path, expected_md5: str | None = None, expected_size: int | None = None,
             sess: requests.Session | None = None, chunk: int = 1 << 20, quiet: bool = False,
             retries: int = 8) -> Path:
    """Download url to dest, robust to dropped connections.

    - skips files that are already complete (size / md5 match)
    - keeps partial data in dest.part and resumes it with an HTTP Range request
    - retries transient network errors up to `retries` times, waiting longer each time
    - verifies the md5 checksum when given; a corrupt file is deleted and downloaded once more
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        if expected_md5 is None or md5sum(dest) == expected_md5:
            if not quiet:
                print(f"  already have {dest.name}")
            return dest
    sess = sess or session()
    part = dest.with_suffix(dest.suffix + ".part")
    for checksum_try in range(2):
        for attempt in range(retries + 1):
            try:
                _stream_once(url, dest, part, sess, chunk, quiet)
                break
            except TRANSIENT as e:
                if attempt == retries:
                    raise IOError(f"{dest.name}: connection kept failing after {retries} retries ({e.__class__.__name__}). "
                                  f"Run the cell again to resume from {part.stat().st_size / 1e6 if part.exists() else 0:,.0f} MB.") from e
                wait = min(60, 2 ** attempt)
                if not quiet:
                    have = part.stat().st_size / 1e6 if part.exists() else 0
                    print(f"\r  {dest.name}: connection dropped at {have:,.0f} MB; resuming in {wait}s (retry {attempt + 1}/{retries})")
                time.sleep(wait)
        if expected_md5 is None or md5sum(part) == expected_md5:
            part.replace(dest)
            if not quiet:
                print(f"\r  downloaded {dest.name} ({dest.stat().st_size / 1e6:,.1f} MB)        ")
            return dest
        part.unlink()
        if not quiet:
            print(f"  {dest.name}: checksum mismatch, downloading again from the start")
    raise IOError(f"Checksum mismatch for {dest.name} twice; the file was deleted. Run the cell again.")
