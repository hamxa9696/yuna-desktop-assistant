"""Saved-reading library ("never re-read", HARDWARE-DESIGN action 4).

The engine's reading of prompt beginnings that Atlas sends again and again (system prompt + tool list; task +
file materials) is kept as slot files on the SSD and found again by a hash of the text. Loading one costs about
0.07 ms per word instead of 80 ms of reading. Off unless ATLAS_KV_LIB=1 (atlas/config.py).

The engine itself stays the judge of what a slot holds (it compares tokens before it re-uses anything), so a
wrong guess in here can cost time but never a wrong answer. The library only ever removes files it wrote itself
(lib-*.bin, listed in library.json), least recently used first, to stay under its size cap.
"""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

SYSTEM_START, TURN_END = "<|im_start|>system\n", "<|im_end|>\n"


def common(a: str, b: str) -> int:
    """Length of the beginning two texts share."""
    n, lo, hi = min(len(a), len(b)), 0, 0
    if a[:n] == b[:n]:
        return n
    hi = n
    while lo < hi:                          # binary search for the first difference
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


_OPEN, _OPEN_LOCK = {}, threading.Lock()


def open_library(folder, cap_mb: float = 2048):
    """The one library of a folder in this process. The brain and the reflex engine share it: two separate
    copies would overwrite each other's index."""
    key = (str(Path(folder)), float(cap_mb))
    with _OPEN_LOCK:
        if key not in _OPEN:
            _OPEN[key] = Library(folder, cap_mb)
        return _OPEN[key]


def _locked(method):
    def wrapper(self, *a, **kw):
        with self.lock:
            return method(self, *a, **kw)
    wrapper.__name__, wrapper.__doc__ = method.__name__, method.__doc__
    return wrapper


class Library:
    def __init__(self, folder, cap_mb: float = 2048, min_chars: int = 600, min_gain: int = 200, remember: int = 8):
        self.dir, self.cap = Path(folder), int(cap_mb * 2 ** 20)
        self.min_chars, self.min_gain, self.keep = min_chars, min_gain, remember
        self.index = self.dir / "library.json"
        self.lock = threading.RLock()            # the engines of one run use the library from several threads
        self.recent, self.failed = {}, set()     # per engine set-up: earlier prompts; beginnings that could not be saved
        self.strikes = {}                        # per engine set-up: saves that failed in a row (2 = stop trying)
        self.stats = {"restored": 0, "saved": 0, "evicted": 0, "dropped": 0}
        self.entries = self._load()

    # ---------- the index ----------
    @staticmethod
    def key(sig: str, text: str) -> str:
        return hashlib.sha256((sig + "\0" + text).encode("utf-8", "surrogatepass")).hexdigest()[:24]

    def _load(self) -> dict:
        try:
            rows = json.loads(self.index.read_text(encoding="utf-8"))["entries"]
            return {k: e for k, e in rows.items() if (self.dir / e["file"]).is_file() and e["file"].startswith("lib-")}
        except Exception:
            return {}

    def _save(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.index.with_name(self.index.name + ".tmp")
            tmp.write_text(json.dumps({"version": 1, "entries": self.entries}, indent=1), encoding="utf-8")
            os.replace(tmp, self.index)
        except OSError:
            pass

    def bytes(self) -> int:
        return sum(e["bytes"] for e in self.entries.values())

    # ---------- finding ----------
    @_locked
    def find(self, sig: str, prompt: str):
        """The longest saved beginning of this prompt (made with the same engine set-up), or None."""
        for chars in sorted({e["chars"] for e in self.entries.values() if e["sig"] == sig}, reverse=True):
            if chars <= len(prompt):
                e = self.entries.get(self.key(sig, prompt[:chars]))
                if e and e["chars"] == chars and e["sig"] == sig and (self.dir / e["file"]).is_file():
                    return e
        return None

    @_locked
    def used(self, e) -> None:
        e["used"], e["hits"] = time.time(), e.get("hits", 0) + 1
        self.stats["restored"] += 1
        self._save()

    @_locked
    def drop(self, e) -> None:
        """Forget an entry whose file the engine would not load (other options, damaged)."""
        k = next((k for k, v in self.entries.items() if v is e or v.get("file") == e.get("file")), None)
        if k:
            self._remove(k)
            self.stats["dropped"] += 1
            self._save()

    def _remove(self, k) -> None:
        e = self.entries.pop(k)
        f = self.dir / e["file"]
        if e["file"].startswith("lib-") and f.is_file():        # only ever a file this library wrote
            try:
                f.unlink()
            except OSError:
                pass

    # ---------- learning ----------
    @_locked
    def worth_saving(self, sig: str, prompt: str, have: int = 0) -> int:
        """How much of the start of this prompt should be saved now (0 = nothing): the system block the first
        time it is seen, or the longest beginning it shares with an earlier prompt (= sent twice). `have` is the
        length of the longest beginning already in the library; a new entry must add a good piece to it."""
        if self.strikes.get(sig, 0) >= 2:        # this engine cannot save (no room, drafter state...): stop asking
            return 0
        cuts = set()
        end = prompt.find(TURN_END)
        if prompt.startswith(SYSTEM_START) and end > 0:
            cuts.add(end + len(TURN_END))
        for old in self.recent.get(sig, ()):
            cuts.add(prompt.rfind("\n", 0, common(prompt, old)) + 1)      # back to a line start: a clean cut
        for n in sorted(cuts, reverse=True):
            if n < self.min_chars or n < have + max(self.min_gain, n // 4):
                continue
            k = self.key(sig, prompt[:n])
            if k not in self.entries and k not in self.failed:
                return n
        return 0

    @_locked
    def save_failed(self, sig: str, text: str) -> None:
        self.failed.add(self.key(sig, text))
        self.strikes[sig] = self.strikes.get(sig, 0) + 1

    @_locked
    def remember(self, sig: str, prompt: str) -> None:
        self.recent[sig] = ([prompt] + [p for p in self.recent.get(sig, ()) if p != prompt])[:self.keep]

    def filename(self, engine: str, sig: str, text: str) -> str:
        return f"lib-{engine}-{self.key(sig, text)}.bin"

    @_locked
    def add(self, sig: str, text: str, file: str) -> None:
        """Record a slot file the engine has just written, then evict the least recently used entries beyond the cap."""
        k = self.key(sig, text)
        try:
            size = (self.dir / file).stat().st_size
        except OSError:
            self.save_failed(sig, text)
            return
        self.strikes[sig] = 0
        now = time.time()
        self.entries[k] = {"file": file, "sig": sig, "chars": len(text), "bytes": size, "created": now, "used": now,
                           "hits": 0, "head": text[:60]}
        self.stats["saved"] += 1
        while self.bytes() > self.cap and len(self.entries) > 1:
            oldest = min((x for x in self.entries if x != k), key=lambda x: self.entries[x]["used"])
            self._remove(oldest)
            self.stats["evicted"] += 1
        self._save()
