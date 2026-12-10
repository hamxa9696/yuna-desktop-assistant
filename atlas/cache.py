"""The organised SSD cache (feature "cache", off by default): one SQLite index, data/cache/index.db, blobs under data/cache/blobs/.

Every row belongs to an engine fingerprint F (Engine.fingerprint(): model file, -c/-ctk/-ctv/-fa/-md, build, prompt format):
a row made under another F is never used. Kinds:
  prefix  a saved reading (slot file) of a prompt prefix: [system] and [system + materials]. key = sha(F + exact text);
          the row lists the content hashes of the files the prefix contains.
  facts   what an extraction found (the ledger's facts, the figures' formulas, the rows' choice), reused across tasks.
          key = (extractor name + version, the materials, what the extraction was asked); value = the model's reply.
  piece   a finished output text with its check results. key = (normalised request, input file hashes, feature set, F, path,
          day). Stored only when every check passed (or the owner approved it).
(Crystals and seen-before answers stay where they are: they sit above the cache in the ladder.)
Invalidation: a file whose content changed invalidates every row that contains it (stat mtime + size first, hash only when
those changed). Size cap for prefix blobs (default 2 GB): the row with the lowest hits x seconds_saved / bytes goes first.
Only files this module wrote under its own folder are ever removed. `python -m atlas --cache-stats` shows the numbers.
"""
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, key TEXT NOT NULL,
  fp TEXT NOT NULL DEFAULT '', file TEXT NOT NULL DEFAULT '', value TEXT NOT NULL DEFAULT '', bytes INTEGER NOT NULL DEFAULT 0,
  seconds REAL NOT NULL DEFAULT 0, created REAL, used REAL, hits INTEGER NOT NULL DEFAULT 0, saved REAL NOT NULL DEFAULT 0,
  UNIQUE(kind, key));
CREATE TABLE IF NOT EXISTS deps (entry INTEGER NOT NULL, path TEXT NOT NULL, sha TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS deps_path ON deps(path);
CREATE INDEX IF NOT EXISTS deps_entry ON deps(entry);
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, mtime_ns INTEGER, size INTEGER, sha TEXT);
CREATE TABLE IF NOT EXISTS stats (kind TEXT PRIMARY KEY, hits INTEGER NOT NULL DEFAULT 0, misses INTEGER NOT NULL DEFAULT 0,
  seconds REAL NOT NULL DEFAULT 0);
"""
KINDS = ("prefix", "facts", "piece")


def sha(text) -> str:
    return hashlib.sha256(text if isinstance(text, bytes) else str(text).encode("utf-8")).hexdigest()


def normalise(request: str) -> str:
    return re.sub(r"\s+", " ", request.strip().lower()).rstrip(".!?")


class Cache:
    def __init__(self, root=None, cap_mb=None):
        self.root = Path(config.CACHE_DIR if root is None else root)
        self.blobs = self.root / "blobs"
        self.cap = int((config.CACHE_MB if cap_mb is None else cap_mb) * 2 ** 20)
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(self.root / "index.db"), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock:
            self.db.executescript(SCHEMA)
            self.db.commit()

    def close(self):
        with self.lock:
            self.db.close()

    # ------------------------------------------------------------ files and invalidation
    def file_sha(self, path):
        """Content hash of a file; None when it does not exist. Looks at mtime + size first and hashes only when they changed."""
        p = str(path)
        try:
            st = os.stat(p)
        except OSError:
            return None
        with self.lock:
            row = self.db.execute("SELECT mtime_ns, size, sha FROM files WHERE path=?", (p,)).fetchone()
            if row and row["mtime_ns"] == st.st_mtime_ns and row["size"] == st.st_size:
                return row["sha"]
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            self.db.execute("INSERT OR REPLACE INTO files(path, mtime_ns, size, sha) VALUES (?,?,?,?)",
                            (p, st.st_mtime_ns, st.st_size, h.hexdigest()))
            self.db.commit()
            return h.hexdigest()

    def _deps_ok(self, entry_id) -> bool:
        for d in self.db.execute("SELECT path, sha FROM deps WHERE entry=?", (entry_id,)).fetchall():
            if self.file_sha(d["path"]) != d["sha"]:
                return False
        return True

    def sweep(self) -> int:
        """Look at every file any row contains; delete the rows of files that changed or are gone. -> rows removed."""
        removed = 0
        with self.lock:
            for r in self.db.execute("SELECT DISTINCT path FROM deps").fetchall():
                now = self.file_sha(r["path"])
                bad = self.db.execute("SELECT DISTINCT entry FROM deps WHERE path=? AND sha IS NOT ?", (r["path"], now)).fetchall()
                for b in bad:
                    self._delete(b["entry"])
                    removed += 1
        return removed

    # ------------------------------------------------------------ rows
    def get(self, kind, key, fp=""):
        """The row or None. Another fingerprint, a changed file or a missing blob is a miss (a stale row is deleted)."""
        with self.lock:
            row = self.db.execute("SELECT * FROM entries WHERE kind=? AND key=?", (kind, key)).fetchone()
            ok = bool(row) and row["fp"] == fp
            if ok and not self._deps_ok(row["id"]):
                self._delete(row["id"])
                ok = False
            if ok and row["file"] and not (self.blobs / row["file"]).is_file():
                self._delete(row["id"])
                ok = False
            if not ok:
                self._count(kind, misses=1)
            return dict(row) if ok else None

    def put(self, kind, key, fp="", value="", file="", deps=(), seconds=0.0):
        """Add (or replace) a row. `deps` = [(path, content sha)]. `file` = name of a blob already inside blobs/."""
        size = (self.blobs / file).stat().st_size if file and (self.blobs / file).is_file() else len(value.encode("utf-8"))
        now = time.time()
        with self.lock:
            old = self.db.execute("SELECT id FROM entries WHERE kind=? AND key=?", (kind, key)).fetchone()
            if old:
                self._delete(old["id"], keep_file=file)
            cur = self.db.execute("INSERT INTO entries(kind, key, fp, file, value, bytes, seconds, created, used) VALUES (?,?,?,?,?,?,?,?,?)",
                                  (kind, key, fp, file, value, size, float(seconds), now, now))
            self.db.executemany("INSERT INTO deps(entry, path, sha) VALUES (?,?,?)",
                                [(cur.lastrowid, str(p), s) for p, s in dict.fromkeys((str(p), s) for p, s in deps)])
            self.db.commit()
            if kind == "prefix":
                self.evict(keep=cur.lastrowid)
            return cur.lastrowid

    def hit(self, row, seconds_saved=None):
        s = row["seconds"] if seconds_saved is None else seconds_saved
        with self.lock:
            self.db.execute("UPDATE entries SET hits=hits+1, saved=saved+?, used=? WHERE id=?", (float(s), time.time(), row["id"]))
            self._count(row["kind"], hits=1, seconds=float(s))

    def _count(self, kind, hits=0, misses=0, seconds=0.0):
        self.db.execute("INSERT OR IGNORE INTO stats(kind) VALUES (?)", (kind,))
        self.db.execute("UPDATE stats SET hits=hits+?, misses=misses+?, seconds=seconds+? WHERE kind=?", (hits, misses, seconds, kind))
        self.db.commit()

    def _delete(self, entry_id, keep_file=""):
        row = self.db.execute("SELECT file FROM entries WHERE id=?", (entry_id,)).fetchone()
        self.db.execute("DELETE FROM deps WHERE entry=?", (entry_id,))
        self.db.execute("DELETE FROM entries WHERE id=?", (entry_id,))
        self.db.commit()
        if row and row["file"] and row["file"] != keep_file:
            try:
                (self.blobs / row["file"]).unlink()             # a blob this module made
            except OSError:
                pass

    def delete(self, entry_id):
        with self.lock:
            self._delete(entry_id)

    def invalidate_path(self, path) -> int:
        with self.lock:
            ids = [r["entry"] for r in self.db.execute("SELECT DISTINCT entry FROM deps WHERE path=?", (str(path),)).fetchall()]
            for i in ids:
                self._delete(i)
            return len(ids)

    # ------------------------------------------------------------ size cap
    def prefix_bytes(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COALESCE(SUM(bytes),0) FROM entries WHERE kind='prefix'").fetchone()[0]

    def evict(self, keep=None) -> int:
        """Keep the prefix blobs under the cap: the lowest hits x seconds_saved / bytes goes first (ties: least recently used).
        The row just added (`keep`) stays unless it alone is larger than the cap."""
        gone = 0
        with self.lock:
            while self.prefix_bytes() > self.cap:
                rows = self.db.execute("SELECT id, bytes, hits, saved, used FROM entries WHERE kind='prefix'").fetchall()
                cand = [r for r in rows if r["id"] != keep] or rows
                if not cand:
                    break
                worst = min(cand, key=lambda r: (r["hits"] * (r["saved"] / max(r["hits"], 1)) / max(r["bytes"], 1), r["used"]))
                self._delete(worst["id"])
                gone += 1
        return gone

    # ------------------------------------------------------------ blobs
    def new_blob_name(self) -> str:
        return f"prefix-{uuid.uuid4().hex[:16]}.bin"

    def adopt(self, src, name) -> bool:
        """Move a file the engine saved (in its slot-save folder) into blobs/ under `name`."""
        try:
            os.replace(str(src), str(self.blobs / name))
            return True
        except OSError:
            try:
                shutil.move(str(src), str(self.blobs / name))
                return True
            except OSError:
                return False

    def stage(self, name, dest) -> None:
        """Make a blob visible to the engine at `dest` (its slot-save folder): a hard link, or a copy."""
        try:
            os.link(str(self.blobs / name), str(dest))
        except OSError:
            shutil.copy2(str(self.blobs / name), str(dest))

    # ------------------------------------------------------------ numbers
    def stats(self) -> dict:
        with self.lock:
            out = {k: {"entries": 0, "bytes": 0, "hits": 0, "misses": 0, "seconds_saved": 0.0} for k in KINDS}
            for r in self.db.execute("SELECT kind, COUNT(*) n, COALESCE(SUM(bytes),0) b FROM entries GROUP BY kind").fetchall():
                out.setdefault(r["kind"], {"entries": 0, "bytes": 0, "hits": 0, "misses": 0, "seconds_saved": 0.0}).update(
                    entries=r["n"], bytes=r["b"])
            for r in self.db.execute("SELECT kind, hits, misses, seconds FROM stats").fetchall():
                out.setdefault(r["kind"], {"entries": 0, "bytes": 0, "hits": 0, "misses": 0, "seconds_saved": 0.0}).update(
                    hits=r["hits"], misses=r["misses"], seconds_saved=round(r["seconds"], 1))
            return out

    def report(self) -> str:
        st = self.stats()
        lines = [f"Atlas cache: {self.root}  (cap for prefix blobs {self.cap / 2 ** 20:.0f} MB)",
                 f"{'kind':8} {'entries':>8} {'size MB':>9} {'hits':>6} {'misses':>7} {'seconds saved':>14}"]
        for kind, v in st.items():
            lines.append(f"{kind:8} {v['entries']:8d} {v['bytes'] / 2 ** 20:9.1f} {v['hits']:6d} {v['misses']:7d} {v['seconds_saved']:14.1f}")
        total = sum(v["seconds_saved"] for v in st.values())
        lines.append(f"total seconds saved: {total:.1f}")
        return "\n".join(lines)


# ---------------------------------------------------------------- helpers used by the ladder
def facts_key(extractor: str, version: str, materials: str, request: str = "", extra: str = "") -> str:
    return sha(json.dumps([extractor, version, sha(materials), normalise(request), extra]))


def piece_key(request: str, inputs: dict, features, sampling: str, path: str, day: str) -> str:
    return sha(json.dumps([normalise(request), sorted(inputs.items()), sorted(features), sampling, path, day]))


def prime_prefix(cache: Cache, engine, text: str, deps=(), kv_dir=None) -> str:
    """Make slot 0 of `engine` hold the reading of `text`: loaded from the cache when a row exists, else read once and saved.
    -> a one-line note. Any failure (a server without slot saving, a damaged blob) only means the text is read the normal way."""
    kv_dir = Path(config.KV if kv_dir is None else kv_dir)
    if getattr(engine, "_cache_prefix_ok", True) is False:
        return "prefix cache skipped: this engine cannot save slots"
    fp = engine.fingerprint()
    key = sha(fp + text)
    row = cache.get("prefix", key, fp)
    if row:
        tmp = kv_dir / f"cache-{uuid.uuid4().hex[:12]}.bin"
        t0 = time.time()
        try:
            cache.stage(row["file"], tmp)
            engine.restore_slot(tmp.name)
            engine._slot0 = text
            cache.hit(row)
            return f"prefix restored from the cache in {time.time() - t0:.2f}s (saved ~{row['seconds']:.1f}s of reading)"
        except Exception:
            cache.delete(row["id"])              # the engine would not load it: forget it and read again
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
    t0 = time.time()
    engine.read_prefix(text)
    secs = round(time.time() - t0, 2)
    name = f"cache-{uuid.uuid4().hex[:12]}.bin"
    try:
        engine.save_slot(name)
    except Exception as e:
        engine._cache_prefix_ok = False
        return f"prefix read in {secs}s, not saved ({type(e).__name__}: {str(e)[:80]})"
    blob = cache.new_blob_name()
    if not cache.adopt(kv_dir / name, blob):
        return f"prefix read in {secs}s, saved file not found in {kv_dir}"
    cache.put("prefix", key, fp, file=blob, deps=deps, seconds=secs)
    return f"prefix read in {secs}s and saved to the cache"
