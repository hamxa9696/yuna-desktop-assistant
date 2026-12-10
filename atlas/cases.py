"""Switch "cases": a library of good past answers. For a new writing task the 2 most similar good answers are shown to the
writer as worked examples (small models gain from examples). It grows with use and never learns from bad output.

Store: one SQLite file, data/cases/cases.db (standard library only). Cap: 500 cases and 20 MB.
Saved ONLY when
  - source "checked":  the output passed every check and its certificate is "Verified." (ladder.py decides, see `refusal`), or
  - source "approved": the owner added it with  python -m atlas --cases-add <request.txt> <output-file>.
Never saved: an output repaired only by the 8B, any "unsure" / "not verified" / "invented" note, a crystal replay or an output
made by code, or when env ATLAS_CASES_READONLY=1 (exam harnesses set it).
Retrieval: TF-IDF cosine over the request words; same kind first; at most ATLAS_CASES_K (default 2); only above MIN_SCORE.
Eviction: least used, then oldest, "checked" cases first; "approved" ones only when nothing else is left to remove.
"""
import hashlib
import math
import os
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

MAX_CASES = 500
MAX_BYTES = 20 * 2 ** 20
MAX_ONE = 64 * 1024              # one output larger than this is never kept
MIN_CHARS = 20
MIN_SCORE = 0.25                 # cosine, 0..1
OTHER_KIND_FACTOR = 1.6          # a case of another kind must score this much above MIN_SCORE
EXAMPLE_TOKENS = 500
SOURCES = ("checked", "approved")
BAD_NOTE = re.compile(r"unsure|not verified|invented|numbers not found", re.I)
LABEL = ("Example of a good answer to a similar earlier request (for structure and tone only - its names, numbers and dates "
         "do NOT apply here)")
STOP = set("""the a an and or of to in on for with from that this these those it is are be as at by into about your our my
write make save using use file files text please then each new short txt md""".split())

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, request TEXT NOT NULL,
  path TEXT NOT NULL DEFAULT '', output TEXT NOT NULL, source TEXT NOT NULL, created REAL NOT NULL,
  uses INTEGER NOT NULL DEFAULT 0, hash TEXT NOT NULL UNIQUE, bytes INTEGER NOT NULL DEFAULT 0);
"""


def readonly() -> bool:
    return os.environ.get("ATLAS_CASES_READONLY", "").strip().lower() in ("1", "on", "true", "yes")


def k_default() -> int:
    try:
        return max(0, min(3, int(os.environ.get("ATLAS_CASES_K", "2"))))
    except ValueError:
        return 2


def words(s: str) -> list[str]:
    s = re.sub(r"[\w./\\-]+\.(?:txt|md|csv|json|py|js|ts)\b", " ", s.lower())       # file names are not meaning
    return [w for w in re.findall(r"[a-z]{3,}", s) if w not in STOP]


def kind_of(contract, path: str = "") -> str:
    """code / data / x-thread / x-post / email / post (a named channel) / doc (.md) / text. From the contract."""
    p = (path or getattr(contract, "path", "")).lower()
    if getattr(contract, "is_code", False):
        return "code"
    if getattr(contract, "is_data", False):
        return "data"
    if getattr(contract, "is_thread", False):
        return "x-thread"
    if getattr(contract, "is_x", False):
        return "x-post"
    if getattr(contract, "need_subject", False):
        return "email"
    if getattr(contract, "is_channel", False):
        return "post"
    return "doc" if p.endswith(".md") else "text"


def digest(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip()).encode("utf-8")).hexdigest()


def refusal(cert, notes=(), by_code=False, from_cache=False, repaired_by_8b=False, ledger_ran=True):
    """Why an output may NOT be saved as a "checked" case (None = it may). `cert` = its list of what is not verified."""
    if readonly():
        return "read-only (ATLAS_CASES_READONLY)"
    if by_code:
        return "made by code, not written by the model"
    if from_cache:
        return "reused from the cache"
    if not ledger_ran:
        return "no ledger certificate"
    if cert is None or cert:
        return "not verified"
    if repaired_by_8b:
        return "repaired by the 8B only"
    for n in notes:
        if BAD_NOTE.search(str(n)):
            return "a note says: " + str(n)[:60]
    return None


def clip(text: str, tokens: int = EXAMPLE_TOKENS) -> str:
    from . import plan
    return plan.cut_tokens(text, tokens)


class Cases:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.root / "cases.db"), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self):
        self.db.close()

    # ---------- saving ----------
    def add(self, request: str, path: str, output: str, kind: str, source: str = "checked", cert=None, notes=(), **why):
        """-> ("saved" | "duplicate" | "refused: <why>", id or None). A "checked" case needs a clean certificate (see refusal)."""
        if source not in SOURCES:
            return "refused: unknown source", None
        if readonly():
            return "refused: read-only (ATLAS_CASES_READONLY)", None
        if source == "checked":
            why_not = refusal(cert, notes, **why)          # cert None = never certified
            if why_not:
                return "refused: " + why_not, None
        text = output.strip()
        if len(text) < MIN_CHARS or len(text.encode("utf-8")) > MAX_ONE or not request.strip():
            return "refused: empty, too short or too long", None
        h = digest(text)
        row = self.db.execute("SELECT id, source FROM cases WHERE hash=?", (h,)).fetchone()
        if row:
            if source == "approved" and row["source"] != "approved":
                self.db.execute("UPDATE cases SET source='approved' WHERE id=?", (row["id"],))
                self.db.commit()
            return "duplicate", row["id"]
        cur = self.db.execute("INSERT INTO cases (kind, request, path, output, source, created, hash, bytes) VALUES (?,?,?,?,?,?,?,?)",
                              (kind, request.strip(), path, text, source, time.time(), h,
                               len(text.encode("utf-8")) + len(request.encode("utf-8"))))
        self.db.commit()
        self.evict(keep=cur.lastrowid)
        return "saved", cur.lastrowid

    def evict(self, keep=None, max_cases=None, max_bytes=None):
        """Over the cap: remove "checked" cases first (least used, then oldest), "approved" only when no checked one is left.
        The case just saved stays unless it is the only one. -> number removed."""
        max_cases = MAX_CASES if max_cases is None else max_cases
        max_bytes = MAX_BYTES if max_bytes is None else max_bytes
        gone = 0
        while True:
            n, b = self.db.execute("SELECT COUNT(*), COALESCE(SUM(bytes),0) FROM cases").fetchone()
            if n <= max_cases and b <= max_bytes:
                return gone
            row = self.db.execute("SELECT id FROM cases WHERE id IS NOT ? ORDER BY (source='approved'), uses, created, id LIMIT 1",
                                  (keep,)).fetchone()
            if row is None:
                return gone
            self.db.execute("DELETE FROM cases WHERE id=?", (row["id"],))
            self.db.commit()
            gone += 1

    # ---------- retrieval ----------
    def find(self, request: str, kind: str, k: int | None = None, min_score: float = MIN_SCORE) -> list:
        """The k most similar cases: [(score, row)], best first. Same kind first; another kind only well above the threshold."""
        k = k_default() if k is None else k
        q = words(request)
        if k <= 0 or not q:
            return []
        rows = self.db.execute("SELECT id, kind, request, path, output, source, uses FROM cases").fetchall()
        if not rows:
            return []
        docs = [Counter(words(r["request"])) for r in rows]
        n = len(docs)
        df = Counter(w for d in docs for w in d)
        idf = lambda w: math.log(1 + n / df[w]) if df.get(w) else math.log(1 + n)
        qv = Counter(q)
        qw = {w: (1 + math.log(c)) * idf(w) for w, c in qv.items()}
        qn = math.sqrt(sum(v * v for v in qw.values())) or 1.0
        scored = []
        for r, d in zip(rows, docs):
            dw = {w: (1 + math.log(c)) * idf(w) for w, c in d.items()}
            dn = math.sqrt(sum(v * v for v in dw.values())) or 1.0
            s = sum(qw[w] * dw[w] for w in qw if w in dw) / (qn * dn)
            same = r["kind"] == kind
            if s >= min_score * (1 if same else OTHER_KIND_FACTOR):
                scored.append((not same, -s, r["id"], s, r))
        scored.sort(key=lambda t: t[:3])
        return [(t[3], t[4]) for t in scored[:k]]

    def used(self, ids) -> None:
        for i in ids:
            self.db.execute("UPDATE cases SET uses = uses + 1 WHERE id=?", (i,))
        self.db.commit()

    # ---------- report ----------
    def stats(self) -> dict:
        n, b = self.db.execute("SELECT COUNT(*), COALESCE(SUM(bytes),0) FROM cases").fetchone()
        by = {}
        for r in self.db.execute("SELECT kind, source, COUNT(*) c FROM cases GROUP BY kind, source"):
            by.setdefault(r["kind"], {})[r["source"]] = r["c"]
        srcs = {r["source"]: r["c"] for r in self.db.execute("SELECT source, COUNT(*) c FROM cases GROUP BY source")}
        uses = self.db.execute("SELECT COALESCE(SUM(uses),0) FROM cases").fetchone()[0]
        return {"count": n, "bytes": b, "by_kind": by, "by_source": srcs, "uses": uses}

    def report(self) -> str:
        s = self.stats()
        lines = [f"Case library: {s['count']} of {MAX_CASES} cases, {s['bytes'] / 2 ** 20:.2f} of {MAX_BYTES // 2 ** 20} MB, "
                 f"shown {s['uses']} times" + ("  [READ-ONLY]" if readonly() else "")]
        for kind in sorted(s["by_kind"]):
            lines.append(f"  {kind:9s} " + ", ".join(f"{src}: {c}" for src, c in sorted(s["by_kind"][kind].items())))
        lines.append("  by source: " + (", ".join(f"{k}: {v}" for k, v in sorted(s["by_source"].items())) or "none"))
        return "\n".join(lines)


def block(cases: list, tokens_room: int | None = None) -> tuple[str, list]:
    """The example block placed right before "Task:". `cases` = [(score, row)]; each example is cut to ~500 tokens, and
    examples are dropped from the end while the block would exceed `tokens_room` (None = no limit). -> (text, ids shown)."""
    from . import plan
    keep = list(cases)
    while keep:
        parts = [f"--- {LABEL} {i + 1} ---\nRequest: {r['request'].strip()[:300]}\nAnswer:\n{clip(r['output'])}"
                 for i, (_, r) in enumerate(keep)]
        text = "\n\n".join(parts)
        if tokens_room is None or plan.tokens(text) <= tokens_room:
            return text, [r["id"] for _, r in keep]
        keep.pop()
    return "", []
