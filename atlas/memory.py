"""Task log + seen-before answers (SQLite, one file) + energy receipt (estimates)."""
import sqlite3
import time
from pathlib import Path

from . import config


def energy_wh(gate: str, seconds: float) -> float:
    """ESTIMATE: seconds x typical power for that path. To be replaced by battery-sensor readings."""
    return seconds * config.WATTS.get(gate, 25.0) / 3600


class Memory:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tasks(
              id INTEGER PRIMARY KEY, ts REAL, request TEXT, gate TEXT, ok INTEGER,
              seconds REAL, prompt_tokens INTEGER, gen_tokens INTEGER, energy_wh REAL, crystal TEXT);
            CREATE TABLE IF NOT EXISTS answers(norm TEXT PRIMARY KEY, answer TEXT, ts REAL);
            CREATE TABLE IF NOT EXISTS written(path TEXT PRIMARY KEY, ts REAL);
        """)

    def log(self, request, gate, ok, seconds, prompt_tokens, gen_tokens, crystal=None) -> float:
        wh = energy_wh(gate, seconds)
        self.db.execute("INSERT INTO tasks(ts,request,gate,ok,seconds,prompt_tokens,gen_tokens,energy_wh,crystal)"
                        " VALUES(?,?,?,?,?,?,?,?,?)",
                        (time.time(), request, gate, int(ok), seconds, prompt_tokens, gen_tokens, wh, crystal))
        self.db.commit()
        return wh

    ANSWER_DAYS = 7          # a remembered answer is forgotten after this many days

    def get_answer(self, norm: str) -> str | None:
        row = self.db.execute("SELECT answer, ts FROM answers WHERE norm=?", (norm,)).fetchone()
        if row and time.time() - (row[1] or 0) > self.ANSWER_DAYS * 86400:
            self.db.execute("DELETE FROM answers WHERE norm=?", (norm,))
            self.db.commit()
            return None
        return row[0] if row else None

    def put_answer(self, norm: str, answer: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO answers VALUES(?,?,?)", (norm, answer, time.time()))
        self.db.commit()

    def note_written(self, path: str) -> None:
        """Registry of every file Atlas wrote (workspace-relative, posix): its own outputs are never offered as sources."""
        self.db.execute("INSERT OR REPLACE INTO written VALUES(?,?)", (str(path).replace("\\", "/"), time.time()))
        self.db.commit()

    def written(self) -> set:
        return {r[0] for r in self.db.execute("SELECT path FROM written")}

    def stats(self) -> dict:
        rows = self.db.execute("SELECT gate, COUNT(*), AVG(seconds), SUM(energy_wh), SUM(gen_tokens)"
                               " FROM tasks WHERE ok=1 GROUP BY gate").fetchall()
        total = sum(r[1] for r in rows) or 0
        no_ai = sum(r[1] for r in rows if r[0] in ("seen-before", "crystal"))
        return {"tasks_ok": total,
                "no_ai_share": round(100 * no_ai / total, 1) if total else 0.0,
                "by_gate": {r[0]: {"count": r[1], "avg_s": round(r[2], 2),
                                   "energy_wh": round(r[3] or 0, 4), "ai_words": r[4] or 0} for r in rows}}
