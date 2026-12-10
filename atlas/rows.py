"""Data by code (switch "rows"): the model only CHOOSES, code reads, filters, computes and writes.

For a request with table inputs (CSV/TSV, or JSON lists of objects) and a data operation (filter, total, count, average,
sort, top N, group), the model answers one small JSON form: which file, which columns, which filter values, which
operation. Code validates it (names exist, filter values come from the request or the data, a summed column is numeric),
then reads every row, filters, computes and renders the table or totals. An invalid choice returns None and the
normal path runs. Builds on figures.py's idea (counts and sums by code, "exact, use them as they are").
Standard library only."""
from __future__ import annotations

import csv
import io
import json
import re
from datetime import date

NEEDS = re.compile(r"\b(?:filter(?:ed)?|only|where|whose|total|sum|count|how many|number of|average|mean|sort(?:ed)?|"
                   r"order(?:ed)?|rank(?:ed)?|top \d+|group(?:ed)?|per|largest|smallest|highest|lowest|biggest|"
                   r"overdue|table)\b", re.I)
HEADER = "[rows computed by Atlas from the whole table: exact, use them as they are, never recalculate]"
OPS = ["eq", "ne", "gt", "ge", "lt", "le", "contains", "in"]
AGGS = ["none", "sum", "count", "average", "min", "max"]
ROWS_TOKENS = 220
SHOW_ROWS = 40
SCHEMA = {"type": "object", "properties": {
    "file": {"type": "string"},
    "columns": {"type": "array", "maxItems": 12, "items": {"type": "string"}},
    "filters": {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": {
        "column": {"type": "string"}, "op": {"type": "string", "enum": OPS}, "value": {"type": "string"}},
        "required": ["column", "op", "value"]}},
    "operation": {"type": "string", "enum": AGGS},
    "target": {"type": "string"},
    "group_by": {"type": "string"},
    "sort_by": {"type": "string"},
    "descending": {"type": "boolean"},
    "limit": {"type": "integer"}},
    "required": ["file", "columns", "filters", "operation", "target", "group_by", "sort_by", "descending", "limit"]}
ASK = ("(Atlas planning step: do not write the text yet.) Code will read every row of the table, so do not copy or "
       "calculate anything. Choose, as JSON: file (one of {files}); columns (the columns the result shows, [] = all); "
       "filters (rows to keep: column, op eq/ne/gt/ge/lt/le/contains/in, value as the task or the table writes it; "
       "\"today\" for today's date; [] = keep all); operation (none, or sum/count/average/min/max); target (the column to "
       "sum/average/min/max, else \"\"); group_by (a column, else \"\"); sort_by (a column or the result's value column, "
       "else \"\"); descending; limit (top N, 0 = all). Today is {today}. Use column names exactly as the header spells them.")


# ---------------------------------------------------------------- reading
def load(name: str, text: str):
    """-> (header, rows) or None. CSV/TSV by extension, JSON lists of objects; at least 2 columns and 1 row."""
    low = name.lower()
    try:
        if low.endswith((".csv", ".tsv")):
            got = [r for r in csv.reader(io.StringIO(text.strip()), delimiter="\t" if low.endswith(".tsv") else ",")
                   if any(c.strip() for c in r)]
            head, body = [h.strip() for h in got[0]], [[c.strip() for c in r] for r in got[1:]]
            rows = [(r + [""] * len(head))[:len(head)] for r in body]
        elif low.endswith(".json"):
            data = json.loads(text)
            if isinstance(data, dict) and len(data) == 1 and isinstance(next(iter(data.values())), list):
                data = next(iter(data.values()))
            if not (isinstance(data, list) and data and all(isinstance(d, dict) for d in data)):
                return None
            head = list(dict.fromkeys(k for d in data for k in d))
            rows = [["" if d.get(k) is None else str(d.get(k)) for k in head] for d in data]
        else:
            return None
    except (csv.Error, ValueError, IndexError, RecursionError):
        return None
    return (head, rows) if len(head) >= 2 and rows and len(set(head)) == len(head) else None


def tables(texts: dict) -> dict:
    return {n: t for n, t in ((n, load(n, x)) for n, x in texts.items()) if t}


def num(s):
    """Cell -> float, or None. Currency signs, thousands commas and a trailing % or unit-less yen are ignored."""
    t = re.sub(r"[¥￥$€£,\s]|円|\byen\b|%", "", str(s))
    try:
        v = float(t)
    except ValueError:
        return None
    return v if v == v and abs(v) != float("inf") else None


def day(s):
    m = re.match(r"\s*(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", str(s))
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except ValueError:
        return None


def _col(head, name):
    key = re.sub(r"\W+", "", str(name)).lower()
    hit = [i for i, h in enumerate(head) if re.sub(r"\W+", "", h).lower() == key]
    return hit[0] if len(hit) == 1 and key else None


def _grounded(value, op, cells, request):
    """A filter value must come from the request or from the column itself: nothing the model made up."""
    v = str(value).strip().lower()
    if v == "today" or not v:
        return v == "today"
    if op in ("gt", "ge", "lt", "le"):
        x = num(v)
        return day(v) is not None or (x is not None and (f"{x:g}" in re.sub(r"(?<=\d),(?=\d{3})", "", request) or v in request.lower()))
    parts = [p.strip() for p in v.split(",")] if op == "in" else [v]
    have = {c.strip().lower() for c in cells}
    return all(p and (p in request.lower() or p in have or (op == "contains" and any(p in c for c in have))) for p in parts)


def _keep(cell, op, value):
    v = str(value).strip()
    if op in ("gt", "ge", "lt", "le"):
        a, b = ((day(cell), date.today() if v.lower() == "today" else day(v)) if (day(cell) or v.lower() == "today") and
                (day(v) or v.lower() == "today") else (num(cell), num(v)))
        if a is None or b is None:
            return False
        return {"gt": a > b, "ge": a >= b, "lt": a < b, "le": a <= b}[op]
    c = str(cell).strip().lower()
    if op == "contains":
        return v.lower() in c
    if op == "in":
        return c in {p.strip().lower() for p in v.split(",")}
    if v.lower() == "today":
        same = day(cell) == date.today()
    else:
        x, y = num(cell), num(v)
        same = (x == y) if x is not None and y is not None else c == v.lower()
    return same if op == "eq" else not same


def fmt(x) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------- the choice -> a result
def run(choice, tabs: dict, request: str):
    """-> dict(file, total, kept, header, rows, summary) or None when the choice is not usable (the normal path runs)."""
    if not isinstance(choice, dict) or choice.get("file") not in tabs:
        return None
    head, rows = tabs[choice["file"]]
    kept, steps = rows, []
    for f in choice.get("filters") or []:
        i = _col(head, f.get("column", "")) if isinstance(f, dict) else None
        if i is None or f.get("op") not in OPS or not _grounded(f.get("value", ""), f["op"], [r[i] for r in rows], request):
            return None
        kept = [r for r in kept if _keep(r[i], f["op"], f["value"])]
        steps.append(f"{head[i]} {f['op']} {f['value']}")
    if not kept:
        return None                                   # nothing matched: more likely a wrong choice than a true answer
    agg = choice.get("operation", "none")
    tgt, grp = _col(head, choice.get("target", "")), _col(head, choice.get("group_by", ""))
    if agg not in AGGS or (choice.get("group_by") and grp is None) or (agg in ("sum", "average", "min", "max") and (
            tgt is None or any(num(r[tgt]) is None for r in kept if r[tgt].strip()))):
        return None
    if agg == "none":
        cols = [_col(head, c) for c in choice.get("columns") or []] or list(range(len(head)))
        if None in cols or grp is not None:
            return None
        out_head, out = [head[i] for i in cols], [[r[i] for i in cols] for r in kept]
        keys = {head[i].lower(): j for j, i in enumerate(cols)}
    else:
        label = "count" if agg == "count" else f"{agg}_{head[tgt]}"
        groups = {}
        for r in kept:
            groups.setdefault(r[grp] if grp is not None else "", []).append(r)
        val = lambda g: (len(g) if agg == "count" else
                         {"sum": sum, "average": lambda v: sum(v) / len(v), "min": min, "max": max}[agg](
                             [num(r[tgt]) for r in g if r[tgt].strip()] or [0]))
        out = [([k] if grp is not None else []) + [fmt(val(g))] for k, g in groups.items()]
        out_head = ([head[grp]] if grp is not None else []) + [label]
        if grp is None:
            out_head, out = ["metric", "value"], [[f"{agg} of {head[tgt]}" if agg != "count" else "count", out[0][0]]]
        keys = {h.lower(): j for j, h in enumerate(out_head)}
        keys.setdefault("value", len(out_head) - 1)
    s = choice.get("sort_by", "")
    if s:
        j = keys.get(str(s).strip().lower())
        if j is None:
            return None
        nums = [num(r[j]) for r in out]
        order = sorted(range(len(out)), key=(lambda k: nums[k]) if None not in nums else (lambda k: out[k][j].lower()),
                       reverse=bool(choice.get("descending")))
        out = [out[k] for k in order]
    n = choice.get("limit")
    if isinstance(n, int) and n > 0:
        out = out[:n]
    if not steps and agg == "none" and not s and not (isinstance(n, int) and n > 0) and len(out_head) == len(head):
        return None                                   # nothing to compute: a plain copy is the normal path's job
    what = f"{len(kept)} of {len(rows)} rows" + (" where " + " and ".join(steps) if steps else "")
    return {"file": choice["file"], "total": len(rows), "kept": len(kept), "header": out_head, "rows": out,
            "summary": f"{choice['file']}: {what}" + (f"; {agg}" + (f" of {head[tgt]}" if tgt is not None else "") if agg != "none" else "")}


# ---------------------------------------------------------------- writing
def render(path: str, header, rows) -> str:
    low = path.lower()
    if low.endswith(".json"):
        return json.dumps([dict(zip(header, r)) for r in rows], ensure_ascii=False, indent=2) + "\n"
    if low.endswith((".csv", ".tsv")):
        buf = io.StringIO()
        csv.writer(buf, delimiter="\t" if low.endswith(".tsv") else ",", lineterminator="\n").writerows([header, *rows])
        return buf.getvalue()
    cell = lambda c: str(c).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(cell, header)) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(cell, r)) + " |" for r in rows]) + "\n"


def sheet(result: dict) -> str:
    shown = result["rows"][:SHOW_ROWS]
    more = f"\n(and {len(result['rows']) - SHOW_ROWS} more rows)" if len(result["rows"]) > SHOW_ROWS else ""
    return f"{HEADER}\n{result['summary']}\n{render('x.csv', result['header'], shown).strip()}{more}"


def parse_reply(text: str, salvage=None):
    try:
        got = json.loads(text)
    except Exception:
        got = salvage(text)[0] if salvage else None
    return got if isinstance(got, dict) else None


def listing(tabs: dict, max_rows=3) -> str:
    out = []
    for name, (head, rows) in tabs.items():
        out.append(f"{name}: {len(rows)} rows. Header: {', '.join(head)}")
        for i, h in enumerate(head):
            vals = sorted({r[i] for r in rows if r[i].strip()})
            if 1 < len(vals) <= 8 and len(vals) < len(rows):
                out.append(f"  {h} values: {', '.join(vals)}")
        out += ["  e.g. " + " | ".join(r) for r in rows[:max_rows]]
    return "\n".join(out)
