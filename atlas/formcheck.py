"""Typed steps (switch "types"): the FORM of a written file, checked by code. Facts are the ledger's job, limits and
CSV column counts are the contract's (this module repeats neither, except CSV columns when "limits" is off).

Checks, inferred from the request and the file type: .json parses; CSV/Markdown tables have one column count; dates,
times and money are real values and are written one way inside a table column (and the way the request says, when it
names a format); sections the request names are present as headings; e-mail addresses and URLs are well-formed.
Messages start with "form: " so the existing repair path shows them to the writer and the certificate lists them.

Conservative on purpose: a false alarm costs a repair (~13 s) and a wrong "Not verified". When unsure: no message.
Standard library only."""
from __future__ import annotations

import calendar
import csv
import io
import json
import re
from urllib.parse import urlparse

from .ledger import DATE_PATTERNS, EMAIL, MONEY, MONTHS, TIME_PATTERNS, MONTH_RE

OWN = ("form: ",)
FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
ROW = re.compile(r"^\s*\|.*\|\s*$")
SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
ISO_DATE = re.compile(r"(?<![\d/.-])(\d{4})([-/])(\d{1,2})\2(\d{1,2})(?![\d/.-])")
NAME_DATE = re.compile(rf"\b({MONTH_RE})\.?\s+(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}})\b)?", re.I)
SLASH3 = re.compile(r"(?<![\d/.])(\d{1,2})/(\d{1,2})/(\d{2,4})(?![\d/])")
AMPM = re.compile(r"(?<![\d:.])(\d{1,2})(?::(\d{2}))?(?::\d{2})?\s?([ap])\.?m\b\.?", re.I)
MAILISH = re.compile(r"[^\s<>()\[\],;\"'`|]+@[^\s<>()\[\],;\"'`|]+")
URLISH = re.compile(r"\b(?:https?|ftp)(?::/?/?|//)[^\s<>\"'`|\]]*", re.I)
CURRENCY = (("jpy", r"[¥￥円]|\bJPY\b|\byen\b"), ("usd", r"US\$|\$|\bUSD\b|\bdollars?\b"),
            ("eur", r"€|\bEUR\b|\beuros?\b"), ("gbp", r"£|\bGBP\b"))
ISO_ASKED = re.compile(r"\bYYYY[-/]MM[-/]DD\b|\bISO[- ]?8601\b", re.I)
DMY_ASKED = re.compile(r"\bDD/MM/(?:YYYY|YY)\b", re.I)
MDY_ASKED = re.compile(r"\bMM/DD/(?:YYYY|YY)\b", re.I)
H24_ASKED = re.compile(r"\b24[- ]?h(?:our)?\b|\bHH:MM\b", re.I)
H12_ASKED = re.compile(r"\b12[- ]?h(?:our)?\b|\bam/pm\b|\ba\.m\./p\.m\.", re.I)
SECTION_WORD = r"(?:sections?|headings?|headers?)"
QUOTED = r"[\"“”'‘’]([^\"“”'‘’\n]{2,40})[\"“”'‘’]"
CAPITAL_ITEM = re.compile(r"[A-Z][\w&'’-]*(?:\s+[\w&'’-]+){0,3}")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def tables(text: str, path: str, csv_too: bool):
    """-> ([(label, [rows])], [messages about the table's shape]). Markdown tables outside code fences; CSV/TSV by name."""
    out, msgs = [], []
    low = path.lower()
    if low.endswith((".csv", ".tsv")):
        try:
            rows = [r for r in csv.reader(io.StringIO(text.strip()), delimiter="\t" if low.endswith(".tsv") else ",")
                    if any(c.strip() for c in r)]
        except csv.Error as e:
            return out, ([f"form: the table cannot be read: {e}"] if csv_too else [])
        if rows:
            out.append(("column", rows))
            bad = [i + 1 for i, r in enumerate(rows) if len(r) != len(rows[0])]
            if bad and csv_too:
                msgs.append(f"form: row(s) {bad[:5]} do not have the header's {len(rows[0])} columns")
        return out, msgs
    lines = FENCE.sub("", text).splitlines()
    i = 0
    while i < len(lines):
        if not ROW.match(lines[i]):
            i += 1
            continue
        j = i
        while j < len(lines) and ROW.match(lines[j]):
            j += 1
        block = [_cells(l) for l in lines[i:j] if not SEPARATOR.match(l)]
        if len(block) >= 2:
            bad = [k + 1 for k, r in enumerate(block) if len(r) != len(block[0])]
            if bad:
                msgs.append(f"form: table row(s) {bad[:5]} do not have the header's {len(block[0])} columns")
            out.append(("column", block))
        i = j
    return out, msgs


# ---------------------------------------------------------------- dates, times, money
def _date_style(cell: str):
    for rx, kind in DATE_PATTERNS:
        m = rx.fullmatch(cell)
        if m:
            if kind == "ymd":
                return f"YYYY{cell[4]}MM{cell[4]}DD" if cell[:4].isdigit() else "day/month first numeric"
            return {"jp": "Japanese (年月日)", "mdy": "month name first", "dmy": "day first with a month name",
                    "slash": "numeric with slashes"}[kind]
    return None


def _time_style(cell: str):
    for rx, kind in TIME_PATTERNS:
        m = rx.fullmatch(cell)
        if m and kind != "jp":
            return "12-hour" if re.search(r"[ap]\.?m", cell, re.I) else "24-hour"
    return None


def _currency(cell: str):
    if not MONEY.fullmatch(cell):
        return None
    return next((n for n, rx in CURRENCY if re.search(rx, cell, re.I)), None)


def _column_msgs(tbls) -> list[str]:
    out = []
    for _, rows in tbls:
        head, body = rows[0], rows[1:]
        for c, name in enumerate(head):
            cells = [r[c].strip().strip("*`") for r in body if c < len(r) and r[c].strip()]
            if len(cells) < 2:
                continue
            for what, fn in (("date", _date_style), ("time", _time_style), ("money", _currency)):
                styles = {s for s in map(fn, cells) if s}
                if len(styles) > 1:
                    word = "currencies" if what == "money" else f"{what} formats"
                    out.append(f"form: column '{name.strip()[:30]}' mixes {word}: {', '.join(sorted(styles))}")
    return out


def _real_date(y, m, d) -> bool:
    return 1 <= m <= 12 and 1 <= d <= calendar.monthrange(y if 1900 <= y <= 2100 else 2024, m)[1]


def _value_msgs(text: str) -> list[str]:
    """Dates and times that cannot exist (2026-02-30, February 31, 14:00 PM). Ambiguous things are not judged."""
    out = []
    for m in ISO_DATE.finditer(text):
        y = int(m.group(1))
        if 1900 <= y <= 2100 and not _real_date(y, int(m.group(3)), int(m.group(4))):
            out.append(f"form: {m.group(0)} is not a real date")
    for m in NAME_DATE.finditer(text):
        mo = MONTHS.get(m.group(1).lower().rstrip("."))
        if mo and m.group(1)[0].isupper() and int(m.group(2)) > calendar.monthrange(int(m.group(3) or 2024), mo)[1]:
            out.append(f"form: {m.group(0).strip()} is not a real date")
    for m in SLASH3.finditer(text):
        a, b = int(m.group(1)), int(m.group(2))
        if (a > 12 and b > 12) or a > 31 or b > 31 or a == 0 or b == 0:
            out.append(f"form: {m.group(0)} is not a real date")
    for m in AMPM.finditer(text):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if h > 12 or h == 0 or mi > 59:
            out.append(f"form: {m.group(0).strip()} is not a real time")
    return out[:3]


def _asked_msgs(text: str, request: str) -> list[str]:
    """The request names a date or time format: what is written must follow it."""
    out = []
    iso, dmy, mdy = bool(ISO_ASKED.search(request)), bool(DMY_ASKED.search(request)), bool(MDY_ASKED.search(request))
    for rx, kind in DATE_PATTERNS:
        for m in rx.finditer(text):
            s = m.group(0).strip()
            if kind == "slash" and not m.group(3):
                continue                                          # "3/4" may be a fraction
            if kind in ("mdy", "dmy") and not (s[0].isupper() or s[0].isdigit()):
                continue
            if iso and s not in request and not (kind == "ymd" and "-" in s):
                out.append(f"form: write dates as YYYY-MM-DD, not '{s}'")
            elif kind == "slash" and not iso:
                a, b = int(m.group(1)), int(m.group(2))
                if (dmy and b > 12 >= a) or (mdy and a > 12 >= b):
                    out.append(f"form: write dates as {'DD/MM' if dmy else 'MM/DD'}/YYYY, not '{s}'")
    h24, h12 = bool(H24_ASKED.search(request)), bool(H12_ASKED.search(request))
    if h24 and not h12:
        out += [f"form: write times in 24-hour form, not '{m.group(0).strip()}'" for m in AMPM.finditer(text)]
    elif h12 and not h24:
        for m in TIME_PATTERNS[0][0].finditer(text):
            if not m.group(3) and int(m.group(1)) >= 13 and int(m.group(2)) < 60:
                out.append(f"form: write times in 12-hour form with am/pm, not '{m.group(0).strip()}'")
    return list(dict.fromkeys(out))[:3]


# ---------------------------------------------------------------- sections, e-mails, URLs
def sections_asked(request: str, path: str, outs=()) -> list[str]:
    """Section names the request spells out (quoted, or Capitalised in a list after "sections:"); only for the output
    that the sentence is about."""
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n", request):
        if re.search(rf"\b(?:no|without|any|every)\s+{SECTION_WORD}", sentence, re.I):
            continue
        named = {p.replace("\\", "/") for p in re.findall(r"[\w./-]+\.\w{1,4}", sentence)} & {o for o in outs}
        if named and path not in named:
            continue
        for m in re.finditer(rf"{SECTION_WORD}\s+(?:called|named|titled)?\s*{QUOTED}|{QUOTED}\s+{SECTION_WORD}", sentence, re.I):
            found.append((m.group(1) or m.group(2)).strip())
        for m in re.finditer(rf"\b(?:an?|the)\s+({CAPITAL_ITEM.pattern})\s+(?:section|heading)\b", sentence):
            found.append(m.group(1).strip())
        m = re.search(rf"{SECTION_WORD}\s*(?:[:：]|(?:called|named|titled|of)\b)\s*(?P<l>[^.;:\n]+)", sentence, re.I)
        if m:
            for item in re.split(r",|\band\b|/|&|;", re.sub(r"[\"“”]", "", m.group("l"))):
                item = item.strip()
                if item and CAPITAL_ITEM.fullmatch(item) and len(item.split()) <= 4:
                    found.append(item)
    return list(dict.fromkeys(f for f in found if len(f) >= 3))[:8]


def _section_msgs(text: str, request: str, path: str, outs) -> list[str]:
    heads = [re.sub(r"[#*_>`:\-\s]+", " ", l).strip().lower() for l in text.splitlines() if l.strip()]
    out = []
    for name in sections_asked(request, path, outs):
        n = re.sub(r"\W+", " ", name).strip().lower()
        if n and not any(h.startswith(n) or (len(h.split()) <= 8 and n in h) for h in heads):
            out.append(f"form: the section '{name}' the request asks for has no heading")
    return out


def _address_msgs(text: str, known: str) -> list[str]:
    out = []
    for tok in MAILISH.findall(text):
        tok = re.sub(r"^mailto:", "", tok, flags=re.I).rstrip(".:!?")
        if tok.startswith("@") or "://" in tok or tok.lower() in known:
            continue
        local, _, host = tok.rpartition("@")
        labels = host.split(".")
        if not (EMAIL.fullmatch(tok) and ".." not in tok and local and re.fullmatch(r"[A-Za-z]{2,}", labels[-1])
                and not any(l.startswith("-") or l.endswith("-") for l in labels)):
            out.append(f"form: '{tok[:50]}' is not a well-formed e-mail address")
    for tok in URLISH.findall(text):
        tok = tok.rstrip(".,;:!?)'\"")
        if tok.lower() in known:
            continue
        p = urlparse(tok)
        host = (p.hostname or "") if re.match(r"(?i)(?:https?|ftp)://[^/]", tok) else ""
        ok = (host == "localhost" or re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host or "") or
              (re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host) and re.fullmatch(r"[a-z]{2,}", host.rsplit(".", 1)[-1])
               and not any(l.startswith("-") or l.endswith("-") for l in host.split("."))))
        if not ok:
            out.append(f"form: '{tok[:60]}' is not a well-formed URL")
    return list(dict.fromkeys(out))[:3]


# ---------------------------------------------------------------- entry point
def check(text: str, path: str, request: str, sources=(), outs=(), csv_too: bool = True) -> list[str]:
    """Messages ("form: ...") for what is wrong with the FORM of `text`; [] when it looks fine.
    csv_too=False: the contract already checks CSV column counts (switch "limits")."""
    t = text.strip()
    if not t:
        return []
    low = path.lower()
    out = []
    if low.endswith((".py", ".js", ".ts")):
        return []                                  # code is the codecheck's job
    if low.endswith(".json"):
        try:
            json.loads(t)
        except json.JSONDecodeError as e:
            return [f"form: not valid JSON ({e.msg}, line {e.lineno})"]
        except RecursionError:
            return []
    tbls, shape = tables(t, path, csv_too)
    out += shape + _column_msgs(tbls)
    prose = FENCE.sub("", t) if not low.endswith((".csv", ".tsv", ".json")) else t
    known = " ".join([request, *sources]).lower()
    out += _value_msgs(prose) + _asked_msgs(prose, request) + _address_msgs(prose, known)
    if not low.endswith((".csv", ".tsv", ".json")):
        out += _section_msgs(prose, request, path.replace("\\", "/"), [o.replace("\\", "/") for o in outs])
    return list(dict.fromkeys(out))


def is_form(msg: str) -> bool:
    return msg.startswith(OWN)
