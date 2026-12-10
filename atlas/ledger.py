"""Fact ledger and honest certificate (switch "ledger").

Before a file is written, Atlas lists what it must contain: by code, from the request (numbers, money, dates, times,
emails, URLs, capitalised names, the sign-off, "exactly N <things>"), and from the sources through one short model
call whose answers are KEPT only when their value really appears in the request or the sources. After writing, code
looks for each item in the text (numbers, dates and times in any common format). Misses become check messages that
start with "missing: " or "count: ", so the existing repair path can fix them; whatever is still missing is reported
in the certificate ("Verified." only when every check passed).

Nothing here names a task or matches one task's wording: only kinds of facts. Standard library only."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

OWN = ("missing: ", "count: ")            # prefixes of the messages this module adds to a file's check list
MAX_ITEMS = 12
CODE_ITEMS = 8                             # room is left for the model's items
LEDGER_TOKENS = 170
FACTS_SCHEMA = {"type": "object", "properties": {"facts": {"type": "array", "maxItems": MAX_ITEMS,
                "items": {"type": "string"}}}, "required": ["facts"]}
FACTS_TEXT = ("(Atlas planning step: do not write the text yet.) Which facts from the material above must appear in "
              "{path}? Only facts a reader of that file needs: figures, prices, dates, times, names, conditions, "
              "product terms. Copy each one exactly as the material writes it, as short as possible (under 10 words). "
              "At most 12. Reply as JSON: {{\"facts\": [...]}}; an empty list if the file needs none.")

MONTHS = {m: i + 1 for i, names in enumerate([
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
    ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
    ("december", "dec")]) for m in names}
MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+")
PATHLIKE = re.compile(r"[\w./\\-]*\w\.(?:md|txt|csv|tsv|json|py|js|ts|html|xlsx|docx|pdf)\b", re.I)
DATE_PATTERNS = [
    (re.compile(r"(?<![\d/])(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?![\d/])"), "ymd"),
    (re.compile(r"(?:(\d{4})\s?年\s?)?(\d{1,2})\s?月\s?(\d{1,2})\s?日"), "jp"),
    (re.compile(rf"\b({MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}})\b)?", re.I), "mdy"),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH_RE})\.?\b(?:,?\s+(\d{{4}})\b)?", re.I), "dmy"),
    (re.compile(r"(?<![\d/.])(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?(?![\d/])"), "slash"),
]
TIME_PATTERNS = [
    (re.compile(r"(?<![\d:.])(\d{1,2}):(\d{2})(?::\d{2})?\s?(a\.?m\.?|p\.?m\.?)?(?![\d:])", re.I), "clock"),
    (re.compile(r"(?<![\d:.])(\d{1,2})\s?(a\.?m\.?|p\.?m\.?)(?![a-z])", re.I), "ampm"),
    (re.compile(r"(午前|午後)?\s?(\d{1,2})\s?時(?:\s?(\d{1,2})\s?分)?"), "jp"),
]
BIG = r"\s?(?:million|billion|thousand|mn|bn)\b"
MONEY = re.compile(rf"(?:US\$|[$¥€£]|\b(?:JPY|USD|EUR|GBP)\s?)\s?(?:{NUM})(?:\s?(?:万|[kK]\b)|{BIG})?"
                   rf"|(?:{NUM})(?:\s?万)?\s?(?:円|\byen\b|\bJPY\b|\bUSD\b|\bEUR\b|\bGBP\b|\bdollars?\b|\beuros?\b)", re.I)
PLAIN_NUM = re.compile(rf"(?<![\w.,])(?:{NUM})(?:万|[kK](?![A-Za-z])|{BIG})?(?![\w]|,\d|\.\d)", re.I)
LIMIT_BEFORE = re.compile(r"\b(?:under|below|over|above|max(?:imum)?|min(?:imum)?|at most|at least|no more than|no less "
                          r"than|fewer than|less than|more than|within|up to|exactly|around|about|top|first|last|"
                          r"next|top-)\s*$", re.I)
UNITS_AFTER = re.compile(r"\s?[- ]?(?:words?|characters?|chars?|sentences?|lines?|bullets?|points?|posts?|tweets?|"
                         r"questions?|items?|rows?|paragraphs?|ideas?|tips?|reasons?|steps?|examples?|options?|"
                         r"takeaways?|hashtags?|emails?|files?|slides?|columns?|headlines?|versions?|variants?|"
                         r"drafts?|subject lines?|bullet points?)\b", re.I)
NAME_RE = re.compile(r"(?<![\w@./])[A-Z][\w'’-]*(?:[ \t]+[A-Z][\w'’-]*)*")
NAME_SKIP = set("""i a an the this that these those it its my our your his her their we you he she they
write draft create make summarise summarize read reply send save open turn update fix add build list give use include
mention translate convert produce generate prepare compose extract rewrite edit put take show tell find check run ask
please from using then also after before and or but if when while for with without into onto about each every all any
some one two three four five what which who how why where is are was were be been do does did can could should would
will may might must today tomorrow tonight yesterday monday tuesday wednesday thursday friday saturday sunday january
february march april may june july august september october november december dear hi hello hey thanks thank regards best
sincerely note notes email emails post posts message messages file files folder text code function functions script
task tasks step steps answer english japanese french spanish german chinese korean italian portuguese linkedin twitter
x instagram facebook gmail slack whatsapp youtube tiktok threads markdown python excel word google atlas csv json tsv pdf
html url api sql xml txt md py js ts utf ascii ai llm ok todo output input new old make keep set get let see only just
not no yes so as at by in of on to up""".split())
SIGN_REQUEST = [
    re.compile(r"\b(?i:sign(?:ed|ing)?(?:[ -]?off)?)\s+(?:it\s+|them\s+|this\s+|the\s+\w+\s+)?(?:off\s+)?(?:as|with|by|from)\s+"
               r"([A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,2})"),
    re.compile(r"\bsign[- ]?off\s*[:=]\s*([A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,2})", re.I),
    re.compile(r"\bon behalf of\s+([A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,2})"),
    re.compile(r"\b(?i:signed|signature)\s*[:,=]\s*([A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,2})"),
]
SIGN_STYLE = re.compile(r"^\W*(?:always\s+)?(?:sign[- ]?off|signature|signed(?: by)?|sign(?:ing)?(?: (?:off )?as)?|"
                        r"closing name|from)\s*(?:[:：=\-–]|as)\s*(.+?)\s*$", re.I | re.M)
STYLE_FILE = re.compile(r"style|voice|tone|brand|guide|signature|sign", re.I)
COUNT_NOUN = (r"questions?|sentences?|paragraphs?|posts?|tweets?|bullets?(?:\s+points?)?|points?|items?|ideas?|tips?|"
              r"reasons?|steps?|examples?|options?|takeaways?|lines?|rows?|hashtags?")
COUNT_RE = re.compile(rf"\bexactly\s+(\d+|{'|'.join(WORDS)}|a single|a|an)\s+(?:[\w-]+\s+){{0,2}}?({COUNT_NOUN})\b", re.I)
LISTLINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)


@dataclass
class Item:
    kind: str                 # number money date time email url name text signoff count code
    label: str                # as shown to the writer and in messages
    payload: object = None    # kind-specific, see matches()
    source: str = "request"   # request, or the name of the file that holds it
    sentence: str = ""        # the request sentence it came from (to tell which output file it belongs to)
    n: int = 0                # count items: the number asked for
    noun: str = ""


@dataclass
class Ledger:
    items: list = field(default_factory=list)
    counts: list = field(default_factory=list)
    brain_error: str = ""

    def __bool__(self):
        return bool(self.items or self.counts)


# ---------------------------------------------------------------- normalising
def norm(s: str) -> str:
    """Case, width, whitespace, thousands separators, currency symbols and dashes removed: "¥12,000" == "12000"."""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"[$¥€£]", "", s)
    s = re.sub(r"[^\w\s.@:/]|_", " ", s)
    s = re.sub(r"(?<![\w])[.:/]+|[.:/]+(?![\w])", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _tokens(s: str) -> list[str]:
    return re.findall(r"\w+", norm(s))


_BIGS = {"thousand": 1000, "million": 10**6, "mn": 10**6, "billion": 10**9, "bn": 10**9}


def _dec(tok: str):
    t = tok.strip()
    mult = 1
    w = re.search(r"\s?(thousand|million|billion|mn|bn)$", t, re.I)
    if w:
        t, mult = t[:w.start()], _BIGS[w.group(1).lower()]
    elif t.endswith("万"):
        t, mult = t[:-1], 10000
    elif t[-1:] in "kK":
        t, mult = t[:-1], 1000
    try:
        return Decimal(t.replace(",", "")) * mult
    except InvalidOperation:
        return None


def _money_value(s: str):
    m = re.search(rf"({NUM})(\s?万|\s?[kK]\b|{BIG})?", s, re.I)
    return _dec(m.group(1) + (m.group(2) or "").strip()) if m else None


def _date_cands(kind, g):
    """-> (year or None, {(month, day), ...}) or None when it is not a real date."""
    try:
        if kind == "ymd":
            y, a, b = int(g[0]), int(g[1]), int(g[2])
            cands = {(a, b)} if 1 <= a <= 12 and 1 <= b <= 31 else set()
            return (y, cands) if cands else None
        if kind == "jp":
            y = int(g[0]) if g[0] else None
            m, d = int(g[1]), int(g[2])
            return (y, {(m, d)}) if 1 <= m <= 12 and 1 <= d <= 31 else None
        if kind == "mdy":
            m, d = MONTHS[g[0].lower()], int(g[1])
            y = int(g[2]) if g[2] else None
        elif kind == "dmy":
            d, m = int(g[0]), MONTHS[g[1].lower()]
            y = int(g[2]) if g[2] else None
        else:
            a, b = int(g[0]), int(g[1])
            y = int(g[2]) if g[2] else None
            if y is not None and y < 100:
                y += 2000
            cands = {(x, z) for x, z in ((a, b), (b, a)) if 1 <= x <= 12 and 1 <= z <= 31}
            return (y, cands) if cands else None
        return (y, {(m, d)}) if 1 <= m <= 12 and 1 <= d <= 31 else None
    except (ValueError, KeyError):
        return None


def _time_cands(kind, g):
    """-> set of minutes since midnight it may mean, or None."""
    try:
        if kind == "clock":
            h, mi, ap = int(g[0]), int(g[1]), (g[2] or "").lower().replace(".", "")
        elif kind == "ampm":
            h, mi, ap = int(g[0]), 0, g[1].lower().replace(".", "")
        else:
            h, mi = int(g[1]), int(g[2] or 0)
            ap = {"午前": "am", "午後": "pm"}.get(g[0] or "", "")
        if not (0 <= h <= 24 and 0 <= mi <= 59):
            return None
        if ap.startswith("p"):
            return {((h % 12) + 12) * 60 + mi}
        if ap.startswith("a"):
            return {(h % 12) * 60 + mi}
        if 1 <= h <= 12:
            return {h * 60 + mi, ((h % 12) + 12) * 60 + mi}
        return {(h % 24) * 60 + mi}
    except ValueError:
        return None


def scan(text: str, limits_filter=False):
    """Every email, URL, date, time, money amount and plain number in the text, each once, in this order of priority.
    -> list of (kind, label, payload, (start, end)). With limits_filter, plain numbers that are limits or counts
    ("under 280", "5 points") are left out."""
    out, taken = [], []

    def free(a, b):
        return all(b <= x or a >= y for x, y in taken)

    def add(kind, label, payload, a, b):
        taken.append((a, b))
        out.append((kind, label, payload, (a, b)))
    for m in PATHLIKE.finditer(text):
        taken.append(m.span())
    for rx, kind in ((EMAIL, "email"), (URL, "url")):
        for m in rx.finditer(text):
            if free(*m.span()):
                lab = m.group(0).rstrip(".,;:!?)")
                add(kind, lab, lab.lower(), m.start(), m.start() + len(lab))
    for rx, k in DATE_PATTERNS:
        for m in rx.finditer(text):
            if free(*m.span()):
                got = _date_cands(k, m.groups())
                if got:
                    add("date", m.group(0).strip(), got, *m.span())
    for rx, k in TIME_PATTERNS:
        for m in rx.finditer(text):
            if free(*m.span()):
                got = _time_cands(k, m.groups())
                if got:
                    add("time", m.group(0).strip(), got, *m.span())
    for m in MONEY.finditer(text):
        if free(*m.span()):
            v = _money_value(m.group(0))
            if v is not None:
                add("money", m.group(0).strip(), v, *m.span())
    for m in PLAIN_NUM.finditer(text):
        a, b = m.span()
        if not free(a, b):
            continue
        if limits_filter and (LIMIT_BEFORE.search(text[max(0, a - 20):a]) or UNITS_AFTER.match(text[b:b + 30])):
            continue
        v = _dec(m.group(0))
        if v is not None:
            add("number", m.group(0), v, a, b)
    return sorted(out, key=lambda x: x[3])


def _bare_year(it) -> bool:
    return it[0] == "number" and it[2] == it[2].to_integral_value() and 1900 <= it[2] <= 2100 and len(it[1]) == 4


# ---------------------------------------------------------------- output side
def _facts_of(text: str) -> dict:
    """What a text contains, in comparable form."""
    s = scan(text)
    decs = {v for k, _, v, _ in s if k in ("number", "money")}
    for m in re.finditer(PLAIN_NUM, text):       # also numbers inside dates and times ("December 12" holds 12)
        v = _dec(m.group(0))
        if v is not None:
            decs.add(v)
    return {"dates": [p for k, _, p, _ in s if k == "date"], "times": [p for k, _, p, _ in s if k == "time"],
            "decs": decs, "low": text.lower(), "norm": norm(text), "toks": set(_tokens(text))}


LABEL_WORDS = set("""deadline price prices cost costs fee fees total date dates time times when where who what why how rate rates
offer offers discount deal note notes details detail info information subject title topic summary key fact facts reminder
amount address contact phone email website link event venue location""".split())
_stem = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") else w


def content_words(v: str) -> list[str]:
    """The words of a quoted fact that carry content: no stopwords, no label words ("Deadline:", "Price:")."""
    return [t for t in _tokens(v) if t not in NAME_SKIP and t not in LABEL_WORDS and (len(t) > 1 or t.isdigit())]


def matches(item: Item, facts: dict) -> bool:
    k, p = item.kind, item.payload
    if k in ("number", "money"):
        if p in facts["decs"]:
            return True
        return k == "number" and p == p.to_integral_value() and 0 <= p <= 20 and \
            [w for w, i in WORDS.items() if i == int(p)][0] in facts["toks"]
    if k == "date":
        y, cands = p
        return any(cands & pc and (y is None or py is None or y == py) for py, pc in facts["dates"])
    if k == "time":
        return any(p & q for q in facts["times"])
    if k in ("email", "url"):
        core = re.sub(r"^(?:https?://)?(?:www\.)?", "", p).rstrip("/")
        return core in re.sub(r"https?://(?:www\.)?|www\.", "", facts["low"])
    if k == "code":
        return re.search(rf"(?<![\w.]){re.escape(item.label)}(?![\w])", facts["raw"]) is not None
    # name, signoff, text
    v = norm(item.label)
    if not v:
        return True
    if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", facts["norm"]):
        return True
    if k != "text":
        return False
    cw = p if isinstance(p, list) else content_words(item.label)
    have = {_stem(t) for t in facts["toks"]}
    return len(cw) >= 1 and sum(1 for w in cw if _stem(w) in have) >= 0.8 * len(cw)


def count_units(text: str, noun: str, path: str = "") -> int:
    n = noun.lower()
    if n.startswith("question"):
        return len(re.findall(r"[?？]", text))
    if n.startswith("sentence"):
        return len([x for x in re.split(r"(?<=[.!?。！？])\s+|(?<=[。！？])", text.strip()) if x.strip()])
    if n.startswith("hashtag"):
        return len(re.findall(r"(?<!\w)#\w+", text))
    lines = [l for l in text.splitlines() if l.strip()]
    if n.startswith("line"):
        return len(lines)
    if n.startswith("row"):
        return max(0, len(lines) - (1 if path.lower().endswith((".csv", ".tsv")) else 0))
    blocks = [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip() and not re.match(r"\s*#", b)]
    if n.startswith(("paragraph", "post", "tweet")):
        return len(blocks) if len(blocks) > 1 else (len(LISTLINE.findall(text)) or len(blocks))
    return len(LISTLINE.findall(text)) or len(blocks)       # bullets, points, items, ideas ...


# ---------------------------------------------------------------- building
def _sentence_at(text: str, a: int) -> str:
    """The sentence around position a (a full stop inside a file name or number does not end it)."""
    stop = re.compile(r"[.!?。](?=\s|$)|\n")
    ends = [m.end() for m in stop.finditer(text[:a])]
    after = stop.search(text[a:])
    return text[ends[-1] if ends else 0:a + after.start() if after else len(text)]


def _belongs(item: Item, path: str, outs) -> bool:
    """A request sentence that names only another output file does not bind this one."""
    others = [o for o in (outs or []) if o != path]
    s = item.sentence.lower().replace("\\", "/")
    named = lambda o: o.lower() in s or o.lower().rsplit("/", 1)[-1] in s
    return not (others and any(named(o) for o in others) and not named(path))


def is_code_path(path: str) -> bool:
    return path.lower().endswith((".py", ".js", ".ts"))


def is_data_path(path: str) -> bool:
    return path.lower().endswith((".csv", ".tsv", ".json"))


def from_request(request: str, path: str, outs=None, sources=()) -> Ledger:
    led = Ledger()
    items = []
    if is_code_path(path):
        names = []
        for m in re.finditer(r"\b(?:function|def|method|class)\s+(?:called|named)?\s*[`'\"]?([A-Za-z_]\w*)", request):
            names.append(m.group(1))
        names += re.findall(r"`([A-Za-z_]\w*)(?:\(\))?`", request)
        names += re.findall(r"\b([A-Za-z_]\w*)\(", request)
        stop = {"def", "class", "function", "the", "a", "an", "and", "or", "of", "to", "in", "for", "with", "called", "named"}
        for n in dict.fromkeys(names):
            if n.lower() not in stop and len(n) > 1:
                items.append(Item("code", n, sentence=_sentence_at(request, request.find(n))))
        read = {n.replace("\\", "/").rsplit("/", 1)[-1].lower() for n, _ in _source_pairs(sources)}
        for m in PATHLIKE.finditer(request):
            base = m.group(0).replace("\\", "/")
            if base.rsplit("/", 1)[-1].lower() in read:
                continue                     # an input the code was given (a spec), not a name the code must contain
            if base != path and base.rsplit("/", 1)[-1] != path.rsplit("/", 1)[-1] and not base.startswith("http"):
                items.append(Item("code", base.rsplit("/", 1)[-1], sentence=_sentence_at(request, m.start())))
        for kind, label, payload, (a, b) in scan(request):
            if kind in ("email", "url"):
                items.append(Item(kind, label, payload, sentence=_sentence_at(request, a)))
    else:
        masked = request
        for kind, label, payload, (a, b) in scan(request, limits_filter=True):
            if _bare_year((kind, label, payload)):
                masked = masked[:a] + " " * (b - a) + masked[b:]
                continue
            items.append(Item(kind, label, payload, sentence=_sentence_at(request, a)))
            masked = masked[:a] + " " * (b - a) + masked[b:]
        masked = PATHLIKE.sub(lambda m: " " * len(m.group(0)), masked)
        src_norm = " ".join(norm(x) for x in sources)
        quoted = lambda n: any(n in q for q in re.findall(r"[\"“]([^\"”]+)[\"”]", request))
        signed = {_signname(m.group(1)) for m in (rx.search(request) for rx in SIGN_REQUEST) if m}
        masked = re.sub(rf"\b(?:{MONTH_RE})\b", lambda m: " " * len(m.group(0)), masked, flags=re.I)
        for m in NAME_RE.finditer(masked):
            words = m.group(0).split()
            start = m.start()
            at_start = not masked[:start].strip() or re.search(r"[.!?:\n\"“(\-*•]\s*$", masked[:start]) is not None
            while words and words[0].lower().strip("'’") in NAME_SKIP:
                words.pop(0)
                at_start = False
            while words and words[-1].lower().strip("'’") in NAME_SKIP:
                words.pop()
            if not words:
                continue
            name = " ".join(words)
            if len(words) == 1 and (at_start and m.group(0).split()[0] == words[0]) and not quoted(name):
                continue
            if len(name) < 3:
                continue
            # a capitalised style word ("in a Friendly tone") is not a name: it must be in a source, be 2+ capitalised
            # words not at the start of a sentence, be in quotes, or be the sign-off name
            if not (len(words) >= 2 and not at_start or norm(name) in src_norm or quoted(name) or name in signed):
                continue
            items.append(Item("name", name, sentence=_sentence_at(request, start)))
        for rx in SIGN_REQUEST:
            m = rx.search(request)
            if m:
                items.append(Item("signoff", _signname(m.group(1)), sentence=_sentence_at(request, m.start())))
                break
        else:
            for src in sources:
                head = src.split("\n", 1)[0]
                if head.startswith("[file:") and STYLE_FILE.search(head):
                    m = SIGN_STYLE.search(src.split("\n", 1)[-1])
                    if m and 1 <= len(m.group(1)) <= 40:
                        items.append(Item("signoff", m.group(1).strip(" .,*_"), source=head[6:].strip(" ]")))
                        break
        for m in COUNT_RE.finditer(request):
            w = m.group(1).lower()
            n = int(w) if w.isdigit() else WORDS.get(w, 1)
            led.counts.append(Item("count", f"exactly {n} {m.group(2).lower()}", n=n, noun=m.group(2),
                                   sentence=_sentence_at(request, m.start())))
    seen, kept = set(), []
    for it in items:
        key = (it.kind if it.kind not in ("name", "signoff") else "n", norm(it.label) if it.kind in ("name", "signoff", "code")
               else str(it.payload if it.kind not in ("date", "time") else it.label))
        if key in seen or not _belongs(it, path, outs):
            continue
        seen.add(key)
        kept.append(it)
    led.items = kept[:CODE_ITEMS]
    led.counts = [c for c in led.counts if _belongs(c, path, outs)]
    return led


_SENTENCE_DOT = re.compile(r"(?<!Dr)(?<!Mr)(?<!Mrs)(?<!Ms)(?<!Prof)\.(?=\s|$)")


def _signname(g: str) -> str:
    """The name a sign-off request gives, cut at the end of its sentence ("Hanako. Include exactly one ..." -> "Hanako")."""
    return _SENTENCE_DOT.split(g)[0].strip(" .,")


def _source_pairs(sources):
    pairs = []
    for s in sources:
        m = re.match(r"\[file: ([^\]]+)\]\n", s)
        pairs.append((m.group(1) if m else "material", s))
    return pairs


def decompose(v: str, hay=None) -> list:
    """A quoted fact -> its typed values (dates, money, numbers, times, emails, URLs) and proper names, as Items.
    Bare years and label words ("Deadline:") are left out; with `hay` (normalised sources) a name must appear in it."""
    items, masked = [], v
    for kind, label, payload, (a, b) in scan(v):
        masked = masked[:a] + " " * (b - a) + masked[b:]
        if not _bare_year((kind, label, payload)):
            items.append(Item(kind, label, payload))
    for m in NAME_RE.finditer(masked):
        words, start = m.group(0).split(), m.start()
        first = not masked[:start].strip() or re.search(r"[.!?:\n]\s*$", masked[:start]) is not None
        skip = lambda w: w.lower().strip("'’") in NAME_SKIP or w.lower().strip("':") in LABEL_WORDS
        while words and skip(words[0]):
            words.pop(0)
            first = False
        while words and skip(words[-1]):
            words.pop()
        name = " ".join(words).strip(":")
        if len(name) < 3 or (len(words) == 1 and first):
            continue
        if hay is None or re.search(rf"(?<!\w){re.escape(norm(name))}(?!\w)", hay):
            items.append(Item("name", name))
    return items


def lost(old: str, new: str, sources) -> list[str]:
    """Numbers, money, dates, times and proper names that the sources have and `old` contained but `new` no longer does."""
    src = " ".join(sources)
    have = _facts_of(src)
    have["raw"] = ""
    f = _facts_of(new)
    f["raw"] = new
    return [it.label for it in decompose(old, norm(src)) if it.kind not in ("email", "url")
            and (it.kind == "name" or matches(it, have)) and not matches(it, f)]


def add_facts(led: Ledger, request: str, sources, raw_values) -> Ledger:
    """Keep the model's values only when they really appear in the request or the sources. No invented requirements."""
    pairs = _source_pairs(sources)
    hay = [("request", request)] + pairs
    have = [{"name": n, "facts": _facts_of(t), "norm": norm(t)} for n, t in hay]
    known = {(it.kind, norm(it.label)) for it in led.items}
    room = MAX_ITEMS - len(led.items)
    for raw in raw_values if isinstance(raw_values, list) else []:
        if room <= 0:
            break
        v = str(raw).strip().strip("\"'")
        if not (2 <= len(v) <= 120) or len(v.split()) > 14:
            continue
        new = decompose(v, " ".join(h["norm"] for h in have))
        if not new:
            cw = content_words(v)
            new = [Item("text", v, cw)] if cw else []
        for item in new:
            if room <= 0:
                break
            src = next((h["name"] for h in have if matches_in_source(item, h)), None)
            if src is None:
                continue
            key = (item.kind, norm(item.label))
            grp = lambda k: "number" if k == "money" else k       # "12000" and "¥12,000" are one fact
            if key in known or any(grp(i.kind) == grp(item.kind) and i.kind in ("number", "money", "date", "time") and
                                   i.payload == item.payload for i in led.items):
                continue
            known.add(key)
            item.source = src
            led.items.append(item)
            room -= 1
    return led


def matches_in_source(item: Item, h: dict) -> bool:
    f = dict(h["facts"])
    f["raw"] = ""
    return matches(item, f)


# ---------------------------------------------------------------- checking and wording
def check(led: Ledger, text: str, path: str = "") -> list[str]:
    """Messages for what is not in the text ("missing: ..." / "count: ..."); [] when everything is found."""
    if not led:
        return []
    f = _facts_of(text)
    f["raw"] = text
    out = []
    for it in led.items:
        if not matches(it, f):
            out.append(f"missing: {it.label}" + (f" ({it.source})" if it.source != "request" else ""))
    for c in led.counts:
        got = count_units(text, c.noun, path)
        if got != c.n:
            out.append(f"count: asked for exactly {c.n} {c.noun.lower()}, the text has {got}")
    return out


def hint(led: Ledger) -> str:
    """For the writer: what must be in the text, with the literal values."""
    parts = [it.label for it in led.items if it.kind != "code"]
    parts += [it.label for it in led.items if it.kind == "code"]
    s = ""
    if parts:
        s = "Must contain (write each exactly like this): " + "; ".join(parts)[:700] + "."
    if led.counts:
        s += " Counts to respect: " + "; ".join(c.label for c in led.counts) + "."
    return s.strip()


def repair_text(led: Ledger, fails: list[str]) -> str:
    miss = [f for f in fails if f.startswith(OWN)]
    if not miss:
        return ""
    return (" Required items the draft is missing: " + "; ".join(m.split(": ", 1)[1] for m in miss) +
            ". Add each one naturally where it fits, and keep everything else in the text unchanged.")


def parse_reply(text: str, salvage=None):
    """The model's reply -> list of strings ([] when unusable)."""
    try:
        got = json.loads(text)
    except Exception:
        got = salvage(text)[0] if salvage else None
    facts = got.get("facts") if isinstance(got, dict) else None
    return [x for x in facts if isinstance(x, str)] if isinstance(facts, list) else []


# ---------------------------------------------------------------- certificate
ROWS_NOTE = "rows: filter and columns chosen by the model, not independently checked"

def certificate(cert: dict, ok: bool):
    """-> (verified, not_verified). `cert` maps each output file to its list of what is not verified.
    verified is None when no output file was checked at all (nothing to certify) and the task did not fail."""
    why = []
    many = len(cert) > 1
    for path, reasons in cert.items():
        for r in reasons:
            why.append(f"{r} [{path}]" if many else r)
    if not ok:
        return False, why or ["the task did not finish"]
    if not cert:
        return None, []
    return (not why), why


def stamp(answer: str, verified, why: list[str]) -> str:
    if verified is None:
        return answer
    if verified:
        return "Verified. " + answer
    shown = "; ".join(why[:4]) + (f"; and {len(why) - 4} more" if len(why) > 4 else "")
    return f"Not verified: {shown}. " + answer
