"""Contracts: checks written in code that a piece of written text must pass before Atlas
keeps it. Derived automatically from the request, the file being written and what was read.

These are the checks Atlas itself can see (used to pick the best of several candidates).
The benchmark's hidden scoring lives elsewhere (bench/strict_checks.py) on purpose, so Atlas
can't "game" the score it is graded on.
"""
import difflib
import re
import unicodedata
from datetime import date

from .figures import has_number
from .plan import PATH

URL = re.compile(r"https?://\S+")


def x_length(text: str) -> int:
    """X/Twitter weighted length: links count 23, wide (CJK) characters count 2."""
    text = URL.sub("x" * 23, text.strip())
    return sum(2 if ord(ch) > 0x10FF else 1 for ch in text)


def shingles(text: str, n: int = 6) -> set:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def copy_ratio(text: str, source: str, n: int = 6) -> float:
    """Share of the text's 6-word runs that appear word-for-word in the source."""
    a = shingles(text, n)
    return len(a & shingles(source, n)) / len(a) if a else 0.0


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


NUM = re.compile(r"\d[\d,.:]*")
THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
LIST_NO = re.compile(r"(?m)^[ \t]*(?:[-*>#]+[ \t]*)?\d{1,3}[.)](?=[ \t])")       # "11. " or "## 12) " at the start of a line


def numbers(text: str, commas="number") -> set:
    """The numbers a text states. A comma is part of a number only in "150,000" (commas="number"); "12,14" is two
    numbers. commas="cells" is for a table that was written (every comma separates); commas="both" is for the
    material, read generously: a row "2026-11,14,3.2,5" gives 14 and 3.2 as well, and a time 14:30 also 14 and 30."""
    out = set()
    for m in NUM.findall(unicodedata.normalize("NFKC", text)):   # full-width digits (１２月１９日) are the same numbers
        v = m.rstrip(".,:")
        if commas == "both":
            forms = [v.replace(",", "")] + re.split(r"[,:]", v)
        elif "," in v and (commas == "cells" or not THOUSANDS.fullmatch(v)):
            forms = v.split(",")
        else:
            forms = [v.replace(",", "")]
        for w in forms:
            w = w.strip(".:")
            if w and not (w.isdigit() and int(w) <= 10):      # list numbering / small counts are fine
                out.add(w)
    return out


def same_number(n: str, a: str) -> bool:
    """Is the number n of a written text the number a of the material? The same digits, the same value (3.50 and
    3.5, 09 and 9) or the same time or version written a little differently (9:30 and 09:30).
    The first rule said "one is part of the other". First real run of v0.7 on the 8B (Daily-10 T9a, 5 December): a
    reply with an invented "85%" and "145,000 JPY" passed, because today's day, 5, is part of both."""
    if n == a:
        return True
    try:
        return float(n) == float(a)
    except ValueError:
        short, long = sorted((n, a), key=len)
        return len(short) >= 3 and short in long and 5 * len(short) >= 3 * len(long)


# A line the owner marked as not for other eyes. First real run of v0.7 (Qwen3-4B, Fresh-12 F10): "Private: I have used
# 65 hours of the 80 I budgeted ... Do NOT tell the client this." went into the status update for the client.
# Only clear marks count ("Private:" at the start of a line, "do not tell ..."), never the plain word "private", and
# not a writing rule such as "Never mention late fees" (Fresh-12 F9's policy file: that line is a rule, not a secret).
PRIVATE = re.compile(r"(?i)^\s*(?:[-*>•]\s*)?[\[(]?(?:private|confidential|internal(?: only| note)?|note to self|personal note)[\])]?\s*[:—-]"
                     r"|\b(?:do not|don'?t) (?:tell|share|forward|show)\b|\bnot (?:for sharing|to be shared)\b"
                     r"|\boff the record\b|\bfor my eyes only\b")


def private_numbers(sources) -> set:
    """Numbers written only on lines the material marks as private."""
    priv, pub = set(), set()
    for s in sources:
        for line in s.splitlines():
            (priv if PRIVATE.search(line) else pub).update(numbers(line))
    return priv - pub


# ---------- v0.7 C4: every output gets its own checklist from the request ----------
UNIT = r"(characters|chars|words|sentences|posts|tweets|lines|bullets|points|paragraphs)"      # when checking: chars = characters, tweets = posts
UNITS = {"chars": "characters", "tweets": "posts"}
RANGE = re.compile(r"\b(\d+)\s*(?:to|-|–)\s*(\d+)\s+" + UNIT, re.I)
LIMIT = re.compile(r"\b(under|below|less than|fewer than|at most|max(?:imum)?(?: of)?|up to|no more than|within|"
                   r"at least|over|more than|min(?:imum)?(?: of)?)\s+(\d[\d,]*)\s+" + UNIT, re.I)
CHANNELS = {"x", "twitter", "tweet", "thread", "threads", "facebook", "fb", "linkedin", "instagram", "note", "blog",
            "youtube", "tiktok"}
OTHER_POSTS = {"linkedin", "facebook", "fb", "instagram", "note", "blog"}


def name_tokens(path):
    return [t for t in re.split(r"[_\-. ]+", path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower())
            if t and not t.isdigit()]


def constraints(request):
    """[(position, unit, low, high)] in reading order: "under 280 characters", "4 to 8 posts", "at least 3 posts"."""
    out, taken = [], []
    for m in RANGE.finditer(request):
        out.append((m.start(), m.group(3).lower(), int(m.group(1)), int(m.group(2))))
        taken.append((m.start(), m.end()))
    for m in LIMIT.finditer(request):
        if any(a <= m.start() < b or a < m.end() <= b for a, b in taken):
            continue
        n, w = int(m.group(2).replace(",", "")), m.group(1).lower()
        lower = w in ("at least", "over", "more than") or w.startswith("min")
        out.append((m.start(), m.group(3).lower(), n if lower else None, None if lower else n))
    return sorted(out, key=lambda c: c[0])


def bind(request, outs):
    """Each stated limit goes to the output whose channel word comes last before it in the same sentence
    (Daily-10 T2a: "for X (under 280 characters) and for Facebook": the limit is X's, not Facebook's)."""
    low, marks = request.lower(), []
    for p in outs:
        for tok in name_tokens(p):           # "x" in posts/x.md matches "for X (under 280...", never the path itself
            marks += [(m.start(), p) for m in re.finditer(r"(?<![\w/.-])" + re.escape(tok) + r"(?![\w/-]|\.\w)", low)]
    res = {p: [] for p in outs}
    for pos, unit, lo, hi in constraints(request):
        start = max(low.rfind(". ", 0, pos), low.rfind(";", 0, pos)) + 1
        before = [(mp, p) for mp, p in marks if start <= mp < pos]
        everyone = len(outs) == 1 or not before or re.search(r"\b(each of them|both|all of them)\b", low[max(0, pos - 30):pos])
        for p in (outs if everyone else [max(before)[1]]):
            res[p].append((unit, lo, hi))
    return res


def describe(unit, lo, hi):
    unit = UNITS.get(unit, unit)
    if lo is not None and hi is not None:
        return f"{lo} to {hi} {unit}"
    return f"at least {lo} {unit}" if lo is not None else f"at most {hi} {unit}"


TITLE, WORD = r"(?:(?:Dr|Mr|Ms|Mrs|Prof)\.?\s+)?", r"[A-Z][a-z][\w'’-]*"
NAME = "(" + TITLE + WORD + r"(?:\s+" + WORD + r"){0,2})"
WHO = [re.compile(r"\b(?:send|sent|sending|forward|email|e-mail|mail|message|reply|respond|write)\s+(?:(?:it|this|that|them|one)\s+)?(?:back\s+)?to\s+" + NAME),
       re.compile(r"\b(?:email|e-mail|message|letter|note|reply|update|quote|proposal|reminder|invoice)\s+(?:to|for)\s+" + NAME),
       re.compile(r"(?:^|[.;]\s+)" + NAME + r"\s+(?:emailed|e-mailed|messaged|wrote|asked|called|contacted|sent)\b")]
NOT_A_PERSON = set("x twitter facebook linkedin instagram youtube tiktok threads note slack line whatsapp gmail english japanese python markdown "
                   "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december".split())


def recipient(request, first_source=""):
    """Who the text is for, or None (Fresh-12 F10: a status update with no greeting, not addressed to Dr. Kuroda)."""
    clean = lambda w: re.sub(r"['’]s$", "", w.lower().rstrip("."))
    for rx in WHO:
        for m in rx.finditer(request):
            name = m.group(1).strip()
            if clean(name.split()[0]) not in NOT_A_PERSON and clean(name.split()[-1]) not in NOT_A_PERSON:
                return name
    if re.search(r"\b(reply|respond|answer)", request, re.I):                    # a reply goes to the sender of the message
        m = re.search(r"(?im)^from:\s*([^<\n]+?)\s*(?:<|$)", first_source)
        if m and re.fullmatch(TITLE + WORD + r"(?:\s+" + WORD + r"){1,2}", m.group(1).strip()):
            return m.group(1).strip()
    return None


def addressed(text, who):
    """One word of the name (titles excluded) in the first 300 characters."""
    words = [w for w in re.findall(r"[A-Za-z][\w'’-]+", who) if w.rstrip(".").lower() not in ("dr", "mr", "ms", "mrs", "prof")]
    head = text[:300].lower()
    return any(w.lower() in head for w in words)


def count_words(t):
    """Latin words plus half the number of CJK characters."""
    return len(re.findall(r"[A-Za-z0-9’'_-]+", t)) + sum(1 for ch in t if ord(ch) > 0x2E7F) // 2


def count_posts(t):
    return len([b for b in re.split(r"\n\s*\n", t.strip()) if b.strip()])


EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CJK = re.compile("[⺀-鿿가-힯豈-﫿＀-￯]")     # kana, kanji, hangul, full-width forms


# First 4B run of v0.7 (Fresh-12 F7): the material says "14:00 to 16:00", the Facebook post said "at 2:00 PM". The owner's
# times are the material's: a 12-hour time goes back into the form the material uses, when the material has that very
# time and never writes AM/PM itself. No model.
TWELVE = re.compile(r"(?<![\d:.,-])(\d{1,2})(?::(\d{2}))?\s?([AaPp])\.?[Mm]\b(?:\.(?=\s+[a-z]))?")
PAIR = re.compile(r"\d\s*(?:-|–|—|~|to|until|till|and)\s*$")


def clock(text, sources):
    src = "\n".join(sources)
    if TWELVE.search(src):
        return text

    def put(m):
        hour, minute = int(m.group(1)), m.group(2) or "00"
        # "2:00 - 4:00 PM", "from 2 to 4 PM": the first time has no AM/PM of its own, so the pair stays as written
        if not 1 <= hour <= 12 or int(minute) > 59 or PAIR.search(m.string[:m.start()]):
            return m.group(0)
        hour = hour % 12 + (12 if m.group(3) in "Pp" else 0)
        for form in (f"{hour}:{minute}", f"{hour:02d}:{minute}"):
            if re.search(r"(?<![\d:])" + form + r"(?![\d:])", src):
                return form
        return m.group(0)
    return TWELVE.sub(put, text)


def tidy(text, hit_limit=False):
    """No model, prose only (Fresh-12 F4: a hashtag loop ran to the token cap; model chatter around the text)."""
    lines = text.strip().splitlines()
    if lines and re.match(r"(?i)^(?:(?:here(?:'|’)?s|here is|here are|below is)\b|(?:sure|certainly)[,!.]).*:\s*$", lines[0].strip()):
        lines = lines[1:]
    while lines and re.match(r"(?i)^\W*(note:|\(note\b|\*\*note|\(?\d+ characters?\)?$|character count)", lines[-1].strip()):
        lines = lines[:-1]
    t = "\n".join(lines).strip()
    if hit_limit:
        # the last word may be cut in half. Only a word with a space before it: Japanese has no spaces, and the old
        # "cut at the last space" threw away everything after the last Latin word of a Japanese text (Fresh F7, note.com)
        m = re.search(r"\S+$", t)
        if m and m.start() > 0 and re.search(r"\w$", t) and not CJK.search(m.group(0)):
            t = t[:m.start()].rstrip()
    key = lambda ln: re.sub(r"\W+", " ", ln.lower()).strip()
    count, seen, kept = {}, set(), []
    for ln in t.splitlines():
        count[key(ln)] = count.get(key(ln), 0) + 1
    for ln in t.splitlines():                              # a line written 3+ times is a loop: keep it once
        k = key(ln)
        if len(k) > 12 and count[k] >= 3 and k in seen:
            continue
        seen.add(k)
        kept.append(ln)
    t = "\n".join(kept)
    if len(re.findall(r"#\w+", t)) > 8:                    # hashtags: each once, eight at most
        used = []

        def keep(m):
            if m.group(0).lower() in used or len(used) >= 8:
                return ""
            used.append(m.group(0).lower())
            return m.group(0)
        t = re.sub(r"[ \t]{2,}", " ", re.sub(r"#\w+", keep, t))
    t = "\n".join(l.rstrip() for l in t.strip().splitlines())
    last = t.splitlines()[-1] if t else ""
    if hit_limit and last and not re.search(r"[.!?。！？)\"”」』）]$", last) and not re.fullmatch(r"(#\w+\s*)+", last):
        # a cut-off sentence is dropped: back to the last sentence end, or to the end of the line before it
        cut = max(t.rfind(m) for m in (". ", ".\n", "!", "?", "。", "！", "？"))
        cut = max(cut, t.rfind("\n") - 1)
        if cut > len(t) * 0.5:
            t = t[:cut + 1]
    return t.strip() + "\n"


def request_columns(request):
    """['name', 'company', 'email'] from "with columns name, company, email, one row per person"."""
    m = re.search(r"\bcolumns?\s*:?\s*([^.;\n]+)", request, re.I)
    if not m:
        return []
    part = re.split(r",?\s*\b(?:one row|no duplicates|unique|and save|save|sorted)\b", m.group(1), flags=re.I)[0]
    return [c.strip() for c in re.split(r",|\band\b", part) if c.strip()]


def tidy_csv(text, request, path=""):
    """Header exactly as asked; identical rows dropped; one row per e-mail address when the request says "one row per",
    "no duplicates" or "unique" (Fresh-12 F12: Ryo Takeda twice, same e-mail)."""
    import csv
    import io
    delim = "\t" if path.lower().endswith(".tsv") else ","
    try:
        rows = [r for r in csv.reader(io.StringIO(text.strip()), delimiter=delim) if any(c.strip() for c in r)]
    except csv.Error:
        return text
    if not rows:
        return text
    cols, norm = request_columns(request), lambda r: [re.sub(r"\s+", "", c).lower() for c in r]
    changed = False
    if cols and len(cols) == len(rows[0]) and norm(rows[0]) == norm(cols) and rows[0] != cols:
        rows[0], changed = cols, True
    kept, seen = [rows[0]], {tuple(rows[0])}
    for r in rows[1:]:
        if tuple(r) in seen:
            changed = True
            continue
        seen.add(tuple(r))
        kept.append(r)
    # "everyone who has an email address": a row without one does not belong in the list. First real run of v0.7
    # (Qwen3-4B, Fresh-12 F12): a contact without e-mail was listed with a phone number in the email column.
    mail = [i for i, h in enumerate(kept[0]) if "mail" in h.lower()]
    if mail and re.search(r"\b(?:who|that|which) ha(?:s|ve) an? e-?mail\b|\bwith an? e-?mail(?: address)?\b", request, re.I):
        having = [r for r in kept[1:] if mail[0] < len(r) and EMAIL.search(r[mail[0]])]
        if having and len(having) < len(kept) - 1:
            kept, changed = [kept[0]] + having, True
    body = kept[1:]
    if re.search(r"\bone row per\b|\bno duplicates\b|\bunique\b", request, re.I) and body:
        for i in range(len(rows[0])):
            vals = [r[i].strip() for r in body if i < len(r)]
            if vals and sum(1 for v in vals if EMAIL.fullmatch(v)) >= 0.8 * len(vals):
                first, out = set(), [kept[0]]
                for r in body:
                    k = r[i].strip().lower() if i < len(r) else ""
                    if k and k in first:
                        changed = True
                        continue
                    first.add(k)
                    out.append(r)
                kept = out
                break
    if not changed:
        return text
    buf = io.StringIO()
    csv.writer(buf, delimiter=delim, lineterminator="\n").writerows(kept)
    return buf.getvalue()


def csv_problems(text, request, sources, path):
    """Every row has the header's number of fields; "everyone/all/each" with an e-mail column: every e-mail address
    in the sources is present."""
    import csv
    import io
    delim = "\t" if path.lower().endswith(".tsv") else ","
    try:
        rows = [r for r in csv.reader(io.StringIO(text.strip()), delimiter=delim) if any(c.strip() for c in r)]
    except csv.Error as e:
        return [f"the table cannot be read: {e}"]
    out = []
    if rows:
        bad = [i + 1 for i, r in enumerate(rows) if len(r) != len(rows[0])]
        if bad:
            out.append(f"row(s) {bad[:5]} do not have the header's {len(rows[0])} fields")
        if re.search(r"\b(everyone|everybody|all|each)\b", request, re.I) and any("mail" in h.lower() for h in rows[0]):
            have = text.lower()
            missing = sorted({e.lower() for s in sources for e in EMAIL.findall(s)} - set(EMAIL.findall(have)))
            if missing:
                out.append("e-mail addresses from the material are missing: " + ", ".join(missing[:5]))
    return out


# The text to write is itself a table: "make a CSV of ...", "as a table", "into a spreadsheet" (a NEW one: "a", not
# "the"). The first rule looked for the word csv anywhere in the request, file names included, so "using clients.csv,
# write an e-mail to ..." made the e-mail a data file: the writer was told "Output only the data itself (for CSV: the
# exact header asked for ...)" and the checks for prose were switched off.
DATA_OUT = re.compile(r"\b(?:make|create|build|produce|generate|export|prepare|compile|write|draw up|give me)\s+(?:me\s+)?an?\s+"
                      r"(?:[\w-]+\s+){0,2}(?:csv|tsv|table|spreadsheet)\b"
                      r"|\b(?:as|into|in)\s+an?\s+(?:[\w-]+\s+)?(?:csv|tsv|table|spreadsheet)\b"
                      r"|\b(?:as|into)\s+(?:csv|tsv|table|spreadsheet)\b", re.I)

# confident status words a model tends to make up when it hasn't read the facts
STATUS_CLAIMS = [r"\bon track\b", r"\bno (major |significant )?(risks?|issues|blockers)\b", r"\bas planned\b",
                 r"\bahead of schedule\b", r"\bprogressing (well|smoothly)\b", r"\bfully completed?\b"]


class Contract:
    """Built per file write. `sources` = texts Atlas read or was given in this task;
    `siblings` = other files written in this task (must differ from them)."""

    def __init__(self, request: str, path: str, sources: list[str], siblings: dict[str, str], outs=None):
        self.request, self.path = request, path.replace("\\", "/")
        self.outs = outs        # every file this request produces; None = the v0.6 checks only
        self.sources, self.siblings = sources, siblings
        r, p = request.lower(), self.path.lower()
        self.is_code = p.endswith((".py", ".js", ".ts"))
        base = p.rsplit("/", 1)[-1]
        self.is_x = base.startswith(("x.", "x_", "twitter")) and "thread" not in base
        self.is_reply = "reply" in r or "repl" in p
        self.limit = None
        m = re.search(r"under (\d+) characters", r)
        if self.is_x:
            self.limit = int(m.group(1)) if m else 280
        # data extraction (CSV/JSON/table): copying values from the source is the job, not a fault (Fresh-12 F12)
        self.is_data = p.endswith((".csv", ".tsv", ".json")) or bool(DATA_OUT.search(PATH.sub(" ", request)))
        # an X thread: every post (blank-line separated) must fit in one X post
        self.is_thread = "thread" in base and ("x " in r or " x" in r or "twitter" in r or base.startswith("x"))
        self.required = []          # [(name, number)] computed by Atlas (C3): the text must state them
        self.bound, self.all_bound, self.who, self.need_subject, self.max_words = [], {}, None, False, None
        if outs is not None:
            self._v07(request, sources)

    def _v07(self, request, sources):
        """C4: limits bound to this output, who it is for, platform limits, subject line (see design/NIGHT-DESIGN.md)."""
        toks = name_tokens(self.path)
        self.toks = toks
        self.is_x = bool({"x", "twitter", "tweet"} & set(toks)) and "thread" not in toks
        self.all_bound = bind(request, list(self.outs))
        self.bound = [(UNITS.get(u, u), lo, hi) for u, lo, hi in self.all_bound.get(self.path, [])]
        caps = [hi for u, lo, hi in self.bound if u == "characters" and hi]
        self.limit = min(caps) if caps else (280 if self.is_x else None)
        self.post_cap = None
        if "thread" in toks:                      # "each under 280 characters" is a limit per post, not for the whole thread (F5)
            self.post_cap, self.limit = self.limit, None
        self.is_channel = bool(CHANNELS & set(toks))
        prose = not self.is_code and not self.is_data
        if prose and len(self.outs) == 1 and not any(u == "words" for u, _, _ in self.bound):
            if re.search(r"\bone[- ]page\b", request, re.I):
                self.max_words, self.words_hint = 450, "Keep it to one page: under 450 words."
            elif re.search(r"\b(short|brief)\b", request, re.I):
                self.max_words, self.words_hint = 200, "Keep it short: about 150 words."
        if prose and not self.is_channel:
            self.who = recipient(request, sources[0] if sources else "")
            self.need_subject = bool(re.search(r"\b(e-?mail|subject line)\b", request, re.I))

    def hints(self):
        """Extra instructions for the writer, one per rule that applies to this output only."""
        if self.outs is None:
            return []
        out = []
        for unit, lo, hi in self.bound:
            if unit == "words":
                out.append(f"Write {describe(unit, lo, hi)}.")
            elif unit == "posts":
                out.append(f"Write {describe(unit, lo, hi)}, each separated by a blank line.")
        if not self.bound:                                    # Daily-10 T2a: X's "under 280" leaked into the Facebook text
            for other in self.outs:
                if other != self.path and self.all_bound.get(other):
                    u, lo, hi = self.all_bound[other][0]
                    out.append(f"The limit '{describe(u, lo, hi)}' applies to {other} only, not to this text.")
        if self.who:
            out.append(f"This text is for {self.who}: address them by name at the start.")
        if self.outward() and any(PRIVATE.search(line) for s in self.sources for line in s.splitlines()):
            out.append("The material marks some remarks as private or not to be told: leave them out completely, "
                       "together with every figure on those lines.")
        if self.need_subject:
            out.append("Begin with one line 'Subject: ...', then the text.")
        if self.max_words:
            out.append(self.words_hint)
        if self.path.lower().endswith((".csv", ".tsv")):
            out.append("Put each value in the column that fits its meaning, whatever order the material uses.")
        return out

    def outward(self) -> bool:
        """The text goes to someone else: a named reader, a public channel, an e-mail."""
        return self.outs is not None and bool(self.who or self.need_subject or getattr(self, "is_channel", False))

    def tokens(self, default=700):
        """Token budget for this output (an X post stops at 160 instead of up to 700; Fresh-12 F4 hashtag loop)."""
        words = [hi for u, lo, hi in self.bound if u == "words" and hi] or ([self.max_words] if self.max_words else [])
        if self.outs is None:
            return default
        if self.is_x:
            # 280 X characters = 140 Japanese ones, which can take about 170 tokens: 160 would cut a good post short
            return 240 if CJK.search(self.request) or re.search(r"\b(japanese|chinese|korean)\b", self.request, re.I) else 160
        if words:
            return min(700, int(1.6 * min(words)) + 60)
        if set(self.toks) & OTHER_POSTS:
            return 600
        return 900 if self.is_code else default

    def _rules(self, t):
        """The v0.7 checks that need no source text."""
        fails = []
        if self.post_cap and (not self.is_thread or self.post_cap < 270):
            long = [i + 1 for i, p in enumerate(re.split(r"\n\s*\n", t)) if p.strip() and x_length(p) > self.post_cap]
            if long:
                fails.append(f"thread post(s) {long} are over {self.post_cap} characters")
        for unit, lo, hi in self.bound:
            n = {"characters": len(t), "words": count_words(t), "posts": count_posts(t)}.get(unit)
            if n is None or (unit == "characters" and hi):
                continue                                        # sentences/lines/bullets: not checked; the character cap is above
            if (hi is not None and n > hi) or (lo is not None and n < lo):
                fails.append(f"{n} {unit}, but the request asks for {describe(unit, lo, hi)}")
        if self.max_words and count_words(t) > self.max_words:
            fails.append(f"{count_words(t)} words: the request asks for something short (at most {self.max_words} words)")
        if "linkedin" in self.toks and len(t) > 3000:
            fails.append(f"too long for LinkedIn: {len(t)} characters, limit 3,000")
        if self.who and not addressed(t, self.who):
            fails.append(f"address it to {self.who} by name at the start")
        if self.need_subject:
            first = [re.sub(r"^[\s*#>_]+", "", l).lower() for l in t.splitlines() if l.strip()][:3]
            if not any(l.startswith("subject:") or l.startswith("subject line:") for l in first):
                fails.append("start with a 'Subject:' line")
        if self.path.lower().endswith((".csv", ".tsv")):
            fails += csv_problems(t, self.request, self.sources, self.path)
        return fails

    def check(self, text: str) -> list[str]:
        """Return the list of failed checks (empty = passes)."""
        fails = []
        t = text.strip()
        if not t:
            return ["empty"]
        if any(ord(c) < 32 and c not in "\n\r\t" for c in t):
            fails.append("contains invisible control characters")
        if "{{" in t:
            fails.append("template placeholders left unfilled")
        if self.is_code:
            try:
                compile(t, self.path, "exec")
            except SyntaxError as e:
                fails.append(f"code does not compile: {e.msg} (line {e.lineno})")
            return fails
        if self.limit:
            n = x_length(t) if self.is_x else len(t)
            if n > self.limit:
                fails.append(f"too long for X: {n} characters, limit {self.limit}" if self.is_x
                             else f"too long: {n} characters, limit {self.limit}")
        if self.is_thread:
            posts = [p for p in re.split(r"\n\s*\n", t) if p.strip()]
            long = [i + 1 for i, p in enumerate(posts) if x_length(p) > 270]
            if long:
                fails.append(f"thread post(s) {long} are over 270 characters; every post separated by a blank "
                             "line must fit in one X post")
        if self.outs is not None:
            fails += self._rules(t)
        for name, value in self.required:
            if not has_number(t, value):       # Fresh-12 F7: the text must say how many seats are left
                fails.append(f"the computed figure {name} = {value} is missing")
        for s in ([] if self.is_data else self.sources):
            cr = copy_ratio(t, s)
            if cr > 0.3:
                fails.append(f"copies the source ({cr:.0%} of phrases copied word-for-word); rewrite in new words")
                break
        for name, other in self.siblings.items():
            if name == self.path:
                continue
            if similarity(t, other) > 0.5:
                fails.append(f"too similar to {name}; each channel/recipient needs its own text")
            ob = name.lower().rsplit("/", 1)[-1]
            ob_is_x = (bool({"x", "twitter", "tweet"} & set(name_tokens(name))) and "thread" not in name_tokens(name)
                       if self.outs is not None else ob.startswith(("x.", "x_", "twitter")) and "thread" not in ob)
            if (not self.is_x and ob_is_x
                    and len(t) < 1.3 * len(other.strip())):
                fails.append(f"this channel allows more room than X: make it a fuller post, clearly longer than "
                             f"{name} ({len(other.strip())} characters), with its own opening")
        if not self.is_code:
            src = " ".join(self.sources + [self.request]).lower()
            claims = [c for c in STATUS_CLAIMS if re.search(c, t.lower()) and not re.search(c, src)]
            if claims:
                fails.append("states a status/progress the material does not support (e.g. 'on track', 'no risks'); "
                             "read the file that holds the facts, or write [owner: fill in]")
            allowed = set()
            for s in self.sources + [self.request]:
                allowed |= numbers(s, "both")
            d = date.today()                              # today's date and next year may be written without a source
            allowed |= {str(d.year), str(d.year + 1), str(d.day), str(d.month), f"{d.day:02d}", f"{d.month:02d}"}
            body = LIST_NO.sub(" ", t)                    # "11." at the start of a line numbers a list: it claims nothing
            invented = sorted(n for n in numbers(body, "cells" if self.is_data else "number")
                              if not any(same_number(n, a) for a in allowed))
            if invented:
                fails.append("numbers not found in the sources: " + ", ".join(invented[:5]))
            leaked = sorted(private_numbers(self.sources) & numbers(t)) if self.outward() else []
            if leaked:
                fails.append("it passes on figures from a line the material marks as private (" + ", ".join(leaked[:5])
                             + "): leave that remark out completely")
        return fails


def run_self_tests(code: str, tests: list[str], timeout: float = 20) -> list[str]:
    """Run model-written assert lines against model-written Python code, in a separate Python process
    (isolated mode, empty temporary folder, time limit). Returns the failing tests, each with what
    the code actually returned, so the writer can repair it. Callers must ask permission first."""
    import json
    import subprocess
    import sys
    import tempfile
    harness = (
        "import json\n"
        f"_src = {code!r}\n_tests = {tests!r}\n"
        "_g = {'__name__': 'atlas_selftest'}\n"
        "exec(compile(_src, 'code', 'exec'), _g)\n"
        "_fails = []\n"
        "for _t in _tests:\n"
        "    try:\n"
        "        exec(_t, _g)\n"
        "    except AssertionError:\n"
        "        _got = ''\n"
        "        _body = _t.strip()[len('assert'):].split('==')[0] if _t.strip().startswith('assert') and '==' in _t else ''\n"
        "        try:\n"
        "            _got = '  (got ' + repr(eval(_body, _g)) + ')' if _body else ''\n"
        "        except Exception:\n"
        "            pass\n"
        "        _fails.append(_t.strip() + _got)\n"
        "    except Exception as _e:\n"
        "        _fails.append(_t.strip() + '  -> ' + type(_e).__name__ + ': ' + str(_e)[:100])\n"
        "print(json.dumps(_fails))\n")
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", harness], cwd=d, capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return ["the code did not finish within the time limit"]
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return ["the code crashed when loaded: " + (r.stderr.strip().splitlines() or ["?"])[-1][:160]]
