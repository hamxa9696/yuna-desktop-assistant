"""The fast path's planner: which files does a "read these, write those" request need? Pure functions, no model.

Why: the step loop asks the 8B "what next?" 4-7 times per task (31-41 s each) and lost files, steps and facts
(Daily-10 T2a/T3, Fresh-12 F4/F7/F8/F9). Here Atlas finds the files itself; the model only writes.
"""
import re
from pathlib import Path

# files the owner writes in a request: "notes.md", "posts/x.md" (moved here from ladder.py)
PATH = re.compile(r"(?<![\w/.-])((?:[\w-]+/)*[\w-]+\.(?:md|csv|py|txt|json|js|ts|html|yaml|yml|tsv))\b")

TEXT_EXT = {".md", ".txt", ".csv", ".tsv", ".json", ".py", ".yaml", ".yml", ".html", ".js", ".ts"}
CODE_EXT = (".py", ".js", ".ts")
# a file whose first lines say it is old is skipped (Fresh F8: price_list_2025.md next to price_list_2026.md)
STALE = re.compile(r"\bOLD\b|\b(?i:superseded|replaced by|outdated|deprecated|obsolete|archived|do not use)\b")
STOP = set("the a an and or of to in on for with my me it is are this that from by at as i we you your our please file files write make "
           "save read turn into using use about what when how which will can not all any each one two new out more most very just".split())
# wording that says the text must answer or contain facts that may sit in another file (Fresh F4/F7/F11, Daily T9a)
ASKS = re.compile(r"\b(reply|replies|respond|answers?|questions?|mention|include|including|tell (?:people|them|her|him))\b", re.I)
# not a "read these, write those" request: web pages, clipboard, browser, shell commands, a named template file (the loop has the
# tools). Only explicit intents: a plain word like "open", "run", "tab-separated" or "template" does not send a writing task there
NOT_FAST = re.compile(
    r"https?://|\bwww\."
    r"|\bopen\s+(?:[\w-]+\s+){0,2}?(?:tabs?|browser|links?|urls?)\b|\b(?:in|to|into|with)\s+(?:the\s+|my\s+)?browser\b"
    r"|\bclipboard\b|\bpowershell\b|\bshell command\b|\bin (?:the\s+)?terminal\b"
    r"|\b(?:run|execute)\s+(?:the\s+|this\s+|my\s+|a\s+)?(?:[\w-]+\s+)?(?:command|script|shell|program)\b"
    r"|\b(?:run|execute)\s+(?:python\s+)?[\w./-]+\.(?:py|ps1|sh|bat|exe)\b"
    r"|\b(?:pip|npm|winget|choco|apt(?:-get)?|brew)\s+install\b"
    r"|\binstall\s+(?:the\s+|a\s+|my\s+)?(?:package|packages|app|program|software|dependenc\w+|python|node)\b"
    r"|\bfill(?:\s+in)?\s+(?:the\s+|a\s+)?template\b|\bfill_template\b|[\w./-]*template[\w-]*\.[a-z]{2,4}\b", re.I)
# words just before a file name that mean "this is an input I must read"
READS = re.compile(r"\b(?:from|using|use|read|summari[sz]e|turn|following|go through|based on)\s+(?:the\s+)?(?:file\s+)?$", re.I)

_words = lambda t: [w[:5] for w in re.findall(r"[a-z]{3,}", t.lower().replace("-", "")) if w not in STOP]
_nwords = lambda n: [w for w in re.split(r"[_\-. ]+", n.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower())
                     if len(w) >= 3 and not re.fullmatch(r"v?\d+", w)]
_family = lambda n: re.sub(r"[_\-.]?v?\d+", "", n.rsplit(".", 1)[0].lower()) + "." + n.rsplit(".", 1)[1]
_natural = lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n.lower())]
_ids = lambda t: set(re.findall(r"\b[A-Za-z]{2,}[-_]\d[\w-]*\b", t))          # INV-2026-031, PO_77 ...


def scan(root, limit=300, skip=None) -> dict:
    """{posix name: text} for text files at depth <= 2, <= 200 kB, skipping folders that start with '.' or '__'.
    `skip(name)` -> True leaves a file out (files Atlas wrote itself are not sources)."""
    root, out = Path(root), {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        try:
            ok = (p.is_file() and len(rel.parts) <= 2 and p.suffix.lower() in TEXT_EXT
                  and not any(x.startswith((".", "__")) for x in rel.parts) and p.stat().st_size <= 200_000)
        except OSError:
            ok = False
        if ok and not (skip and skip(rel.as_posix())):
            out[rel.as_posix()] = p.read_text(encoding="utf-8", errors="replace")
            if len(out) >= limit:
                break
    return out


def current(n, files):
    """Newest member of n's family (price_list_2025 / _2026); None if that one says it is old."""
    best = max((m for m in files if _family(m) == _family(n)), key=_natural)
    head = "\n".join([l for l in files[best].splitlines() if l.strip()][:2])
    return None if STALE.search(head) else best


def referenced(start, files, have, hops=2):
    """Files whose exact name is written inside a chosen file ("see clients.csv")."""
    found = []
    for _ in range(hops):
        for c in list(start) + found:
            for n in sorted(files):
                if n not in have and n not in found and re.search(
                        r"(?<![\w/-])" + re.escape(n.rsplit("/", 1)[-1]) + r"(?!\w)", files.get(c, "")):
                    found.append(n)
    return found


def described(start, files, have):
    """Files a chosen file points to in words, not by name: "they are in my stats file" -> stats_2026.csv (Fresh-12
    F6). Only the words of the file's name followed by file, sheet, spreadsheet, table or document: a plain mention
    ("send her the price list", in a list of contacts) is not a pointer to price_list_2026.md."""
    found = []
    for c in start:
        text = files.get(c, "").lower()
        for n in sorted(files):
            nw = _nwords(n)
            if n in have or n in found or not nw or len("".join(nw)) < 4 or n.lower().endswith(CODE_EXT) or current(n, files) != n:
                continue
            said = r"[ _-]".join(map(re.escape, nw)) + r" (?:file|sheet|spreadsheet|table|document)"
            if re.search(r"(?<![a-z])" + said + r"(?![a-z])", text):
                found.append(n)
    return found


def resolve(request, files, outs=()):
    """-> (names in reading order, {name: reason})."""
    chosen, why = [], {}

    def add(n, reason, named=False):
        n = n if named else current(n, files)                     # a file the owner names is used as is, even an old one
        if n and n in files and n not in chosen and (named or n not in outs):
            chosen.append(n)
            why[n] = reason
    for m in PATH.finditer(request):                               # 1. named in the request
        if m.group(1) in files:
            add(m.group(1), "named in the request", named=True)
    stems, rids = set(_words(PATH.sub(" ", request))), _ids(request)
    for n in sorted(files):
        nw = _nwords(n)
        if len(nw) >= 2 and all(w[:5] in stems for w in nw):
            add(n, "described in the request")                    # 2. "my current price list"
        elif rids & _ids(files[n]):
            add(n, "contains " + sorted(rids & _ids(files[n]))[0])   # 3. same ID as the request (INV-2026-031)
    for n in referenced(chosen, files, chosen):
        add(n, "named inside another chosen file")                # 4.
    for n in described(chosen, files, chosen):
        add(n, "described inside another chosen file")            # 5. "they are in my stats file"
    return chosen, why


def candidates(request, files, chosen, outs, limit=30):
    """Every other current non-code file as (name, first line), the ones sharing a word with the task first."""
    hot = set(_words(PATH.sub(" ", request))) | {w[:5] for c in chosen for w in _nwords(c)}
    names = [n for n in files if n not in chosen and n not in outs and not n.lower().endswith(CODE_EXT)
             and current(n, files) == n]
    names.sort(key=lambda n: (not any(w[:5] in hot for w in _nwords(n)), n))
    return [(n, next((l.strip().lstrip("#").strip()[:60] for l in files[n].splitlines() if l.strip()), ""))
            for n in names[:limit]]


def needs_pick(request, chosen):
    return not chosen or bool(ASKS.search(request))


# First real run of v0.7 on the 8B: asked which other files hold the facts, the model listed none, twice (Daily-10 T9a:
# the boss asks about "the 150,000 JPY monthly ad budget" and meeting_notes.md has the line "Budget for paid ads stays
# at 150,000 JPY per month"; Fresh-12 F4: the request says "mention the launch price and when it ends" and launch_plan.md
# has "The launch price ends on Sunday 20 December 2026"). Both replies were then written with invented figures.
# A line that says what the text needs is found by code: the model is asked only for what code could not find.
ANSWERS = re.compile(r"\b(reply|replies|respond|answers?|questions?)\b", re.I)
# words that say nothing about the subject (on top of STOP)
WEAK = set("reply replies draft answer answers question questions post posts email mail message send short long text note notes thanks "
           "thank hello dear regards need needs want today tomorrow there here they them their then than have has had been being were "
           "would could should also some such only other over under after before again still much many like know think going tell "
           "everything anything something things thing time does did done really maybe sure yes".split())


def _terms(t):
    """What a piece of text is about, for comparing two texts: words (first 5 letters), numbers of 3+ digits, codes like Q1."""
    t = t.lower()
    return ({w[:5] for w in re.findall(r"[a-z]{3,}", t) if w not in STOP and w not in WEAK}
            | {n.replace(",", "") for n in re.findall(r"\d[\d,]*\d", t) if len(n.replace(",", "")) >= 3}
            | set(re.findall(r"\b[a-z]{1,3}\d{1,4}\b", t)))


def wanted(request, asked, texts):
    """What the text to write needs, in the task's own words: the things the request says it must contain (`asked`)
    and, for a reply, the questions in the material read so far (its sentences that end with '?')."""
    parts = list(asked)
    if ANSWERS.search(request):
        parts += [q.strip() for t in texts for q in re.findall(r"[^.!?\n]*\?", t) if len(q.strip()) > 8]
    return parts


def evidence(parts, files, names, most=2):
    """Files that say, in one of their lines, what the text needs: [(name, line)], the best first, at most `most`.
    A line counts when it shares 3 terms with ONE of the parts (one question, one thing to include), 2 of them rare
    in the folder (in at most 2 of these files); or 2 rare terms of which one is a number ("150,000")."""
    want = [q for q in (_terms(p) for p in parts) if q]
    if not want:
        return []
    df = {}
    for n in names:
        for w in _terms(files[n]):
            df[w] = df.get(w, 0) + 1
    found = []
    for n in names:
        best = None
        for line in files[n].splitlines():
            have = _terms(line)
            for q in want:
                shared = have & q
                rare = [w for w in shared if df.get(w, 1) <= 2]
                if len(rare) >= 2 and (len(shared) >= 3 or any(w.isdigit() for w in rare)):
                    if best is None or (len(shared), len(rare)) > best[0]:
                        best = ((len(shared), len(rare)), line.strip())
        if best:
            found.append((best[0], n, best[1]))
    found.sort(key=lambda f: (-f[0][0], -f[0][1], f[1]))
    return [(n, line) for _, n, line in found[:most]]


def covered(parts, texts):
    """Do these texts say something about every part? Then the model is not asked for more files."""
    lines = [_terms(line) for t in texts for line in t.splitlines()]
    for q in (_terms(p) for p in parts):
        if q and not any(len(have & q) >= min(2, len(q)) for have in lines):
            return False
    return True


def missing_input(request, files):
    """The request says to read a file that is not there: let the loop report it."""
    return any(m.group(1) not in files and READS.search(request[:m.start()]) for m in PATH.finditer(request))


# Measured on the first real run of v0.7: an English prompt of 1,479 characters was read as 347 tokens (4.3 characters a
# token). A Japanese or Chinese character is about one token by itself, so it costs as much as four Latin characters
# (the first version said two: 3,750 Japanese characters of material would not have fitted in the 4,096-token window).
_WIDE = 4
_WIDE_RUN = re.compile("[%s-%s]+" % (chr(0x2E80), chr(0x10FFFF)))      # runs of wide characters (kana, kanji, hangul, emoji)
MARK = "\n[... cut ...]"


def _cost(s):
    return len(s) + (_WIDE - 1) * sum(map(len, _WIDE_RUN.findall(s)))


def _cut(s, cap):
    if _cost(s) <= cap:
        return s
    keep, used = [], 0
    for ch in s:
        used += _WIDE if ord(ch) > 0x2E7F else 1
        if used > cap - len(MARK):
            break
        keep.append(ch)
    return "".join(keep) + MARK


def room(s, each=3000):
    """The most one material may cost. A Japanese text gets twice the units, which is still half the characters
    (1,500): one such file fits in the window, and `fit` shrinks them when there are several."""
    return each * 2 if _cost(s) > 2 * len(s) else each


def fit(sources, total=7500, each=3000, named=()):
    """Every material starts with its `room` (3,000 units; a Japanese text 6,000). All are lowered together, a twelfth
    at a time (250 units for English text), until the sum is <= total, never below a sixth (500). With `named` (file names
    the request names) the other files are lowered first, and the named ones only when that is not enough.
    Keeps the prompt inside the 4,096-token window; a cut material ends with '[... cut ...]'."""
    costs, rooms = [_cost(s) for s in sources], [room(s, each) for s in sources]
    head = [re.match(r"\[file: ([^\]]+)\]", s) for s in sources]
    keep = [bool(m and m.group(1) in named) for m in head]
    steps = [12, 12]                                   # [others, named]
    size = lambda: sum(min(c, r * steps[k] // 12) for c, r, k in zip(costs, rooms, keep))
    for which in (0, 1):
        while steps[which] > 2 and size() > total:
            steps[which] -= 1
    return [_cut(s, r * steps[k] // 12) for s, r, k in zip(sources, rooms, keep)]


# A material budget in tokens, from the engine's real window (Atlas._budget). Latin text is estimated at 3.5 characters a token
# (measured 4.3: on the safe side), a wide character (Japanese, Chinese, Korean) at 1.2 characters a token.
def tokens(s):
    wide = sum(map(len, _WIDE_RUN.findall(s)))
    return (len(s) - wide) / 3.5 + wide / 1.2


def cut_tokens(s, cap):
    if tokens(s) <= cap:
        return s
    keep, used, end = [], 0.0, cap - tokens(MARK)
    for ch in s:
        used += 1 / 1.2 if ord(ch) > 0x2E7F else 1 / 3.5
        if used > end:
            break
        keep.append(ch)
    return "".join(keep) + MARK


def _waterfill(costs, total):
    """Each gets its whole cost when the total allows, the rest share what is left equally: [(cap)] in the same order."""
    caps, left = [None] * len(costs), total
    for n, i in enumerate(sorted(range(len(costs)), key=lambda i: costs[i])):
        caps[i] = min(costs[i], left / (len(costs) - n))
        left -= caps[i]
    return caps


def fit_tokens(sources, budget, named=(), floor=200):
    """Materials ("[file: name]\\ntext") cut only when together they cost more than `budget` tokens, and then the files
    the request did not name (extra, picked ones) are cut before the ones it named (each keeps at least `floor`)."""
    costs = [tokens(s) for s in sources]
    if sum(costs) <= budget:
        return list(sources)
    head = [re.match(r"\[file: ([^\]]+)\]", s) for s in sources]
    first = [i for i, m in enumerate(head) if m and m.group(1) in named]
    rest = [i for i in range(len(sources)) if i not in first]
    caps = [0.0] * len(sources)
    for i, c in zip(first, _waterfill([costs[i] for i in first], max(budget - floor * len(rest), floor * len(first)))):
        caps[i] = c
    left = max(budget - sum(min(costs[i], caps[i]) for i in first), floor * len(rest))
    for i, c in zip(rest, _waterfill([costs[i] for i in rest], left)):
        caps[i] = c
    return [cut_tokens(s, max(floor, caps[i])) for i, s in enumerate(sources)]
