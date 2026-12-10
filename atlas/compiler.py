"""Intelligence Compiler v1 (switch "compile"; design: lab/INTELLIGENCE-COMPILER.md). Pure functions, no model here.

A text output is planned by code as a short list of sections. Each section is labelled:
  CODE  written entirely by code (greeting with the recipient's name, sign-off, named headings, a table of facts)
  FILL  the AI writes one to three sentences for one purpose
  THINK the AI writes a freer paragraph
Every required fact of the ledger belongs to exactly one section. An AI section sees only the request, its purpose, its own
facts (word for word, with the file they come from), the lines around them and its share of the word limit.

Where an AI planner would go later: `plan_for()` is the one place that picks the recipe. In v1 it is a keyword rule; for a shape
that is not in the recipe book a model could propose a list of section keys (never free text), and the same checks would apply.
"""
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import ledger as ledger_mod
from .contracts import count_words
from .plan import PATH

MAX_SECTIONS = 4
PLAN_CAP = 200
KINDS = ("post", "email", "proposal", "summary", "generic")

# words that say what kind of text it is (path words count three times as much as request words)
WORDS = {
    "post": {"post", "posts", "tweet", "tweets", "thread", "linkedin", "facebook", "instagram", "x", "twitter", "caption", "announcement"},
    "email": {"email", "e-mail", "mail", "reply", "respond", "message", "letter", "response", "followup", "follow-up", "reminder"},
    "proposal": {"proposal", "quote", "offer", "estimate", "quotation", "pricing", "invoice", "bid"},
    "summary": {"summary", "summarize", "summarise", "notes", "brief", "report", "minutes", "recap", "digest", "overview", "briefing"},
}
SHAPE_VOCAB = set(w for ws in WORDS.values() for w in ws) | set(
    "thank thanks follow short friendly formal polite client customer newsletter invitation apology weekly meeting".split())
DEFAULT_WORDS = {"post": 90, "email": 140, "proposal": 220, "summary": 200, "generic": 200}
HEADING = [re.compile(r"\bheadings?\s+(?:called|named|titled|like|:)?\s*[\"“'‘]([^\"”'’\n]{2,40})[\"”'’]", re.I),
           re.compile(r"(?<!\w)[\"“'‘]([^\"”'’\n]{2,40})[\"”'’]\s+(?:heading|section|header)\b", re.I),
           re.compile(r"\b(?:section|header)s?\s+(?:called|named|titled)\s+[\"“'‘]([^\"”'’\n]{2,40})[\"”'’]", re.I)]
STOP_LABEL = set("is are was were of the at on for by from to a an in be costs cost will".split())
NEXT_KW = {"date", "time", "deadline", "schedule", "available", "availability", "call", "meeting", "book", "when", "next",
           "contact", "reach", "phone", "link", "register", "registration", "sign", "signup", "open", "starts", "start", "until"}
ACTION_KW = {"action", "next", "todo", "owner", "deadline", "due", "date", "decide", "decision", "follow"}
CTA_KW = {"register", "sign", "link", "join", "book", "seats", "date", "time", "price", "free", "trial", "limited", "spots"}
GREET_RX = re.compile(r"(?im)^\s*(?:dear|hi|hello|hey)\b[^\n]{0,60}[,:]?\s*$")
SIGN_RX = re.compile(r"(?im)^\s*(?:best|kind|warm|many|with)?\s*(?:regards|wishes|thanks|thank you|sincerely|cheers|best)\b[,!.]?\s*$")


# ---------------------------------------------------------------- 1. kind
def _tokens(s: str) -> set:
    return set(re.findall(r"[a-z][a-z-]*", s.lower()))


def detect_kind(request: str, path: str) -> str:
    """email / post / proposal / summary / generic, by code, from the file name (strong) and the request (weak)."""
    ptoks = set(t for t in re.split(r"[_\-./ ]+", path.lower()) if t) | _tokens(path.lower())
    rtoks = _tokens(request)
    score = {k: 3 * len(ptoks & ws) + len(rtoks & ws) for k, ws in WORDS.items()}
    top = max(score.values())
    if top == 0:
        return "generic"
    for k in ("post", "email", "proposal", "summary"):          # a tie goes in this order
        if score[k] == top:
            return k
    return "generic"


def named_headings(request: str) -> list[str]:
    """Headings the request spells out ("with a 'Next steps' heading")."""
    found = []
    for rx in HEADING:
        found += [m.group(1).strip() for m in rx.finditer(request)]
    return list(dict.fromkeys(found))[:2]


# ---------------------------------------------------------------- 2. recipes
@dataclass
class Section:
    key: str                     # greeting subject body next hook cta signoff table heading points actions offer post1 ...
    label: str                   # CODE / FILL / THINK
    purpose: str = ""
    share: float = 1.0           # share of the AI words
    kw: set = field(default_factory=set)
    main: bool = False           # facts nobody else claims go here
    text: str = ""               # CODE: the finished text; AI: what was written
    facts: list = field(default_factory=list)       # indices into ledger.items
    extra: str = ""              # words of warning added to this section's prompt

    def as_plan(self):
        return {"key": self.key, "label": self.label, "purpose": self.purpose, "share": round(self.share, 3)}


def plan_for(kind, request, who, need_subject, signoff, headings, posts_n, plan_hint=None) -> list:
    """The recipe: a list of at most MAX_SECTIONS Sections. `plan_hint` = sections saved by an earlier passing run of the
    same shape (same keys, purposes, measured word shares); CODE sections that cannot be built now are dropped."""
    if kind == "post":
        if posts_n and 2 <= posts_n <= MAX_SECTIONS:
            angles = ["the main announcement, with the key facts", "a different angle: what the reader gains",
                      "a reminder with the details people need", "a closing call to action"]
            secs = [Section(f"post{i + 1}", "FILL", f"post {i + 1} of {posts_n}: {angles[i]}", 1.0, main=(i == 0))
                    for i in range(posts_n)]
        else:
            secs = [Section("hook", "FILL", "a short opening line that makes the reader curious", 0.2),
                    Section("body", "THINK", "the post itself: what it is about, with the key facts", 0.6, main=True),
                    Section("cta", "FILL", "one closing line that tells the reader what to do", 0.2, CTA_KW)]
    elif kind == "email":
        reply = bool(re.search(r"\b(repl\w+|respond\w*|answer\w*)\b", request, re.I))
        head = [Section("subject", "FILL", "one subject line, under 10 words", 0.1)] if need_subject else []
        if reply:
            secs = head + [Section("greeting", "CODE"),
                           Section("body", "THINK", "answer every question the message asks, using the facts", 0.9, main=True),
                           Section("signoff", "CODE")]
        elif need_subject:
            secs = head + [Section("greeting", "CODE"), Section("body", "THINK", "the message itself, with the facts", 0.9, main=True),
                           Section("signoff", "CODE")]
        else:
            secs = [Section("greeting", "CODE"), Section("body", "THINK", "the message itself, with the facts", 0.75, main=True),
                    Section("next", "FILL", "one or two sentences: the next step, with date, time or contact if given", 0.25, NEXT_KW),
                    Section("signoff", "CODE")]
    elif kind == "proposal":
        secs = [Section("greeting", "CODE"),
                Section("offer", "THINK", "what is offered, why it fits, and the terms, in plain words", 1.0, main=True),
                Section("table", "CODE"), Section("signoff", "CODE")]
    elif kind == "summary":
        secs = []
        for n, h in enumerate(headings, 1):
            secs += [Section(f"heading{n}", "CODE", h), Section(f"points{n}", "THINK", f"the content under the heading '{h}'", 1.0)]
        if secs:
            secs[1].main = True
        else:
            secs = [Section("overview", "THINK", "a short overview of what the material says", 0.5, main=True),
                    Section("points", "THINK", "the key points, one short bullet each" if re.search(r"\b(bullets?|points?|list)\b", request, re.I)
                            else "the key details that matter", 0.35),
                    Section("actions", "FILL", "next steps or open questions, only those the material states", 0.15, ACTION_KW)]
    else:
        secs = [Section("greeting", "CODE"), Section("body", "THINK", "the text the task asks for", 1.0, main=True)]
        if who:
            secs.append(Section("signoff", "CODE"))
    drop = set()
    for s in secs:
        if s.key == "greeting" and not who:
            drop.add(s.key)
        if s.key == "signoff" and not (who or signoff):
            drop.add(s.key)
    secs = [s for s in secs if s.key not in drop][:MAX_SECTIONS]
    if plan_hint:
        by_key = {s.key: s for s in secs}
        saved = {p.get("key"): p for p in plan_hint if isinstance(p, dict)}
        if [s.key for s in secs] == [p.get("key") for p in plan_hint if isinstance(p, dict)]:
            for k, s in by_key.items():
                p = saved[k]
                if s.label != "CODE" and isinstance(p.get("share"), (int, float)):
                    s.share = min(max(float(p["share"]), 0.05), 1.0)
                    s.purpose = str(p.get("purpose") or s.purpose)
    return secs


# ---------------------------------------------------------------- 3. facts and context slices
def signoff_name(request, items):
    """Who signs: the name the request gives ("sign off as Ken"), else a sign-off item the ledger found in a style file."""
    for rx in ledger_mod.SIGN_REQUEST:          # these patterns are case-sensitive for the name; "Sign off as Ken" starts a sentence
        m = re.compile(rx.pattern.replace("sign", "[Ss]ign"), rx.flags).search(request)
        if m:
            return m.group(1).strip(" .,")
    return next((it.label for it in items if it.kind == "signoff"), "")


def source_text(name, sources):
    """The text of the file `name` among the sources ("[file: x]\\n..."), or ""."""
    for s in sources:
        m = re.match(r"\[file: ([^\]]+)\]\n", s)
        if m and m.group(1) == name:
            return s[m.end():]
    return ""


def locate(item, sources):
    """-> (file, lines, index of the line that holds the fact) or (file, [], -1) when no single line does."""
    name = item.source if item.source != "request" else ""
    texts = [(name, source_text(name, sources))] if name else []
    for fname, text in texts:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            h = {"name": fname, "facts": ledger_mod._facts_of(line), "norm": ledger_mod.norm(line)}
            if ledger_mod.matches_in_source(item, h):
                return fname, lines, i
        return fname, lines, -1
    return name, [], -1


def around(lines, i, n=2):
    return lines[max(0, i - n): i + n + 1]


def fixed_text(sec, who, signoff, items, sources, path):
    """CODE sections: the finished text."""
    if sec.key == "greeting":
        return f"Dear {who},"
    if sec.key == "signoff":
        return "Best regards,\n" + (signoff or "[owner: fill in]")
    if sec.key.startswith("heading"):
        return ("## " if path.lower().endswith(".md") else "") + sec.purpose
    if sec.key == "table":
        rows = []
        for it in items:
            if it.kind not in ("money", "date", "time"):
                continue
            rows.append((_row_label(it, sources), it.label))
        if not rows:
            return ""
        if path.lower().endswith(".md"):
            return "| Detail | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
        return "\n".join(f"{a}: {b}" for a, b in rows)
    return ""


def _row_label(item, sources):
    fname, lines, i = locate(item, sources)
    if i >= 0:
        line = lines[i]
        pos = line.lower().find(item.label.lower())
        words = re.findall(r"[A-Za-z][\w'’-]*", line[:pos] if pos > 0 else line)
        while words and words[-1].lower() in STOP_LABEL:
            words.pop()
        if words:
            return " ".join(words[-4:]).capitalize()
    return {"money": "Amount", "date": "Date", "time": "Time"}.get(item.kind, "Detail")


def assign_facts(secs, items, sources, who, signoff, path):
    """Every fact -> exactly one section. CODE sections first (a fact their text already contains), then the AI
    section whose keywords overlap the fact's source line, else the main one. Returns {item index: section key}."""
    owner = {}
    ai = [s for s in secs if s.label != "CODE"]
    for s in secs:
        if s.label == "CODE":
            s.text = fixed_text(s, who, signoff, [], sources, path) if s.key != "table" else ""
    table = next((s for s in secs if s.key == "table"), None)
    if table:
        table.text = fixed_text(table, who, signoff, [it for it in items if it.kind in ("money", "date", "time")], sources, path)
    for idx, it in enumerate(items):
        for s in secs:
            if s.label == "CODE" and s.text:
                f = ledger_mod._facts_of(s.text)
                f["raw"] = s.text
                if s.key == "table" or ledger_mod.matches(it, f):
                    if s.key == "table" and it.kind not in ("money", "date", "time"):
                        continue
                    owner[idx] = s.key
                    break
    main = next((s for s in ai if s.main), ai[0] if ai else None)
    for idx, it in enumerate(items):
        if idx in owner or main is None:
            continue
        fname, lines, i = locate(it, sources)
        toks = _tokens(it.label + " " + (lines[i] if i >= 0 else ""))
        best, score = main, 0
        for s in ai:
            sc = len(s.kw & toks) + (1 if s.key == "next" and it.kind in ("email", "url") else 0)
            if sc > score:
                best, score = s, sc
        owner[idx] = best.key
    for s in secs:
        s.facts = [i for i, k in owner.items() if k == s.key]
    return owner


def slice_for(sec, items, sources, request):
    """The material one AI section sees: each of its facts word for word, with the file and the lines around it."""
    blocks, seen = [], set()
    for i in sec.facts:
        it = items[i]
        fname, lines, at = locate(it, sources)
        head = f"Fact: {it.label}" + (f" (from {fname})" if fname else " (from the task)")
        if at >= 0:
            span = around(lines, at)
            key = (fname, max(0, at - 2))
            if key not in seen:
                seen.add(key)
                head += "\nLines around it:\n" + "\n".join(span)
        blocks.append(head)
    return "\n\n".join(blocks)


def top_lines(purpose, request, sources, k=3):
    """For a section with no facts: the few source lines that share the most words with its purpose and the request."""
    want = _tokens(purpose + " " + request) - {"the", "and", "for", "with", "write", "that", "this", "from", "email", "text"}
    scored = []
    for s in sources:
        for line in s.splitlines():
            t = _tokens(line)
            if t and want & t and not line.startswith("[file:"):
                scored.append((len(want & t), line.strip()))
    scored.sort(key=lambda x: -x[0])
    return [l for _, l in scored[:k]]


# ---------------------------------------------------------------- 4. words
def target_words(contract, kind):
    words = [(lo, hi) for u, lo, hi in getattr(contract, "bound", []) if u == "words"]
    if words:
        lo, hi = words[0]
        return (lo + hi) // 2 if lo and hi else int(hi * 0.9) if hi else int(lo * 1.15)
    if getattr(contract, "max_words", None):
        return int(contract.max_words * 0.8)
    if getattr(contract, "limit", None):                               # characters: about 6 per word
        return max(12, int(contract.limit / 6.5))
    return DEFAULT_WORDS.get(kind, 200)


def split_words(secs, total):
    """-> {section key: words} for the AI sections, from their shares, after the words CODE sections already use."""
    fixed = sum(count_words(s.text) for s in secs if s.label == "CODE")
    ai = [s for s in secs if s.label != "CODE"]
    room = max(15 * len(ai), total - fixed)
    whole = sum(s.share for s in ai) or 1.0
    return {s.key: max(10, int(room * s.share / whole)) for s in ai}


def tokens_for(words):
    return int(1.6 * words) + 40


def clean_part(text, sec):
    """A section's reply, made safe to put into the whole: no fences, no greeting, sign-off or subject it was not asked for."""
    t = text.strip()
    t = re.sub(r"^```\w*\n|\n?```$", "", t).strip()
    if sec.key != "subject":
        t = re.sub(r"(?im)^\s*subject\s*:.*\n?", "", t)
        first = t.splitlines()[0] if t.splitlines() else ""
        if GREET_RX.match(first) and len(t.splitlines()) > 1:
            t = "\n".join(t.splitlines()[1:])
        lines = t.splitlines()
        for j, line in enumerate(lines):
            if j > 0 and SIGN_RX.match(line):
                t = "\n".join(lines[:j])
                break
        if sec.label == "FILL" and not re.search(r"(?m)^\s*(?:[-*]|\d+[.)])\s", t):
            t = " ".join(x.strip() for x in t.splitlines() if x.strip())
    else:
        t = re.sub(r"(?i)^\W*subject\s*:\s*", "", t.splitlines()[0] if t.splitlines() else "").strip(" *\"'")
    return t.strip()


def assemble(secs, kind, contract):
    """The whole text: sections in order, a blank line between them (a post pack: between the posts; an X post: one space)."""
    parts = [(s, s.text.strip()) for s in secs if s.text.strip()]
    if not parts:
        return ""
    out = ""
    for n, (s, t) in enumerate(parts):
        if n == 0:
            out = ("Subject: " + t) if s.key == "subject" else t
            continue
        prev = parts[n - 1][0]
        if kind == "post" and not s.key.startswith("post") and (getattr(contract, "is_x", False) or getattr(contract, "bound", None)):
            sep = " " if getattr(contract, "is_x", False) else "\n"
        elif prev.key == "greeting" and s.label != "CODE":
            sep = "\n\n"
        else:
            sep = "\n\n"
        out += sep + t
    return out


def posts_asked(contract, led) -> int:
    for u, lo, hi in getattr(contract, "bound", []):
        if u == "posts" and (hi or lo) and (hi == lo or lo is None or hi is None):
            return int(hi or lo)
    for c in getattr(led, "counts", []) if led else []:
        if re.match(r"(?i)posts?|tweets?", c.noun):
            return c.n
    return 0


# ---------------------------------------------------------------- 5. plan cache
def shape_key(kind, request):
    stems = sorted({w[:5] for w in _tokens(PATH.sub(" ", request)) if w in SHAPE_VOCAB})      # file names are not shape
    return kind + "|" + " ".join(stems)


class PlanCache:
    """data/plans.json: {key: {"sections": [...], "ts": ..., "uses": n}}, at most PLAN_CAP entries, oldest out first."""

    def __init__(self, path):
        self.path = Path(path)

    def load(self) -> dict:
        try:
            got = json.loads(self.path.read_text(encoding="utf-8"))
            return got if isinstance(got, dict) else {}
        except Exception:
            return {}

    def get(self, key):
        e = self.load().get(key)
        return e.get("sections") if isinstance(e, dict) and isinstance(e.get("sections"), list) else None

    def put(self, key, sections):
        data = self.load()
        old = data.get(key) or {}
        data[key] = {"sections": sections, "ts": time.time(), "uses": int(old.get("uses", 0)) + 1}
        for k in sorted(data, key=lambda k: data[k].get("ts", 0))[:max(0, len(data) - PLAN_CAP)]:
            del data[k]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def shares_from(secs):
    """Measured word shares of the AI sections of a run that passed all checks (saved with the plan)."""
    ai = [s for s in secs if s.label != "CODE"]
    n = sum(max(1, count_words(s.text)) for s in ai) or 1
    for s in ai:
        s.share = max(1, count_words(s.text)) / n
    return [s.as_plan() for s in secs]
