"""Skill crystallization v1  (design: design/CRYSTALS-V1.md).

A successful task = request + list of tool steps. The parts of the request that re-appear in
the steps (file names, URLs, a client, a price...) become blanks:

  "create a file hello.txt containing Hello Atlas"
     -> pattern  "create a file {p0} containing {p1}"
     -> steps    write_file(path="{p0}", content="{p1}")

Next time a request fits the pattern, the steps run directly: no AI.

What v1 adds to v0 (tonight v0 saved 0 of 12 benchmark tasks):
  * values are read by NAME. "values" of fill_template is a list of name=value pairs: the
    names (client, price...) belong to the template and stay fixed, only the values are looked
    up in the request. v0 turned the word "price" itself into a blank, next to "$4,000".
  * a blank is a whole word (or words) of the request that is a whole value or a whole part
    of one ("github.com" in "https://github.com"), never a piece of a word ("post" in "posts/x.md").
  * {today}: a value that is today's date is recomputed at replay, never frozen.
  * a step that a later step overwrites (a first, incomplete fill_template) is not kept.
  * HALF-CRYSTAL: text the AI composed is never stored and never replayed. Its step is saved as
    "ask the writer again" (path only). Replay then runs the reads with no AI and calls only the
    AI writer, with the new files. Only made when the caller asks for it (writer=True), and only
    when every file the writer reads is named in the request: a file the AI picked must be picked
    again, so such a task is not saved.
  * a crystal is saved only after it passes its self-tests: (1) it reproduces the original
    steps exactly, (2) a made-up request built from the pattern comes back with exactly the
    made-up values in the right places, (3) no word of the old request's values is left in a
    fixed part of a step.

Safety rule (unchanged): a replay never writes text that came from neither the request nor a
file read in that same run. Fixed text is at most MAX_CONSTANT characters per value.
"""
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path

from .tools import ToolError

STOP = {"a", "an", "the", "to", "of", "in", "on", "and", "or", "for", "with", "my", "me", "it",
        "is", "please", "file", "files", "open", "create", "make", "write", "called", "named",
        "containing", "that", "this", "say", "says"}
MAX_CONSTANT = 60   # leftover fixed text allowed per value (longer = probably came from a read)
VERSION = 1

LEAD = "(\"'“‘,;:"                    # punctuation that is not part of a value
TRAIL = ")\"'”’,;:.!?"
_P = "[,;:()\"'“”‘’.!?]*"
EDGE = r"[\s,;:()\"'“”‘’.!?]*"    # before the first and after the last part of a request
GAP = _P + r"\s+" + _P                         # between two parts: punctuation is free, the space is not
KV_ARGS = {("fill_template", "values")}         # arguments that are a list of name=value pairs
AI_ARGS = {("write_file", "content")}           # arguments the AI writer can produce again
WRITES = {"write_file": "path", "fill_template": "output"}
READS = {"read_file": ("path",), "copy_file_to_clipboard": ("path",), "fill_template": ("template",)}
KV_SPLIT = r"[;\n]|,\s*(?=\w+\s*=)"             # the same rule as Tools.fill_template
ISO_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
PLACEHOLDER = re.compile(r"\{(p\d+|today)\}")
TYPED = re.compile(r"[\d./\\:@_$¥€£#%]")    # a path, URL, number, amount: one word stays one word


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip(".!?")


def _edges(word: str) -> tuple[str, str, str]:
    """'"Hello,' -> ('"', 'Hello', ','): punctuation around a word is not part of the value.
    A bracket that is closed inside the word stays: 'slugify(text)' is one name."""
    lead = len(word) - len(word.lstrip(LEAD))
    core = word[lead:]
    keep = core.rstrip(TRAIL)
    if keep.count("(") > keep.count(")") and core[len(keep):].startswith(")"):
        keep += ")"
    return word[:lead], keep, core[len(keep):]


def _trim(text: str) -> tuple[str, str, str]:
    """_edges for a value of several words: ('', 'Hello, Atlas', '!')."""
    text = text.strip()
    lead = len(text) - len(text.lstrip(LEAD))
    body = text[lead:]
    cut = body.rfind(" ") + 1
    l, c, _ = _edges(body[cut:])
    keep = (body[:cut] + l + c).rstrip()
    return text[:lead], keep, body[len(keep):]


def _pairs(values: str):
    """'client=Acme Corp, price=$4,000' -> {'client': 'Acme Corp', 'price': '$4,000'} (None: no pairs)."""
    out = {}
    for part in re.split(KV_SPLIT, str(values)):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip():
                out[k.strip()] = v.strip()
    return out or None


def _join_pairs(pairs: dict) -> str:
    return "; ".join(f"{k}={v}" for k, v in pairs.items())


def _inside(phrase: str) -> re.Pattern:
    """phrase as a whole part of a value: not glued to a letter or digit on either side."""
    return re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")


@dataclass
class Crystal:
    id: str
    example: str                 # the request it was learned from
    template: list               # request split into literal strings and {"p": i} blanks
    steps: list                  # [{"tool": name, "args": {k: template string | {"kv": {name: template string}}}, "ai"?: "write"}]
    n_params: int
    created: float = field(default_factory=time.time)
    uses: int = 0
    fails: int = 0
    status: str = "ok"           # ok | broken
    single_word: list = field(default_factory=list)   # blanks that must stay one word
    kind: str = "full"           # full = replays with no AI | half = reads replay with no AI, the writer is asked again
    version: int = 0             # 0 = saved by v0
    tests: list = field(default_factory=list)         # the self-tests it passed before it was saved

    # ---------- matching ----------
    def regex(self) -> re.Pattern:
        parts, seen = [], set()
        blanks = [i for i, t in enumerate(self.template) if not isinstance(t, str)]
        for i, t in enumerate(self.template):
            if isinstance(t, str):
                parts.append(GAP.join(re.escape(w) for w in t.split()) if t.strip() else "")
            elif t["p"] in seen:
                parts.append(f"(?P=p{t['p']})")          # the same value again must be the same again
            else:
                seen.add(t["p"])
                if t["p"] in self.single_word:
                    parts.append(f"(?P<p{t['p']}>\\S+)")   # was one word -> must stay one word
                else:
                    last = i == blanks[-1] and i == len(self.template) - 1
                    parts.append(f"(?P<p{t['p']}>.+)" if last else f"(?P<p{t['p']}>.+?)")
        return re.compile("^" + EDGE + GAP.join(p for p in parts if p) + EDGE + "$", re.IGNORECASE | re.S)

    def match(self, request: str) -> dict | None:
        low = request.lower()
        if not all(w.lower() in low for t in self.template if isinstance(t, str) for w in t.split()):
            return None                                  # cheap first look: a fixed word is missing
        m = self.regex().match(request.strip())
        if not m:
            return None
        out = {}
        for k, v in m.groupdict().items():
            v = _trim(v)[1]
            if not v:
                return None
            out[k] = v
        return out

    def render(self, params: dict, today: str | None = None) -> list:
        """The steps with the blanks filled in. A half-crystal's writer step comes back as
        {"tool": "write_file", "args": {"path": ...}, "ai": "write"}: no content, see replay()."""
        fill = dict(params, today=today or date.today().isoformat())
        out = []
        for s in self.steps:
            args = {}
            for k, v in s["args"].items():
                if isinstance(v, dict) and "kv" in v:
                    pairs = {}
                    for name, tmpl in v["kv"].items():
                        val = _fill(tmpl, fill)
                        if re.search(KV_SPLIT, val):
                            # a value must not be able to smuggle in a second name=value pair
                            raise ToolError(f"saved skill: the value for {name!r} ({val[:40]!r}) cannot be used safely")
                        pairs[name] = val
                    args[k] = _join_pairs(pairs)
                else:
                    args[k] = _fill(v, fill)
            step = {"tool": s["tool"], "args": args}
            if s.get("ai"):
                step["ai"] = s["ai"]
            out.append(step)
        return out

    def pattern(self) -> str:
        return " ".join(t if isinstance(t, str) else "{p%d}" % t["p"] for t in self.template)

    def needs_ai(self) -> bool:
        return self.kind != "full"


def _fill(value, params):
    if isinstance(value, str):
        return PLACEHOLDER.sub(lambda m: params[m.group(1)], value)
    return value


def replay(c: Crystal, params: dict, tools, writer=None) -> list:
    """Run a crystal. -> one result text per step.

    Tool steps run through `tools` (so every safety rule of Tools applies: workspace only, ask before
    overwriting, ask before a shell command). A half-crystal's writer step calls
        writer(path, sources, written, outputs) -> (result text, the text that was written)
    where `sources` are the files read so far in THIS run ("[file: name]\\n" + text), `written` is
    {path: text} of the pieces already written in this run and `outputs` all the files the crystal
    writes. The writer does the writing itself (through Tools). No stored text is ever passed on:
    a crystal holds none. Raises ToolError; the caller then falls back to the AI."""
    steps = c.render(params)
    outputs = [s["args"]["path"] for s in steps if s.get("ai") == "write"]
    sources, written, outs = [], {}, []
    for s in steps:
        if s.get("ai") == "write":
            if writer is None:
                raise ToolError(f"saved skill {c.id} needs the AI writer for {s['args']['path']}")
            obs, text = writer(s["args"]["path"], list(sources), dict(written), list(outputs))
            written[s["args"]["path"]] = text
        elif s.get("ai"):
            raise ToolError(f"saved skill {c.id}: unknown AI step {s['ai']!r}")
        else:
            obs = tools.run(s["tool"], s["args"])
            if s["tool"] == "read_file":
                sources.append(f"[file: {s['args'].get('path', '')}]\n{obs}")
            elif s["tool"] == "web_read":
                sources.append(obs)
        outs.append(obs)
    return outs


# ---------------------------------------------------------------- learning
def _live_steps(trace: list) -> list:
    """Drop a step whose file a later step writes again before anything could have read it
    (the first, incomplete fill_template of tonight's proposals)."""
    keep = []
    for i, s in enumerate(trace):
        out_key = WRITES.get(s["tool"])
        path = str(s["args"].get(out_key, "")).replace("\\", "/") if out_key else ""
        dead = False
        if path:
            for later in trace[i + 1:]:
                if later["tool"] == "shell":
                    break                                   # a command may have read the file
                if any(str(later["args"].get(k, "")).replace("\\", "/") == path for k in READS.get(later["tool"], ())):
                    break
                lk = WRITES.get(later["tool"])
                if lk and str(later["args"].get(lk, "")).replace("\\", "/") == path:
                    dead = True
                    break
        if not dead:
            keep.append(s)
    return keep


def _canonical(trace: list, ai_slots: set) -> list:
    """The trace the way a crystal reproduces it: name=value lists in one spelling, AI text left out."""
    out = []
    for n, s in enumerate(trace):
        args = {}
        for k, v in s["args"].items():
            if (n, k) in ai_slots:
                continue
            if (s["tool"], k) in KV_ARGS and isinstance(v, str) and _pairs(v):
                v = _join_pairs(_pairs(v))
            args[k] = v
        step = {"tool": s["tool"], "args": args}
        if any(a == n for a, _ in ai_slots):
            step["ai"] = "write"
        out.append(step)
    return out


def make_crystal(request: str, trace: list, writer: bool = False, today: str | None = None) -> tuple["Crystal | None", str]:
    """trace = [{"tool": name, "args": {...}}] of a task the owner confirmed as successful.
    writer=True: the caller can run a half-crystal (it has an AI writer for replay()); without it a task
    whose text the AI composed is refused, as in v0."""
    try:
        return _make(request, trace, writer, today)
    except Exception as e:      # learning is optional: it must never break a task that has just succeeded
        return None, f"could not be analysed ({type(e).__name__}: {str(e)[:80]})"


def _make(request, trace, writer, today):
    if not trace:
        return None, "no tool steps to save"
    today = today or date.today().isoformat()
    trace = _live_steps(trace)
    raw = request.strip().split()
    cores = [_edges(w)[1] for w in raw]
    idx = [i for i, c in enumerate(cores) if c]            # positions of real words
    words = [cores[i] for i in idx]
    low_request = " ".join(words)

    def span_text(i, n):
        """request words i..i+n as typed, without the punctuation around them"""
        ws = raw[idx[i]:idx[i + n - 1] + 1]
        return _trim(" ".join(ws))[1]

    def occurrences(text):
        n = len(text.split())
        return [i for i in range(len(words) - n + 1) if span_text(i, n) == text] if n else []

    # ---- 1. every value of every step is one "atom": (step, arg, name-in-pair or None, text)
    atoms = []
    for n, s in enumerate(trace):
        for k, v in s["args"].items():
            if not isinstance(v, str):
                continue
            if PLACEHOLDER.search(v):
                return None, f"step value for '{k}' contains text that looks like a blank"
            pairs = _pairs(v) if (s["tool"], k) in KV_ARGS else None
            if pairs:
                atoms += [(n, k, name, val) for name, val in pairs.items()]
            else:
                atoms.append((n, k, None, v))

    def candidates(text):
        """request word-runs that are a whole part of `text`, longest first, not overlapping"""
        got, used = [], [False] * len(words)
        for length in range(len(words), 0, -1):
            for i in range(len(words) - length + 1):
                if any(used[i:i + length]):
                    continue
                phrase = span_text(i, length)
                if len(phrase) < 2 or phrase not in text or all(w.lower() in STOP for w in words[i:i + length]):
                    continue
                if _inside(phrase).search(text):
                    got.append((i, length, phrase))
                    used[i:i + length] = [True] * length
        return got

    def too_much(n, k, fixed):
        """Is the part of a value that did not come from the request too long to keep as fixed text?
        The text of a written file is held to the strict rule: nothing but punctuation and spaces may be
        fixed (a 60-character post the AI composed is still composed: tonight's F4 X post was 60 long)."""
        if (trace[n]["tool"], k) in AI_ARGS:
            return bool(re.sub(r"[\W_]+", "", fixed))
        return len(fixed) > MAX_CONSTANT

    # ---- 2. which atoms did the AI compose? (never stored, never used to find blanks)
    ai_slots, plan = set(), []          # plan: (atom, how, data)
    for atom in atoms:
        n, k, name, text = atom
        lead, core, trail = "", " ".join(text.split()), ""
        if not occurrences(core):
            lead, core, trail = _trim(core)
        if core and occurrences(core) and (lead + core + trail == text.strip() or not lead + trail):
            plan.append((atom, "exact", (lead, core, trail)))
            continue
        if text.strip() == today and today not in low_request:
            plan.append((atom, "today", None))
            continue
        cands = candidates(text)
        leftover = text
        for _, _, phrase in sorted(cands, key=lambda c: -len(c[2])):
            leftover = _inside(phrase).sub("", leftover)
        if too_much(n, k, leftover):
            if (trace[n]["tool"], k) in AI_ARGS and name is None:
                if not writer:
                    return None, (f"step value for '{k}' contains text not from the request (the AI composed it: "
                                  "it can only be saved as a half-crystal, which needs the writer hook)")
                ai_slots.add((n, k))
                continue
            return None, f"step value for '{k}' contains text not from the request (it can't be replayed safely)"
        plan.append((atom, "part", cands))

    # ---- 3. choose the blanks: whole values first, then parts of values, longest first
    taken = [None] * len(words)         # word position -> phrase
    phrases = []                        # in the order they were claimed

    def claim(phrase, strict):
        n = len(phrase.split())
        spots = occurrences(phrase)
        free = [i for i in spots if all(t is None for t in taken[i:i + n])]
        if phrase in phrases:
            return True
        if not free or (strict and len(free) < len(spots)):
            return False
        for i in free:
            taken[i:i + n] = [phrase] * n
        phrases.append(phrase)
        return True

    exact = sorted({d[1] for _, how, d in plan if how == "exact"}, key=len, reverse=True)
    for phrase in exact:
        if not claim(phrase, strict=True):
            return None, f"value {phrase!r} from the request overlaps another blank (ambiguous)"
    for _, how, d in plan:
        if how == "part":
            for _, _, phrase in sorted(d, key=lambda c: -len(c[2])):
                claim(phrase, strict=False)

    # ---- 4. the pattern of the request
    template, names, pos, i = [], {}, 0, 0
    while i < len(words):
        if taken[i] is None:
            i += 1
            continue
        phrase = taken[i]
        if i > pos:
            template.append(" ".join(words[pos:i]))
        names.setdefault(phrase, len(names))
        template.append({"p": names[phrase]})
        i += len(phrase.split())
        pos = i
    if pos < len(words):
        template.append(" ".join(words[pos:]))
    if not any(isinstance(t, str) and t.strip() for t in template):
        return None, "no fixed words left to recognise the request by"

    # a blank that was one word stays one word when it is a path / URL / number, or when it has no fixed
    # word on both sides; a plain word between two fixed words ("for Acme from") may become several
    single = []
    for phrase, p in names.items():
        if " " in phrase:
            continue
        spots = [j for j, t in enumerate(template) if not isinstance(t, str) and t["p"] == p]
        fenced = all(0 < j < len(template) - 1 and isinstance(template[j - 1], str) and isinstance(template[j + 1], str)
                     for j in spots)
        if TYPED.search(phrase) or not fenced:
            single.append(p)
    for a, b in zip(template, template[1:]):
        if not isinstance(a, str) and not isinstance(b, str) and a["p"] not in single and b["p"] not in single:
            return None, "two free-text blanks next to each other (ambiguous)"

    # ---- 5. the steps, with blanks
    by_len = sorted(names, key=len, reverse=True)
    alt = re.compile("|".join(r"(?<!\w)" + re.escape(p) + r"(?!\w)" for p in by_len)) if by_len else None

    def to_template(how, data, text):
        if how == "exact":
            lead, core, trail = data
            return lead + "{p%d}" % names[core] + trail
        if how == "today":
            return "{today}"
        t = alt.sub(lambda m: "{p%d}" % names[m.group(0)], text) if alt else text
        if today not in low_request:
            t = t.replace(today, "{today}")
        return t

    steps = [{"tool": s["tool"], "args": {}} for s in trace]
    for (n, k, name, text), how, data in plan:
        t = to_template(how, data, text)
        fixed = PLACEHOLDER.sub("", t)
        if too_much(n, k, fixed):
            return None, f"step value for '{k}' contains text not from the request (it can't be replayed safely)"
        if ISO_DATE.search(fixed):
            return None, f"step value for '{k}' holds a date that is neither in the request nor today (it would go stale)"
        if name is None:
            steps[n]["args"][k] = t
        else:
            steps[n]["args"].setdefault(k, {"kv": {}})["kv"][name] = t
    for n, s in enumerate(trace):                           # values that are not text (numbers, flags) stay as they are
        for k, v in s["args"].items():
            if not isinstance(v, str):
                steps[n]["args"][k] = v
        steps[n]["args"] = {k: steps[n]["args"][k] for k in s["args"] if k in steps[n]["args"]}   # original order
    for n, k in ai_slots:
        steps[n]["ai"] = "write"

    # ---- 6. a half-crystal: the writer may only be given files the request names
    kind = "half" if ai_slots else "full"
    if kind == "half":
        for n, s in enumerate(steps):
            if s.get("ai"):
                continue
            if s["tool"] in ("read_file", "web_read"):
                v = next(iter(s["args"].values()), "")
                if not (isinstance(v, str) and re.fullmatch(r"\{p\d+\}", v)):
                    return None, (f"reads {next(iter(trace[n]['args'].values()), '?')!r}, a file the request does not name "
                                  "(it was chosen during the task, so it has to be chosen again each time)")

    c = Crystal(uuid.uuid4().hex[:8], request, template, steps, len(names), single_word=sorted(single),
                kind=kind, version=VERSION)
    ok, why = self_test(c, _canonical(trace, ai_slots), today)
    if not ok:
        return None, why
    c.tests = why
    return c, "ok"


def self_test(c: Crystal, expected: list, today: str | None = None):
    """-> (True, [names of the tests passed]) or (False, why). A crystal is saved only if all pass."""
    # 1. reproduce: the crystal applied to its own request gives the original steps, exactly
    got = c.match(c.example)
    try:
        if got is None or c.render(got, today) != expected:
            return False, "self-test failed (could not reproduce the original steps)"
    except ToolError as e:
        return False, f"self-test failed ({e})"
    # 2. round trip: a made-up request built from the pattern gives back exactly the made-up values,
    #    and each lands where its blank is (this is what "two blanks side by side" could break)
    probe = {f"p{p}": (f"zq{p}x.q{p}" if p in c.single_word else f"Zq{p}x wv{p}y") for p in range(c.n_params)}
    made = " ".join(t if isinstance(t, str) else probe[f"p{t['p']}"] for t in c.template)
    back = c.match(made)
    if back != probe:
        return False, "self-test failed (a new request of the same shape is not read back correctly: ambiguous blanks)"
    try:
        steps = c.render(probe, today)
    except ToolError as e:
        return False, f"self-test failed ({e})"
    seen = json.dumps(steps)
    if not all(v in seen for v in probe.values()):
        return False, "self-test failed (a blank is never used by a step)"
    # 3. no leak: nothing of the old request's values is left in the fixed parts of the steps
    old = {w.lower() for v in got.values() for w in re.split(r"[\W_]+", v) if len(w) >= 4 and w.lower() not in STOP}
    own = {w.lower() for t in c.template if isinstance(t, str) for w in re.split(r"[\W_]+", t)}   # the pattern's own words
    texts = [t for s in c.steps for v in s["args"].values()
             for t in (v["kv"].values() if isinstance(v, dict) and "kv" in v else [v]) if isinstance(t, str)]
    fixed = set(re.split(r"[\W_]+", " ".join(PLACEHOLDER.sub(" ", t) for t in texts).lower()))
    leak = sorted((old - own) & fixed)
    if leak:
        return False, f"self-test failed (a fixed part of a step still holds {leak[0]!r} from the request)"
    # 4. a crystal stores no composed text
    for s in c.steps:
        if s.get("ai") and set(s["args"]) - {"path"}:
            return False, "self-test failed (a writer step holds stored text)"
    return True, ["reproduce", "round-trip", "no-leak", "no-stored-text"]


class CrystalStore:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.items: dict[str, Crystal] = {}
        known = {f.name for f in fields(Crystal)}
        for f in folder.glob("*.json"):
            try:
                c = Crystal(**{k: v for k, v in json.loads(f.read_text(encoding="utf-8")).items() if k in known})
            except Exception:
                continue                                    # an unreadable file is not a skill; it is left alone
            self.items[c.id] = c

    def save(self, c: Crystal) -> None:
        self.items[c.id] = c
        (self.folder / f"{c.id}.json").write_text(json.dumps(asdict(c), indent=2), encoding="utf-8")
        (self.folder / f"{c.id}.py").write_text(export_script(c), encoding="utf-8")

    def add(self, c: Crystal) -> Crystal:
        # a new crystal for the same pattern replaces the old (= repair)
        for old in list(self.items.values()):
            if old.template == c.template:
                self.remove(old.id)
        self.save(c)
        return c

    def remove(self, cid: str) -> None:
        self.items.pop(cid, None)
        for ext in ("json", "py"):
            p = self.folder / f"{cid}.{ext}"
            if p.exists():
                p.unlink()

    def find(self, request: str, half: bool = False) -> tuple[Crystal, dict] | None:
        """Most specific crystal first (most fixed words). half=False (the default): only crystals that
        replay with no AI at all; half=True: also half-crystals, for a caller that passes a writer to replay()."""
        best = None
        for c in self.items.values():
            if c.status != "ok" or (c.kind != "full" and not half):
                continue
            params = c.match(request)
            if params is not None:
                fixed = sum(len(t.split()) for t in c.template if isinstance(t, str))
                rank = (fixed, c.kind == "full", c.created)
                if best is None or rank > best[2]:
                    best = (c, params, rank)
        return (best[0], best[1]) if best else None


def export_script(c: Crystal) -> str:
    """Human-readable copy of the crystal as a small Python script with blanks."""
    args = ", ".join(f"p{i}" for i in range(c.n_params))
    what = ("replays with no AI" if c.kind == "full" else
            "half-crystal: the reads replay with no AI, the writer (AI) is asked again for the text")
    lines = [f'"""Crystal {c.id}: "{c.pattern()}"', f"Learned from: {c.example!r}", f"Kind: {what}",
             f"Self-tests passed: {', '.join(c.tests) or 'v0 reproduce test'}", '"""', "",
             "from datetime import date", "", "",
             f"def run(tools, {args}, writer=None):" if args else "def run(tools, writer=None):",
             "    today = date.today().isoformat()"]
    lit = lambda v: ("f" if PLACEHOLDER.search(str(v)) else "") + json.dumps(v)
    for s in c.steps:
        if s.get("ai"):
            lines.append(f"    writer(path={lit(s['args']['path'])})   # the AI writes this text again from the files read above")
            continue
        parts = []
        for k, v in s["args"].items():
            if isinstance(v, dict) and "kv" in v:
                v = _join_pairs(v["kv"])
            parts.append(f"{k}={lit(v)}")
        lines.append(f"    tools.{s['tool']}({', '.join(parts)})")
    return "\n".join(lines) + "\n"
