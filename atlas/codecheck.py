"""Code is checked against the task, not against itself (v0.7 C2).

Before: the model wrote its own tests AFTER seeing its own code, and neither the tester nor the repair prompt ever saw
the spec file. So wrong code passed (Daily-10 T8: slugify dropped hyphens) or good code was "repaired" into wrong code
(Fresh-12 F1, F3, F2). Now the checks come from the task's own text:
  HARD  explicit examples written as `f(args) -> out`, `in` -> `out`, "e.g. X -> Y" (also inside docstrings)
        and `"in"` gives / returns N
  SOFT  quoted examples listed under "raises ValueError"; quoted examples outside that list must be accepted;
        `"in"` is N; and property probes switched on only by the wording
        (a cleaned value stays unchanged, spaces around the input do not matter, case does not matter)
  MODEL asserts the model writes from task + material WITHOUT seeing the code (counted as soft)
"""
import ast
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

ARROW = r"(?:->|\u2192|=>|\u21d2)"
TEXTY = {"text", "s", "string", "str", "name", "line", "value", "raw", "phone", "title"}
CODE_SRC = re.compile(r"^\[file: [^\]]+\.(?:py|js|ts)\]")


def func_names(request, old_code=""):
    """Functions the task is about: written as name( in the request, plus the functions of the file being edited."""
    params = {}
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\(\s*([A-Za-z_][A-Za-z0-9_]*)?", request):
        params.setdefault(m.group(1), m.group(2) or "")
    if old_code:
        try:
            for node in ast.parse(old_code).body:
                if isinstance(node, ast.FunctionDef):
                    params.setdefault(node.name, node.args.args[0].arg if node.args.args else "")
        except SyntaxError:
            pass
    return list(params), params


def lit_in(raw, param):
    """An input as written in the task: a Python literal, or the raw text as a string. A bare number given to a text
    parameter is the string ("1234" for `text`)."""
    raw = raw.strip()
    try:
        v = ast.literal_eval(raw)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and param in TEXTY:
            return repr(raw)
        return repr(v)
    except Exception:
        return repr(raw)


def test_line(fn, arg_src, raw_out):
    """None/True/False -> `is`; a number n -> `in (n, 'n')` (the task may mean the text); anything else `== 'text'`."""
    raw = raw_out.strip()
    if raw in ("None", "True", "False"):
        return f"assert {fn}({arg_src}) is {raw}"
    try:
        v = ast.literal_eval(raw)
        alts = [repr(v)] if isinstance(v, str) else [repr(v), repr(raw)]
    except Exception:
        alts = [repr(raw)]
    return f"assert {fn}({arg_src}) == {alts[0]}" if len(alts) == 1 else f"assert {fn}({arg_src}) in ({', '.join(alts)})"


def _signature_like(arg_src):
    """True when `f(args)` names its parameters instead of giving values: `normalize_phone(raw, country)` returns str is a
    signature, not an example (run 1a: such lines became checks no code can pass and cost 2 repairs + an 8B call each)."""
    try:
        call = ast.parse(f"f({arg_src})", mode="eval").body
    except SyntaxError:
        return False
    vals = list(call.args) + [k.value for k in call.keywords]
    return any(isinstance(v, ast.Name) for v in vals)


def harvest(text, funcs, params, only=None):
    """HARD checks, from explicit example notation only, one line at a time."""
    out = []
    only = only or (funcs[0] if len(funcs) == 1 else None)
    alt = "|".join(map(re.escape, funcs)) or "(?!x)x"
    for line in text.splitlines():
        m = re.search(r"`?\b(" + alt + r")\((.*?)\)`?\s*(?:" + ARROW + r"|==|returns|gives)\s*`?([^`\n]+?)`?\s*[.;,]?\s*$", line)
        if m and _signature_like(m.group(2)):
            continue                                             # a signature line, not an example
        if m:                                                    # `f(args)` -> `out`
            out.append(test_line(m.group(1), m.group(2), m.group(3)))
            continue
        m = re.search(r"`([^`\n]+)`\s*" + ARROW + r"\s*`([^`\n]+)`", line)
        if m and only:                                           # `in` -> `out`
            out.append(test_line(only, lit_in(m.group(1), params.get(only, "")), m.group(2)))
            continue
        m = re.search(r"(?:e\.g\.|for example|example:)\s*(.+?)\s*" + ARROW + r"\s*(.+?)[.]?\s*$", line, re.I)
        if m and only:                                           # e.g. 1234567 -> '¥1,234,567'
            out.append(test_line(only, lit_in(m.group(1).strip("`"), params.get(only, "")), m.group(2).strip("`")))
            continue
        for m in (STATED.finditer(line) if only else []):        # `"0s"` is valid and gives 0
            if m.group(2) != "is":
                out.append(test_line(only, m.group(1), m.group(3).rstrip(",")))
    ok = []
    for t in dict.fromkeys(out):
        try:
            compile(t, "check", "exec")                          # a line that is not even Python must never fail good code
            ok.append(t)
        except SyntaxError:
            pass
    return ok


# `"90m"` is 5400 seconds / `"0s"` is valid and gives 0: a quoted input, a verb, a plain number
STATED = re.compile(r'`("[^"`\n]*")`\s+(?:is\s+valid\s+and\s+)?(is|gives|returns|yields)\s+`?(-?\d[\d,]*(?:\.\d+)?)`?(?!\w)')
NEGATIVE = re.compile(r"(?i)\b(?:not|no|never|none|invalid|errors?|raises?|raised|reject\w*|wrong|cannot|can't|isn't|aren't|"
                      r"unknown|missing|without|bad|illegal|forbidden|fails?|unsupported)\b")
RAISES = r"(?i:\braises?)\s+(?:an?\s+)?`?([A-Z]\w*(?:Error|Exception))`?"
# a line that shows results: a quoted text on it may be an OUTPUT, and an output is not known to be valid input
RESULT = re.compile(ARROW + r"|==|(?i:\b(?:becomes?|returns?|gives?|yields?|turn(?:s|ed)? into|converted|maps? to|results? in|outputs?)\b)")


def harvest_stated(text, fn):
    """SOFT checks: `"90m"` is 5400 seconds. ("is" may also describe a step, so it does not count as a hard example.)"""
    return list(dict.fromkeys(test_line(fn, m.group(1), m.group(3).rstrip(","))
                              for line in text.splitlines() for m in STATED.finditer(line) if m.group(2) == "is"))


def harvest_valid(text, fn, limit=8):
    """SOFT checks: when the task names ONE error to raise, the quoted examples outside its list are valid input, so
    they must not raise it (Fresh-12 F1 on a real model: a draft that raised ValueError for every input passed all
    eight "raises" checks, and no check said that "1h30m" has to work)."""
    names = set(re.findall(RAISES, text))
    if len(names) != 1:
        return []
    exc, out, listing = names.pop(), [], False
    for line in text.splitlines():
        if re.search(RAISES, line):
            listing = True
        elif listing and line.strip() and not re.match(r"\s*([-*\u2022]|\d+[.)])\s+", line):
            listing = False
        if not listing and not NEGATIVE.search(line) and not RESULT.search(line):
            out += [f"assert not raises({exc}, {fn}, {q})" for q in re.findall(r'`("[^"`]*")`', line)]
    return list(dict.fromkeys(out))[:limit]


def harvest_docstrings(code):
    """The same patterns inside each existing function's docstring belong to that function."""
    out = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            p = {node.name: node.args.args[0].arg if node.args.args else ""}
            out += harvest(ast.get_docstring(node) or "", [node.name], p, only=node.name)
    return out


def harvest_errors(text, fn):
    """SOFT checks: quoted examples in the bullet list under a sentence that says to raise an error."""
    out, exc = [], None
    for line in text.splitlines():
        m = re.search(RAISES, line)
        if m:
            exc = m.group(1)
        elif exc and line.strip() and not re.match(r"\s*([-*\u2022]|\d+[.)])\s+", line):
            exc = None                                           # the list ended
        if exc:
            out += [f"assert raises({exc}, {fn}, {q})" for q in re.findall(r'`("[^"`]*")`', line)]
    return list(dict.fromkeys(out))


# SOFT property probes, each switched on only by the wording (text = request + material):
IDEM = re.compile(r"clean|normali[sz]e|slug|tidy|saniti[sz]e|canonical|standardi[sz]e|\bstrip|\btrim|dedupe|collapse", re.I)
PAD = re.compile(r"(spaces?|whitespace)[^.\n]{0,60}(before|after|around|leading|trailing)[^.\n]{0,60}(ignored|removed|stripped|do(es)? not matter)"
                 r"|leading (and|or) trailing (spaces|whitespace)", re.I)
CASE = re.compile(r"\b(lower|upper)(?:[- ]?case)?\s+(?:or|and)\s+(?:upper|lower)[- ]?case\b|case[- ]insensitive|ignor\w+ case|\bany case\b|regardless of case", re.I)
PROBES = ["Hello, World!", "  Many   spaces  ", "MiXed Case 123", "already-done", "a_b c.d", ""]       # used only when IDEM matches
SENTENCES = {"idem": "Applying the function to its own result must give the same result.",
             "pad": "Spaces around the input must not change the result.",
             "case": "Upper or lower case must not change the result."}


def seeds_from(text, tests):
    """Strings written as `"..."` in the material + the string arguments of the harvested checks."""
    s = [m.group(1) for m in re.finditer(r'`"([^"`\n]*)"`', text)]
    for t in tests:
        for m in re.finditer(r"\(('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")\)", t):
            try:
                s.append(ast.literal_eval(m.group(1)))
            except Exception:
                pass
    return list(dict.fromkeys(s))


@dataclass
class Checks:
    fn: str = ""                       # the one function the probes apply to ("" when the task names several)
    funcs: list = field(default_factory=list)
    hard: list = field(default_factory=list)
    soft: list = field(default_factory=list)
    seeds: list = field(default_factory=list)
    flags: dict = field(default_factory=dict)

    @property
    def tests(self):
        return [["hard", t] for t in self.hard] + [["soft", t] for t in self.soft]

    def hint(self) -> str:
        """Said to the writer before the first draft (at most 18 examples: input that must work comes first)."""
        out = []
        shown = (self.hard + self.soft)[:18]
        if shown:
            out.append("Your code will be checked with these examples taken from the task: " + "; ".join(shown) + ".")
        out += [SENTENCES[k] for k in ("idem", "pad", "case") if self.flags.get(k)]
        return " ".join(out)

    def empty(self) -> bool:
        return not (self.hard or self.soft or any(self.flags.values()))


def plan_checks(request, material, old_code="") -> Checks:
    """Everything that can be taken from the task text, no model. `material` = the other files read (not the file being
    edited, and no code files: a line like `if f(x) == y:` in code is not an example)."""
    funcs, params = func_names(request, old_code)
    only = funcs[0] if len(funcs) == 1 else ""
    text = material + "\n" + request
    hard = harvest(text, funcs, params) + (harvest_docstrings(old_code) if old_code else [])
    hard = list(dict.fromkeys(hard))
    soft = []
    if only and material:                    # input that must work first, then input that must be rejected
        stated = [t for t in harvest_stated(material, only) if t not in hard]
        covered = " ".join(hard + stated)
        valid = [t for t in harvest_valid(material, only) if f"{only}({t.rsplit(', ', 1)[1]}" not in covered]
        soft = stated + valid + harvest_errors(material, only)
    flags = {}
    if only:
        flags = {"idem": bool(IDEM.search(only + " " + request)), "pad": bool(PAD.search(text)), "case": bool(CASE.search(text))}
    tests = [["hard", t] for t in hard] + [["soft", t] for t in soft]
    seeds = (seeds_from(material, [t for _, t in tests]) + (PROBES if flags.get("idem") else [])) if only else []
    return Checks(only, funcs, hard, soft, list(dict.fromkeys(seeds)), flags)


def signatures(code, funcs) -> str:
    """'parse_duration(text)' for the functions the task names (or every public top-level function)."""
    try:
        defs = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
    except SyntaxError:
        return ", ".join(funcs) or "the code"
    pick = [n for n in defs if n.name in funcs] or [n for n in defs if not n.name.startswith("_")]
    return ", ".join(f"{n.name}({', '.join(a.arg for a in n.args.args)})" for n in pick) or "the code"


def known_functions(code) -> set:
    try:
        return {n.name for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    except SyntaxError:
        return set()


def model_tests(text, code, funcs) -> list:
    """Assert lines the tester wrote: keep those that compile and name a known function (at most 10)."""
    known = known_functions(code) | set(funcs)
    out = []
    for ln in text.splitlines():
        ln = re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)?`*", "", ln).rstrip("`").strip()      # "1. assert ...", "- `assert ...`"
        if not ln.startswith("assert") or not any(re.search(r"\b" + re.escape(k) + r"\b", ln) for k in known):
            continue
        try:
            compile(ln, "check", "exec")
        except SyntaxError:
            continue
        out.append(ln)
    return list(dict.fromkeys(out))[:10]


HARNESS = r'''
import ast, json, sys
src, fn, seeds, flags, tests = json.loads(sys.stdin.read())
g = {"__name__": "atlas_selftest"}; last = [""]
def raises(exc, f, *a, **k):
    try: r = f(*a, **k)
    except exc as e: last[0] = "raised %s: %s" % (type(e).__name__, str(e)[:60]); return True
    except Exception as e: last[0] = "raised %s instead" % type(e).__name__; return False
    last[0] = "returned %r instead of raising" % (r,); return False
g["raises"] = raises
exec(compile(src, "code", "exec"), g)
f = g.get(fn); fails = []
def got(t):
    try:
        n = ast.parse(t).body[0].test
        if isinstance(n, ast.Compare): return "  (got %r)" % (eval(compile(ast.Expression(n.left), "t", "eval"), g),)
    except Exception as e: return "  (raised %s: %s)" % (type(e).__name__, str(e)[:60])
    return "  (%s)" % last[0] if last[0] else ""
for kind, t in tests:
    last[0] = ""
    try: exec(t, g)
    except AssertionError: fails.append([kind, t + got(t)])
    except Exception as e: fails.append([kind, t + "  -> " + type(e).__name__ + ": " + str(e)[:80]])
def call(x):
    try: return ("ok", f(x))
    except Exception as e: return ("err", type(e).__name__)
told = set()
def once(rule, msg):
    # One rule = one failure, shown with the first input that breaks it. Counted once per input, a single mistake
    # (hyphens removed) outweighed two real failures and the correction that fixed those was thrown away
    # (Daily-10 T8, first run of v0.7 on a real model).
    if rule not in told: told.add(rule); fails.append(["soft", msg])
for x in (seeds if f else []):
    k, y = call(x)
    if flags.get("idem") and k == "ok" and isinstance(x, str) and isinstance(y, str) and call(y) != ("ok", y):
        once("idem", "%s(%r) gave %r, but %s(%r) gave %r: a cleaned value must stay unchanged" % (fn, x, y, fn, y, call(y)[1]))
    if flags.get("pad") and k == "ok" and isinstance(x, str) and x and x == x.strip() and call("  " + x + "  ") != (k, y):
        once("pad", "%s(%r) must equal %s(%r) == %r, got %r" % (fn, "  " + x + "  ", fn, x, y, call("  " + x + "  ")[1]))
    if flags.get("case") and k == "ok" and isinstance(x, str):
        for v in (x.upper(), x.lower()):
            if v != x and call(v) != (k, y): once("case", "%s(%r) must equal %s(%r) == %r, got %r" % (fn, v, fn, x, y, call(v)[1]))
print(json.dumps(fails, ensure_ascii=False))
'''


def run_checks(code, fn, seeds, flags, tests, timeout=20) -> list:
    """Run the checks in a separate Python process (isolated mode, empty temporary folder, time limit).
    -> [[kind, message], ...] for every failure. The caller must have asked the owner first."""
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", HARNESS],
                               input=json.dumps([code, fn, seeds, flags, tests]), cwd=d, capture_output=True,
                               text=True, encoding="utf-8", timeout=timeout)
        except subprocess.TimeoutExpired:
            return [["hard", "the code did not finish within the time limit"]]
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return [["hard", "the code crashed when loaded: " + (r.stderr.strip().splitlines() or ["?"])[-1][:160]]]


def score(fails) -> tuple:
    """(hard failures, all failures): a repair is accepted only when this gets smaller."""
    return sum(1 for k, _ in fails if k == "hard"), len(fails)


# ---------- v0.7 C6: an in-place fix is a merge, never an overwrite ----------
def _named(tree):
    """{top-level name: (first line incl. decorators, last line)} for functions, classes and single-name assignments."""
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = (min([node.lineno] + [d.lineno for d in node.decorator_list]), node.end_lineno)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = (node.lineno, node.end_lineno)
    return out


def merge_code(old, new, protect=frozenset()):
    """Swap in only the functions/classes/constants the model rewrote (Fresh-12 F2: "Keep format_yen as it is" holds by
    construction; a function the model forgot to copy is not deleted; a long file is not cut and written back shorter).
    New names are appended, missing imports added. If anything does not parse, the model's text is returned as before."""
    try:
        o, n = ast.parse(old), ast.parse(new)
    except SyntaxError:
        return new
    on, nn = _named(o), _named(n)
    if not nn:
        return new
    ol, nl = old.splitlines(), new.splitlines()
    result = ol[:]
    for name in sorted((k for k in on if k in nn and k not in protect), key=lambda k: -on[k][0]):   # bottom-up keeps line numbers valid
        (a, b), (c, d) = on[name], nn[name]
        result[a - 1:b] = nl[c - 1:d]
    extra = []
    for name, (c, d) in nn.items():
        if name not in on:
            extra += ["", ""] + nl[c - 1:d]
    have = {l.strip() for l in ol}
    add = [ln for x in n.body if isinstance(x, (ast.Import, ast.ImportFrom)) for ln in nl[x.lineno - 1:x.end_lineno] if ln.strip() not in have]
    if add:
        docstring_end = (o.body[0].end_lineno if o.body and isinstance(o.body[0], ast.Expr)
                         and isinstance(getattr(o.body[0], "value", None), ast.Constant) else 0)
        last = max([x.end_lineno for x in o.body if isinstance(x, (ast.Import, ast.ImportFrom))] or [docstring_end])
        result[last:last] = add
    merged = "\n".join(result + extra).rstrip() + "\n"
    try:
        ast.parse(merged)
    except SyntaxError:
        return new
    return merged


def changed_parts(old, new) -> str:
    """The functions, classes and constants of `new` that differ from `old` or are new, as source text: what the model
    has changed so far. It is the model's side of a repair conversation, so that a long file is not put into the
    prompt twice (the window holds 4,096 tokens)."""
    try:
        on, nn = _named(ast.parse(old)), _named(ast.parse(new))
    except (SyntaxError, ValueError):
        return new
    ol, nl = old.splitlines(), new.splitlines()
    parts = ["\n".join(nl[c - 1:d]) for name, (c, d) in nn.items()
             if name not in on or ol[on[name][0] - 1:on[name][1]] != nl[c - 1:d]]
    if not parts:
        return new if len(new) <= 3000 else "# (no function has been changed yet)\n"
    return "\n\n\n".join(parts) + "\n"


def protected(request, old):
    """Top-level names of the old file written within 60 characters after keep / leave / do not change ..."""
    try:
        tops = set(_named(ast.parse(old)))
    except SyntaxError:
        return set()
    names = set()
    for m in re.finditer(r"(?i)\b(?:keep|leave|do not (?:change|touch|modify)|don't (?:change|touch|modify)|without (?:changing|touching))\b([^.;]{0,60})", request):
        names |= {w for w in re.findall(r"[A-Za-z_]\w*", m.group(1)) if w in tops}
    return names
