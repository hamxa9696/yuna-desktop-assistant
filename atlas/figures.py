"""Figures by code (v0.7 C3): rows are counted and sums are done by Python, never by the 8B "in its head".

Fresh-12 F7: "seats left" = 12 - 5 = 7 needs counting CSV rows; the model wrote "3" or no number.
Fresh-12 F8: maintenance x1 instead of x3 months, discount on everything, wrong tax and total.
The model only says WHAT to add up (lines "name = arithmetic"); `calc` does the arithmetic.
"""
import ast
import csv
import datetime as dt
import io
import re
import unicodedata

# the request asks for figures: only then is the model asked for formulas (F7 "how many seats", F8 "subtotal, tax, total")
NEEDS = re.compile(r"\b(total|subtotal|sum|tax|discount|how many|how much|number of|left|remaining|average|percent|"
                   r"difference|balance|overdue|deadline|due date|valid until|days? (?:late|left|until))\b|%", re.I)

# The example must not be the answer of a task Atlas is measured on: the first version said "seats_left = 12 - 5",
# which is Fresh-12 F7 itself. A line that only repeats the example is dropped (see calc). The prompt ends with the
# rule, not with the example, and says what to reply ("Output ONLY the final text" in the system prompt says otherwise).
EXAMPLE = ("boxes_left", "40 - 12")
FIGURES_TEXT = ("(Atlas planning step: do not write the text yet.) The text needs exact figures; nothing may be calculated "
                "by heart. Today is {date} ({weekday}). Reply with these three parts and nothing else:\n"
                "1. ITEMS: one line per thing the task asks about: what | how many (quote the words that say so) | unit "
                "value from the material.\n"
                "2. RULES: quote each rule in the material that changes the figures, what it applies to and what it does "
                "NOT apply to.\n"
                "3. CALC: one line per figure the text must state, written `name = arithmetic` (for example `" + " = ".join(EXAMPLE) +
                "`), using only numbers from the material, the counts above and earlier names. Plain numbers, no "
                "currency signs, no units. Dates as YYYY-MM-DD; days may be added or subtracted.")
FIGURES_TOKENS = 400    # ITEMS and RULES come first and CALC is the part that is used: 300 could cut the CALC lines off
# First 8B run (Fresh-12 F8): 276 tokens of reply and not one line that could be calculated; the quote was then written
# with totals worked out by heart (168,000 where 96,000 was right). The model is shown its reply and asked once for
# the same calculation in the strict form: a rewrite of what it already worked out, not a second guess.
AGAIN_TEXT = ("A program has to do this arithmetic, and it found no line it can calculate. Write the CALC lines again and "
              "nothing else: one figure per line, a short name without spaces, then = , then only numbers, earlier "
              "names and + - * / ( ). No words after the = , no units, no currency signs.")
ARITHMETIC = re.compile(r"\d\s*[-+*/x×=]\s*[\d(¥$]|=\s*[\d(¥$]")

HEADER = "[figures computed by Atlas: exact, use them as they are, never recalculate]"

ISO = re.compile(r"\b(20\d\d)-(\d{1,2})-(\d{1,2})\b")        # "2026-12-5" is a date too, never 2026 minus 12 minus 5
OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
       ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}
FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "int": int, "D": dt.date}


def _ev(node, env):
    """Evaluate one expression with a whitelist: numbers, known names, + - * / // %, a few calls, date +/- days."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ev(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:                 # no ** (9**9**9 would hang)
        a, b = _ev(node.left, env), _ev(node.right, env)
        if isinstance(a, dt.date) or isinstance(b, dt.date):
            if isinstance(a, dt.date) and isinstance(b, dt.date) and isinstance(node.op, ast.Sub):
                return (a - b).days
            if isinstance(a, dt.date) and isinstance(b, int) and isinstance(node.op, (ast.Add, ast.Sub)):
                return a + dt.timedelta(days=b if isinstance(node.op, ast.Add) else -b)
            raise ValueError("unsupported date arithmetic")
        return OPS[type(node.op)](a, b)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS and not node.keywords:
        return FUNCS[node.func.id](*[_ev(a, env) for a in node.args])
    raise ValueError("not allowed: " + type(node).__name__)


def calc(text, today=None, seen=None) -> dict:
    """'name = arithmetic' lines -> ordered {name: (expression as written, value)}; anything unsafe or broken is skipped.
    A line that only gives a number ("seats = 12") is remembered for later lines but is not a computed figure: first 8B
    run (Fresh-12 F7), "seats_left = 12" was the capacity, and as an 'exact figure' it went into the post as "12 seats
    left". `seen`, when given, collects the name of every line that could be read (also the plain ones)."""
    env, out = {"today": today or dt.date.today()}, {}
    known = lambda w: w in env or w in FUNCS
    start = r"\s*(?:[-*•]\s*|\d+[.)]\s*)?[*`]*([A-Za-z_][A-Za-z0-9_ ]{0,40}?)[*`]*\s*"
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[.)]\s*)?CALC\b\s*:?\s*", "", line, flags=re.I)      # "3. CALC: total = 1 + 2" on one line
        # "Subtotal: 60,000 + 20,000 = 80,000": a colon after the name counts only when arithmetic follows it
        m = (re.match(start + r"=\s*([^=].*)$", line)
             or re.match(start + r":\s*[*`]*\s*([^=|]*(?:[\w)%]\s*[-+*/×]\s*[\w(¥$]|\d\s*x\s*\d|%\s*of\b)[^|]*)$", line))
        if not m or len(m.group(1).split()) > 4 or any(w.isdigit() for w in m.group(1).split()):
            continue                                  # a name is a few words; "Subtotal is 60000 plus 20000 = ..." is a sentence
        name = re.sub(r"\W+", "_", m.group(1).strip().lower()).strip("_")
        # "a = 2 * 3 = 6": the model's own result after a second "=" is never used (it may be wrong)
        shown = m.group(2).split("#")[0].split("=")[0].strip().rstrip(".;").strip("`*").strip()
        if name == EXAMPLE[0]:
            continue        # the prompt's own example. The 8B kept its name: "boxes_left = 12" in a post about a workshop
        expr = unicodedata.normalize("NFKC", shown)
        expr = re.sub(r"[¥$€£]|\b(?:yen|JPY|USD|EUR)\b|円", "", expr)
        expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)                       # thousands commas
        expr = re.sub(r"%\s*of\b", "% *", expr)                               # 10% of project_items
        expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", expr)              # 10% -> (10/100)
        expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
        expr = re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(])|(?<=[\w)])\s+x\s+(?=[\w(])", "*", expr)   # 8000 x 3, 3 x maintenance
        expr = ISO.sub(lambda d: "D(%d,%d,%d)" % tuple(int(g) for g in d.groups()), expr)
        # what an 8B adds around the arithmetic: "8,000 x 3 months", "80000 - 8000 (maintenance is not discounted)"
        expr = re.sub(r"\(([^()]*)\)\s*$", lambda p: p.group(0) if all(known(w) for w in re.findall(r"[A-Za-z_]\w*", p.group(1))) else "", expr)
        expr = re.sub(r"(?<=[\d)])\s+([A-Za-z_]\w*)\b(?!\s*\()", lambda u: u.group(0) if known(u.group(1)) else "", expr).strip()
        try:
            if not name or name == "today" or len(expr) > 200:
                raise ValueError("bad line")
            tree = ast.parse(expr, mode="eval").body
            v = _ev(tree, env)
            if isinstance(v, float):
                if v != v or abs(v) > 1e15:
                    raise ValueError("not a usable number")
                v = int(round(v)) if abs(v - round(v)) < 1e-6 else round(v, 2)
        except Exception:
            continue                                                          # a line we cannot trust is dropped, never guessed
        env[name] = v
        if seen is not None:
            seen.append(name)
        if not isinstance(tree.operand if isinstance(tree, ast.UnaryOp) else tree, ast.Constant):
            out[name] = (shown, v)                                            # computed: arithmetic, a count, a date
    return out


def show(v) -> str:
    if isinstance(v, dt.date):
        return f"{v.isoformat()} ({v.strftime('%A')}, {v.day} {v.strftime('%B %Y')})"
    return f"{v:,}"


def table_digest(name, text, max_lines=6) -> str:
    """What a person would count by hand in a small table: rows, how often each value occurs, column sums."""
    try:
        rows = [r for r in csv.reader(io.StringIO(text), delimiter="\t" if name.lower().endswith(".tsv") else ",")
                if any(c.strip() for c in r)]
    except csv.Error:
        return ""
    if len(rows) < 2:
        return ""
    head, body = [h.strip() for h in rows[0]], rows[1:]
    lines = [f"{name}: {len(body)} rows (not counting the header)."]
    for i, h in enumerate(head):
        vals = [r[i].strip() for r in body if i < len(r) and r[i].strip()]
        nums = []
        for v in vals:
            try:
                x = float(v.replace(",", ""))
            except ValueError:
                break
            if x != x or abs(x) == float("inf"):                 # "NaN" / "inf" in an exported table: not a number column
                break
            nums.append(x)
        if vals and len(nums) == len(vals):
            f = lambda x: f"{int(x):,}" if x == int(x) else f"{x:,.2f}"
            lines.append(f"{name}, column {h}: sum {f(sum(nums))}, smallest {f(min(nums))}, largest {f(max(nums))}.")
        elif vals and len({v.lower() for v in vals}) <= 6 and len(vals) > len({v.lower() for v in vals}):
            counts = {}
            for v in vals:
                counts[v.lower()] = counts.get(v.lower(), 0) + 1
            lines.append(f"{name}, column {h}: " + ", ".join(f"{k} = {n}" for k, n in counts.items()) + ".")
    return "\n".join(lines[:max_lines])


def digests(texts) -> list:
    """Digest lines for every .csv/.tsv in {name: text}."""
    out = []
    for name, text in texts.items():
        if name.lower().endswith((".csv", ".tsv")):
            d = table_digest(name, text)
            if d:
                out.append(d)
    return out


def sheet(digest_lines, figures) -> str:
    """The text the writer sees as its last material. '' when there is nothing to say."""
    body = list(digest_lines) + [f"{k} = {shown} = {show(v)}" for k, (shown, v) in figures.items()]
    return HEADER + "\n" + "\n".join(body) if body else ""


def has_number(text, value) -> bool:
    """Is the number written in the text? 105600 is found in "¥105,600" and "１０５，６００", 1234.5 in "1,234.50";
    a minus sign is not required (a discount of -8000 is usually written "8,000 off")."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = abs(value)
    t = re.sub(r"(?<=\d),(?=\d{3})", "", unicodedata.normalize("NFKC", text))
    tail = "0*" if "." in str(value) else r"(?:\.0+)?"
    return re.search(r"(?<![\d.])" + re.escape(str(value)) + tail + r"(?![\d]|\.\d)", t) is not None


def required_for(clauses, figures) -> list:
    """Computed numbers the text must state: the figure's name shares a word with something the owner asked to be in
    the text (seats_left <- "how many seats are still left"; subtotal, discount, tax, total <- F8's "with a subtotal ...").
    Dates are shown, never required. Words of 3+ letters (the design says 4+, but its own F8 example needs `tax`)."""
    skip = {"the", "and", "any", "for", "how", "many", "much", "are", "still", "with", "they", "all", "this", "that"}
    words = {w for c in clauses for w in re.findall(r"[a-z]{3,}", c.lower())} - skip
    out = []
    for name, (_, v) in figures.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or (isinstance(v, float) and abs(v) < 1):
            continue                    # a date, or a rate like 0.1: the text says "10%", so "0.1" must not be demanded
        if words & set(w for w in name.split("_") if len(w) >= 3):
            out.append((name, v))
    return out
