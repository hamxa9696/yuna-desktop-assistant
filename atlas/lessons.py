"""Switch "lessons" (Reflexion-style): when a check failed and a repair fixed it, keep a short generic lesson and show the
three most relevant ones to the writer next time. No model call: the lesson is chosen by code from the kind of failure, so
it can never contain a task's names or numbers. Standard library only."""
import json
import re
import time
from pathlib import Path

MAX_LESSONS = 200
SHOW = 3
SHOW_WORDS = 80
MAX_WORDS = 25

# (pattern on the failure message, kind, what went wrong + the rule). Each text is <= 25 words.
RULES = [
    (r"^numbers not found in the sources", "numbers",
     "A number or date was not in the material. Copy every figure exactly as the material writes it; omit any figure it does not give."),
    (r"^missing: ", "missing",
     "A required name or fact was left out. Put every item the task names into the text, written exactly as given."),
    (r"^count: ", "count",
     "The number of items was wrong. Count the items asked for and write exactly that many."),
    (r"^too similar to ", "similar",
     "Two texts for different recipients were nearly the same. Give each its own opening, angle and wording."),
    (r"^copies the source", "copy",
     "The text copied the material word for word. Rewrite it in new words and keep only the facts."),
    (r"^(too long|thread post|\d+ words|\d+ (?:characters|sentences|lines|bullets))", "length",
     "The text broke a length limit. Check the limit first and cut the text to fit before finishing."),
    (r"^the computed figure", "figure",
     "A figure computed for the task was missing. State every computed figure exactly as given."),
    (r"^form: ", "form",
     "The file's format was wrong (dates, tables or columns). Use one consistent format and check every row has the header's fields."),
    (r"^(code does not compile|code: )", "code",
     "The code failed a check taken from the task. Re-read the stated examples and make the function return exactly those results."),
    (r"^(address it to|start with a|template placeholders|contains invisible|states a status|it passes on figures)", "style",
     "The text missed a stated instruction (greeting, subject line, private remarks). Follow every explicit instruction in the task."),
]
STOP = set("""the a an and or of to in on for with from that this these those it is are be as at by into about your our my
write make save using use file files text please then each new short""".split())


def words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOP]


def kind_of(path: str, is_code=False, is_data=False) -> str:
    return "code" if is_code else "data" if is_data else "text"


def lesson_for(fail: str):
    """-> (kind, lesson text) for a failure message, or None when it has no generic lesson."""
    for pat, kind, text in RULES:
        if re.search(pat, fail):
            return kind, text
    return None


def norm(text: str) -> str:
    return " ".join(words(text))


def load(path) -> list:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return [x for x in got if isinstance(x, dict) and isinstance(x.get("text"), str)]
    except Exception:
        return []


def save(path, lessons: list) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(lessons[-MAX_LESSONS:], ensure_ascii=False, indent=1), encoding="utf-8")


def add(path, request: str, out_path: str, fixed: list, is_code=False, is_data=False) -> int:
    """Remember one lesson per kind of failure that a repair fixed. Duplicates (same text) only refresh the entry.
    -> number of new lessons."""
    ext = Path(out_path).suffix.lower().lstrip(".")
    kind = kind_of(out_path, is_code, is_data)
    cur, new = load(path), 0
    for f in fixed:
        got = lesson_for(f)
        if not got or len(got[1].split()) > MAX_WORDS:
            continue
        key = norm(got[1])
        hit = next((x for x in cur if norm(x["text"]) == key), None)
        if hit:
            hit["seen"] = hit.get("seen", 1) + 1
            hit["ts"] = time.time()
            hit["exts"] = sorted(set(hit.get("exts", [])) | {ext})
            hit["kinds"] = sorted(set(hit.get("kinds", [])) | {kind})
            hit["words"] = sorted(set(hit.get("words", [])) | set(words(request)[:10]))[:30]
            continue
        cur.append({"text": got[1], "why": got[0], "exts": [ext], "kinds": [kind], "words": words(request)[:10],
                    "seen": 1, "ts": time.time()})
        new += 1
    if fixed:
        # an overfull file loses its oldest, least-repeated lessons first
        if len(cur) > MAX_LESSONS:
            cur.sort(key=lambda x: (x.get("seen", 1), x.get("ts", 0)))
            cur = sorted(cur[len(cur) - MAX_LESSONS:], key=lambda x: x.get("ts", 0))
        save(path, cur)
    return new


def top(path, request: str, out_path: str, is_code=False, is_data=False, n=SHOW, cap=SHOW_WORDS) -> list[str]:
    """The n most relevant lessons: file type (2) + kind of output (1) + shared request words, then how often seen."""
    ext = Path(out_path).suffix.lower().lstrip(".")
    kind = kind_of(out_path, is_code, is_data)
    rw = set(words(request))
    scored = []
    for x in load(path):
        s = (2 if ext in x.get("exts", []) else 0) + (1 if kind in x.get("kinds", []) else 0) + len(rw & set(x.get("words", [])))
        if s > 0:
            scored.append((s, x.get("seen", 1), x["text"]))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    out, used = [], 0
    for _, _, text in scored[:n]:
        w = len(text.split())
        if used + w > cap:
            break
        out.append(text)
        used += w
    return out


def hint(path, request: str, out_path: str, is_code=False, is_data=False) -> str:
    got = top(path, request, out_path, is_code, is_data)
    return ("Lessons from earlier mistakes: " + " ".join(f"({i + 1}) {t}" for i, t in enumerate(got))) if got else ""
