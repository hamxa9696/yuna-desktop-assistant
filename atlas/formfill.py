"""Form filling that reads little and writes almost nothing.

Path A (first time, AI):   page map (form controls only) + note -> model answers {"fills":[{"id","value"}]}
                            with a locked JSON format (ids limited to real fields) -> fill -> read back -> stop before submit.
Path B (repeat, no AI):    recipe = field labels + slot names saved from a verified Path A run.
                            New data as slots (dict) -> fill by label -> read back. Zero model tokens.
Path B2 (repeat, free-text note): model only extracts the recipe's slots from the note (no page reading).

Never clicks submit/send/pay: the caller (owner) does that.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
import zlib

from atlas.pagemap import EXTRACT_JS, format_item, locator

FILLABLE = ("textbox", "select", "checkbox")
SERVER = "http://127.0.0.1:8792"


def form_items(page_data: dict) -> list[dict]:
    """Form mode: only things you can type into / choose (no links, no buttons)."""
    return [i for i in page_data["items"] if i["role"].split(":")[0] in FILLABLE]


def form_map(items: list[dict]) -> str:
    return "\n".join(format_item(i) for i in items)


QUOTED = {"type": "object", "properties": {"quote": {"type": "string", "maxLength": 120}, "answer": {"type": "string", "enum": ["yes", "no", ""]}},
          "required": ["quote", "answer"]}


def schema_for(items: list[dict]) -> dict:
    """Text/select fields -> fills[id,value]. Checkboxes -> checks[id,quote,answer]: quote first, so the model
    finds the deciding words before it decides; code then checks the quote is really in the note."""
    ids = [i["id"] for i in items if i["role"] != "checkbox"]
    cids = [i["id"] for i in items if i["role"] == "checkbox"]
    short = {"type": "string", "maxLength": 120}
    props = {"fills": {"type": "array", "maxItems": max(1, len(ids)), "items": {
        "type": "object", "properties": {"id": {"type": "integer", "enum": ids}, "value": short},
        "required": ["id", "value"]}}}
    if cids:
        props["checks"] = {"type": "array", "maxItems": len(cids), "items": {"type": "object", "properties": {
            "id": {"type": "integer", "enum": cids}, "quote": short, "answer": QUOTED["properties"]["answer"]},
            "required": ["id", "quote", "answer"]}}
    return {"type": "object", "properties": props, "required": list(props)}


def confirm_quote(question: str, quote: str) -> str:
    """Second look, on the quote alone (~40 words read, 1 written): does it really decide this yes/no field?"""
    ans, _ = ask_model('Words from a note: "%s"\nQuestion: %s\nAnswer yes, no, or unclear if these words do not '
                       'directly say it.' % (quote, question),
                       {"type": "object", "properties": {"a": {"type": "string", "enum": ["yes", "no", "unclear"]}},
                        "required": ["a"]}, 20)
    return ans.get("a", "unclear")


def checked_answer(note: str, label: str, quote: str, answer: str) -> str:
    """yes/no only if the quote is really in the note AND a second look at the quote alone agrees."""
    if answer not in ("yes", "no") or not quote_ok(note, quote):
        return ""
    return answer if confirm_quote("%s?" % label.rstrip(" *?"), quote) == answer else ""


def quote_ok(note: str, quote: str) -> bool:
    """Show me the words: the quote must really be in the note (at least 4 letters)."""
    q = norm(re.sub(r"^[\W_]+|[\W_]+$", "", str(quote)))
    return len(q) >= 4 and q in norm(note)


PROMPT = """Fill this web form from the note. Use ONLY facts in the note; skip fields the note does not cover.
For a select, the value must be one of its options.
Checkboxes go in "checks": only for a checkbox the note speaks about, first copy the exact words from the note
that decide it ("quote"), then answer yes or no. Skip checkboxes the note does not mention.
Copy names exactly as written.
{hints}
FORM:
{form}

NOTE:
{note}"""

# ---- things plain code does better than a model: exact emails, phones, amounts ----
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(?<![\w@])\+?\d[\d\s().-]{5,}\d(?![\w@])")
AMOUNT_RE = re.compile(r"(\$|usd\s*)?~?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m|thousand)?\b\s*(usd|dollars?)?", re.I)
AMOUNT_WORDS = re.compile(r"(budget|deal|value|quote|est\.?|worth|around|about)\W*(\w+\W*){0,3}$", re.I)


def extract_easy(note: str) -> dict:
    out = {"note": note.strip()} if note and note.strip() else {}
    m = EMAIL_RE.search(note)
    if m:
        out["email"] = m.group(0).rstrip(".")
    rest = EMAIL_RE.sub(" ", note)
    phones = [p.strip() for p in PHONE_RE.findall(rest) if len(re.sub(r"\D", "", p)) >= 7]
    if phones:
        out["phone"] = phones[0]
    for p in phones:
        rest = rest.replace(p, " ")
    for m in AMOUNT_RE.finditer(rest):
        cur, num, suf, word = m.groups()
        before = rest[max(0, m.start() - 30):m.start()]
        if not (cur or suf or word or AMOUNT_WORDS.search(before)):
            continue
        v = float(num.replace(",", ""))
        v *= {"k": 1e3, "thousand": 1e3, "m": 1e6}.get((suf or "").lower(), 1)
        out["amount"] = str(int(v)) if v == int(v) else str(v)
        break
    return out


EASY_ROLE = {"textbox:email": "email", "textbox:tel": "phone", "textbox:number": "amount",
             "textbox:multiline": "note"}  # a free-text box gets the note itself, pasted by code


def ask_model(prompt: str, schema: dict, max_tokens: int = 700) -> tuple[dict, dict]:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}}
    req = urllib.request.Request(SERVER + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=600))
    t = d.get("timings", {})
    stats = {"read_tok": t.get("prompt_n", 0), "write_tok": t.get("predicted_n", 0),
             "model_s": round((t.get("prompt_ms", 0) + t.get("predicted_ms", 0)) / 1000, 2)}
    try:
        return json.loads(d["choices"][0]["message"]["content"]), stats
    except ValueError:  # cut off or broken: count as a failed answer, never guess
        stats["broken"] = True
        return {}, stats


def apply_fill(page, item: dict, value: str) -> None:
    loc = locator(page, item["id"])
    role = item["role"].split(":")[0]
    if role == "select":
        loc.select_option(label=value)
    elif role == "checkbox":
        loc.set_checked(value.strip().lower() in ("yes", "true", "1", "x", "checked"))
    else:
        if item["role"] == "textbox:number":
            value = re.sub(r"[^0-9.]", "", value)
        loc.fill(value)


def read_back(page) -> dict:
    """Fresh page map after filling; returns {label: value-or-checked}."""
    data = page.evaluate(EXTRACT_JS)
    out = {}
    for i in form_items(data):
        out[i["label"]] = ("yes" if i.get("checked") else "no") if "checked" in i else i.get("value", "")
    return out


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def same(got: str, want: str) -> bool:
    """Read-back check. The page map keeps 80 characters, so long text matches if it starts the same."""
    g, w = norm(got), norm(want)
    return g == w or (len(g) >= 75 and w.startswith(g))


def fill_with_ai(page, note: str, hints: str = "") -> dict:
    """Code fills email/phone/amount fields; the model only sees and answers the judgment fields."""
    t0 = time.perf_counter()
    items = form_items(page.evaluate(EXTRACT_JS))
    by_id = {i["id"]: i for i in items}
    easy = extract_easy(note)
    code_fills = [{"id": i["id"], "value": easy[EASY_ROLE[i["role"]]]} for i in items
                  if i["role"] in EASY_ROLE and EASY_ROLE[i["role"]] in easy]
    ask = [i for i in items if i["role"] not in EASY_ROLE]
    answer, stats = ask_model(PROMPT.format(form=form_map(ask), note=note, hints=hints and "HINTS: " + hints + "\n"),
                              schema_for(ask))
    checks = []
    for c in answer.get("checks", []):
        if c.get("id") in by_id:
            v = checked_answer(note, by_id[c["id"]]["label"], c.get("quote", ""), c.get("answer", ""))
            if v:
                checks.append({"id": c["id"], "value": v})
    seen = set()
    fills = {}
    for f in code_fills + answer.get("fills", []) + checks:
        it = by_id.get(f["id"])
        if it is None or not str(f["value"]).strip() or f["id"] in seen:
            continue
        seen.add(f["id"])
        try:
            apply_fill(page, it, str(f["value"]))
            fills[it["label"]] = str(f["value"])
        except Exception as e:  # e.g. option not in list
            fills[it["label"]] = "ERROR: %s" % e
    got = read_back(page)
    mismatched = [k for k, v in fills.items() if not same(got.get(k, ""), v) and not
                  (k in got and got[k] in ("yes", "no"))]
    return {"path": "ai", "fills": fills, "read_back": got, "mismatched": mismatched,
            "seconds": round(time.perf_counter() - t0, 2), **stats}


def make_recipe(url: str, fills: dict, slots: dict, types: dict | None = None, hints: dict | None = None,
                checks: list | None = None) -> dict:
    """slots: {slot_name: field_label}. Built from a verified run; blanks are named so new data can be poured in.
    types: {slot: email|phone|amount} filled by code; hints: {slot: one-line rule} for the model."""
    return {"kind": "form", "url": url, "fields": slots, "types": types or {}, "hints": hints or {},
            "checks": checks or [], "never_click": ["submit", "send", "pay"]}


def fill_with_recipe(page, recipe: dict, data: dict) -> dict:
    """No AI: find each field by its label on a fresh page map and fill it."""
    t0 = time.perf_counter()
    items = form_items(page.evaluate(EXTRACT_JS))
    by_label = {norm(i["label"]): i for i in items}
    fills, missing = {}, []
    for slot, label in recipe["fields"].items():
        if slot not in data or str(data[slot]).strip() == "":
            continue
        it = by_label.get(norm(label))
        if it is None:
            missing.append(label)  # page changed: AI repair needed
            continue
        try:
            apply_fill(page, it, str(data[slot]))
            fills[label] = str(data[slot])
        except Exception as e:
            fills[label] = "ERROR: %s" % str(e).splitlines()[0]
    got = read_back(page)
    mismatched = [k for k, v in fills.items() if not same(got.get(k, ""), v) and got.get(k) not in ("yes", "no")]
    return {"path": "recipe", "fills": fills, "read_back": got, "mismatched": mismatched, "missing": missing,
            "seconds": round(time.perf_counter() - t0, 3), "read_tok": 0, "write_tok": 0, "model_s": 0}


SLOT_PROMPT = """Pull these fields out of the note. Leave a field empty if the note does not say it.
Copy names exactly as written.
Fields: {slots}
{hints}
NOTE:
{note}"""


NOTE_MARK = "@@NOTE@@"


def _post(path: str, body: dict) -> dict:
    req = urllib.request.Request(SERVER + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def ask_fast(prompt_with_mark: str, note: str, grammar: str, max_tokens: int = 300) -> tuple[dict, dict]:
    """Saved reading + compact answer. The fixed instructions (everything before the note) are read once and the
    model's memory at exactly that point is saved to disk; each call restores it (~0.3 s) and reads only the note.
    Needs llama-server started with --slot-save-path. Falls back to a full read if restore fails."""
    full = _post("/apply-template", {"messages": [{"role": "user", "content": prompt_with_mark}],
                                     "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    prefix = full[:full.index(NOTE_MARK)]
    name = "pre_%s.bin" % zlib.adler32(prefix.encode())
    stats = {"restored": False}
    try:
        _post("/slots/0?action=restore", {"filename": name})
        stats["restored"] = True
    except Exception:
        try:
            _post("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True})
            _post("/slots/0?action=save", {"filename": name})
        except Exception:
            pass
    d = _post("/completion", {"prompt": full.replace(NOTE_MARK, note), "n_predict": max_tokens, "grammar": grammar,
                              "temperature": 0, "cache_prompt": True})
    t = d.get("timings", {})
    stats.update(read_tok=t.get("prompt_n", 0), write_tok=t.get("predicted_n", 0),
                 model_s=round((t.get("prompt_ms", 0) + t.get("predicted_ms", 0)) / 1000, 2))
    try:
        return json.loads(d["content"]), stats
    except ValueError:
        return {}, dict(stats, broken=True)


def slots_from_note(recipe: dict, note: str, options: dict | None = None, fast: bool = False) -> tuple[dict, dict]:
    """Path B2: only the recipe's blanks, no page reading. Typed blanks (email/phone/amount) come from code.
    fast=True: saved reading of the instructions + compact one-line answer (see ask_fast)."""
    easy = extract_easy(note)
    types = recipe.get("types", {})
    names = [n for n in recipe["fields"] if n not in types]
    props = {n: {"type": "string"} for n in names}
    for n, opts in (options or {}).items():
        if n in props:
            props[n] = {"type": "string", "enum": [""] + list(opts)}
    hints = "".join("%s must be one of: %s\n" % (n, ", ".join(o)) for n, o in (options or {}).items() if n in props)
    hints += "".join("%s: %s\n" % (n, h) for n, h in recipe.get("hints", {}).items() if n in props)
    checks = [n for n in recipe.get("checks", []) if n in props]
    for n in checks:
        props[n] = QUOTED
    if checks:
        hints += ("For %s: first copy the exact words from the note that decide it (quote), then answer yes or no; "
                  "leave both empty if the note does not mention it.\n" % ", ".join(checks))
    schema = {"type": "object", "properties": props, "required": names}
    prompt = SLOT_PROMPT.format(slots=", ".join(names), hints=hints, note=NOTE_MARK)
    if fast:
        enums = {n: opts for n, opts in (options or {}).items() if n in props and n not in checks}
        slots, stats = ask_fast(prompt, note, compact_grammar(names, enums, checks))
    else:
        slots, stats = ask_model(prompt.replace(NOTE_MARK, note), schema, 500)
    for n in checks:
        v = slots.get(n) if isinstance(slots.get(n), dict) else {}
        slots[n] = checked_answer(note, recipe["fields"][n], v.get("quote", ""), v.get("answer", ""))
    for n, t in types.items():
        slots[n] = easy.get(t, "")
    return slots, stats


# ---- write fewer words: compact one-line answers + saved reading of the fixed instructions ----
def _lit(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def compact_grammar(order: list, enums: dict | None = None, checks=()) -> str:
    """GBNF for {"a":"..","b":"..",...} in a fixed key order, no spaces or line breaks: fewer words to write."""
    enums = enums or {}
    parts = []
    for i, n in enumerate(order):
        key = _lit(("{" if i == 0 else ",") + '"%s":' % n) + ' " "?'  # one optional space: the model's habit
        if n in checks:
            val = _lit('{"quote":') + ' " "? str ' + _lit(',"answer":') + ' " "? yn ' + _lit("}")
        elif n in enums:
            val = "(" + " | ".join(_lit('"%s"' % o) for o in [""] + list(enums[n])) + ")"
        else:
            val = "str"
        parts.append(key + " " + val)
    return "\n".join(["root ::= " + " ".join(parts) + " " + _lit("}"),
                      r'str ::= "\"" [^"\\\n]{0,100} "\""',
                      'yn ::= "\\"yes\\"" | "\\"no\\"" | "\\"\\""'])
