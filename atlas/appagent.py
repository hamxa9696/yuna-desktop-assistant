"""Do a small job inside a Windows app: AI the first time, recipe (no AI) after.

AI path:   open app (code) -> loop: app map + visible text -> model picks ONE step {action,id,text} (locked format)
           -> do it -> re-read -> ... until "done" with the answer. Max 8 steps. Never clicks send/submit/pay/delete.
Recipe:    the steps of a successful run, pointing at controls by kind+name (not screen position), with the task's
           values turned into blanks; an answer is read from the line that starts with the same words. Replays with no AI.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from atlas import apps
from atlas.appmap import act, read_window
from atlas.formfill import ask_model

ROOT = Path(__file__).resolve().parent.parent / "workspace" / "recipes" / "apps"
ACTIONS = ["click", "type", "key", "done"]

STEP_PROMPT = """You control a Windows app to do a job. Pick the ONE next step.
Actions:
- click: press the control with that id (text empty).
- type: REPLACE all text of an edit id with text.
- key: press keys in the window. Plain text types it; ^s = Ctrl+S; {{ENTER}} = Enter.
  For a calculator press the whole sum including = in one key step, e.g. 1234*56=
- done: the job is finished. If the job asks a question, text = ONLY the answer value copied exactly from
  TEXT ON SCREEN (e.g. 69,104 or 16 GB or a comma list of names). Otherwise text = ok.
Never repeat a step that is already in STEPS SO FAR. If the answer is already visible, choose done right away.
JOB: {goal}
STEPS SO FAR: {history}
CONTROLS:
{controls}
TEXT ON SCREEN:
{text}"""


def _schema(ids: list[int]) -> dict:
    return {"type": "object", "properties": {"action": {"type": "string", "enum": ACTIONS},
                                             "id": {"type": "integer", "enum": [0] + ids},
                                             "text": {"type": "string", "maxLength": 400}},
            "required": ["action", "id", "text"]}


def _controls(items: list[dict], limit: int = 60) -> str:
    out = []
    for it in items[:limit]:
        s = '[%d] %s "%s"' % (it["id"], it["kind"], it["name"])
        if it.get("value"):
            s += ' = "%s"' % it["value"]
        out.append(s)
    return "\n".join(out)


SHORTCUT = re.compile(r"^(ctrl|control|alt|shift)\s*\+\s*(\w+)$", re.I)
NAMED = {"enter": "{ENTER}", "return": "{ENTER}", "tab": "{TAB}", "escape": "{ESC}", "esc": "{ESC}"}


def normalize_keys(text: str) -> str:
    """Model habits -> real key presses: 'Ctrl+S' -> '^s', 'Enter' -> '{ENTER}'. Alt+F4-style closing is refused."""
    t = text.strip()
    m = SHORTCUT.match(t)
    if m:
        mod, key = m.group(1).lower(), m.group(2).lower()
        if mod == "alt" and key == "f4":
            return ""
        return {"ctrl": "^", "control": "^", "alt": "%", "shift": "+"}[mod] + (key if len(key) == 1 else "{%s}" % key.upper())
    return NAMED.get(t.lower(), text)


def on_screen(answer: str, screen: str) -> str:
    """Show me the words: the part of the answer that really is on screen ('' if none).
    A sentence like 'The result is 69104' is cut down to the value the screen shows ('69,104')."""
    a = answer.strip().strip(".")
    flat = re.sub(r"\s+", " ", screen)
    if a and a in flat:
        return a
    names = [x.strip() for x in a.split(",") if x.strip()]
    if len(names) > 1 and all(n in flat for n in names):
        return a
    for v in sorted(re.findall(r"\d[\d,.]*(?:\s?[A-Za-z]{1,3}\b)?", a), key=len, reverse=True):
        for form in (v, "{:,}".format(int(v.replace(",", ""))) if v.replace(",", "").isdigit() else v):
            if form in flat:
                return form
    return ""


def run_ai(goal: str, app: str, target: str | None = None, max_steps: int = 8) -> dict:
    t0 = time.perf_counter()
    win, open_s = apps.open_app(app, target)
    time.sleep(0.6)
    steps, history, stats = [], [], {"read_tok": 0, "write_tok": 0, "model_s": 0.0, "calls": 0}
    answer, ok = "", False
    for _ in range(max_steps):
        items, _ = read_window(win)
        items = [i for i in items if i["kind"] != "text"]
        text = apps.read_text(win, 40)
        prompt = STEP_PROMPT.format(goal=goal, history="; ".join(history) or "none",
                                    controls=_controls(items), text=text)
        step, st = ask_model(prompt, _schema([i["id"] for i in items]), 160)
        for k in ("read_tok", "write_tok", "model_s"):
            stats[k] += st.get(k, 0)
        stats["calls"] += 1
        a = step.get("action")
        if a == "done":
            question = "?" in goal or step.get("text", "").strip().lower() not in ("", "ok", "done")
            if question:
                time.sleep(0.3)
                text = apps.read_text(win, 80)
                answer = on_screen(step.get("text", ""), text)
                if not answer:
                    history.append("done with %r, but that is NOT on screen (rejected)" % step.get("text", ""))
                    continue
            ok = True
            done = {"action": "done", "answer_line": answer_line(text, answer) if question else None}
            if question and done["answer_line"] is None:
                done["answer_items"] = list_of(items, answer)  # a list answer: read that same list next time
            steps.append(done)
            break
        it = next((i for i in items if i["id"] == step.get("id")), None)
        if a in ("click", "type") and it is None:
            history.append("%s on a missing id (ignored)" % a)
            continue
        if a == "click":
            step["text"] = ""  # the model sometimes explains itself here; a click needs no text
        if a == "key":
            step["text"] = normalize_keys(step.get("text", ""))
            if not step["text"]:
                history.append("key refused")
                continue
            win.set_focus()
            win.type_keys(step["text"], pause=0.02, with_spaces=True)
            res = "ok"
        else:
            res = act(items, it["id"], a, step.get("text", ""))
        steps.append({"action": a, "kind": it["kind"] if it and a != "key" else "",
                      "name": it["name"] if it and a != "key" else "", "text": step.get("text", "")})
        history.append("%s %s%s -> %s" % (a, ('"%s" ' % it["name"]) if it else "", repr(step.get("text", "")), res))
        time.sleep(0.4)
    return {"path": "ai", "ok": ok, "answer": answer, "steps": steps, "window": win, "open_s": open_s,
            "seconds": round(time.perf_counter() - t0, 2), **stats}


def list_of(items: list[dict], answer: str) -> dict | None:
    """Which list the answer's names came from (its parent control), so the recipe reads only that list."""
    names = [x.strip() for x in answer.split(",") if x.strip()]
    for it in items:
        if it["name"] in names:
            try:
                return {"kind": it["kind"], "parent": it["ctrl"].parent().element_info.name}
            except Exception:
                return {"kind": it["kind"], "parent": None}
    return None


def answer_line(text: str, answer: str) -> str | None:
    """The words in front of the answer on its screen line (e.g. 'Display is '), so a recipe can read it with no AI."""
    a = answer.strip()
    if not a:
        return None
    variants = {a, a.replace(",", ""), "{:,}".format(int(a.replace(",", ""))) if a.replace(",", "").isdigit() else a}
    for line in text.splitlines():
        for v in variants:
            i = line.find(v)
            if i > 0:
                return line[:i]
    return None


def make_recipe(name: str, app: str, target: str | None, steps: list[dict], slots: dict) -> dict:
    """Turn the task's values into blanks: '1234*56=' with slots {a:1234,b:56} -> '{a}*{b}='."""
    out = []
    for s in steps:
        s = dict(s)
        if s.get("text"):
            for k, v in sorted(slots.items(), key=lambda kv: -len(str(kv[1]))):
                s["text"] = s["text"].replace(str(v), "{%s}" % k)
        out.append(s)
    return {"name": name, "app": app, "target": target, "steps": out, "never_click": ["send", "submit", "pay", "delete"]}


def save_recipe(r: dict, root: Path = ROOT) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    p = root / (re.sub(r"[^a-z0-9]+", "_", r["name"].lower()).strip("_") + ".json")
    p.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return p


def load_recipe(name: str, root: Path = ROOT) -> dict | None:
    p = root / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_recipe(r: dict, values: dict | None = None) -> dict:
    """No AI: replay steps by control kind+name; read the answer from its line."""
    t0 = time.perf_counter()
    values = values or {}
    target = r.get("target")
    if target:
        target = target.format(**values)
    win, open_s = apps.open_app(r["app"], target)
    time.sleep(0.6)
    answer, ok, problems = "", True, []
    for s in r["steps"]:
        text = (s.get("text") or "").format(**values)
        if s["action"] == "done":
            if s.get("answer_items"):
                items, _ = read_window(win)
                want = s["answer_items"]
                names = []
                for i in items:
                    try:
                        par = i["ctrl"].parent().element_info.name
                    except Exception:
                        par = None
                    if i["kind"] == want["kind"] and i["name"] and par == want["parent"]:
                        names.append(i["name"])
                answer = ", ".join(names)
                ok = bool(answer)
            elif s.get("answer_line"):
                screen = apps.read_text(win, 80)
                line = next((l for l in screen.splitlines() if l.startswith(s["answer_line"])), None)
                answer = line[len(s["answer_line"]):].strip() if line else ""
                ok = bool(answer)
            break
        if s["action"] == "key":
            win.set_focus()
            win.type_keys(text, pause=0.02, with_spaces=True)
        else:
            items, _ = read_window(win)
            it = next((i for i in items if i["kind"] == s["kind"] and i["name"] == s["name"]), None)
            if it is None:
                problems.append("control gone: %s %r (AI repair needed)" % (s["kind"], s["name"]))
                ok = False
                break
            act(items, it["id"], s["action"], text)
        time.sleep(0.3)
    return {"path": "recipe", "ok": ok, "answer": answer, "problems": problems, "window": win, "open_s": open_s,
            "seconds": round(time.perf_counter() - t0, 2), "read_tok": 0, "write_tok": 0, "model_s": 0, "calls": 0}
