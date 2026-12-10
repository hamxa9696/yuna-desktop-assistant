"""Open Windows apps by name and read their data, with no AI.

open_app("calculator")                       -> window (new one, tracked so Atlas only closes its own)
open_app("notepad", r"C:\\atlas\\x.txt")       -> opens that file
open_app("settings", "ms-settings:about")    -> a Settings page directly (code beats clicking)
read_text(win)                               -> the visible text of a window as short lines (labels, values, list rows)
close_ours()                                 -> closes only windows Atlas opened
"""
from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import time
from pathlib import Path

INDEX = Path(__file__).resolve().parent.parent / "workspace" / "apps_index.json"
ALIASES = {"explorer": "File Explorer", "files": "File Explorer", "calc": "Calculator", "browser": "Microsoft Edge",
           "edge": "Microsoft Edge", "chrome": "Google Chrome", "mail": "Outlook", "email": "Outlook",
           "settings": "Settings", "notes": "Notepad", "text editor": "Notepad",
           "codex": "ChatGPT", "codecs": "ChatGPT", "codex app": "ChatGPT", "chat gpt": "ChatGPT", "chatgpt app": "ChatGPT"}
_OPENED: list[tuple] = []  # (title, handles that existed before) for each window Atlas opened


def app_index(refresh: bool = False) -> list[dict]:
    """Start-menu apps [{Name, AppID}], cached for a day (asking Windows takes ~1 s)."""
    if not refresh and INDEX.exists() and time.time() - INDEX.stat().st_mtime < 86400:
        return json.loads(INDEX.read_text(encoding="utf-8"))
    out = subprocess.run([os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe"), "-NoProfile", "-Command",
                          "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress"],
                         capture_output=True, text=True, encoding="utf-8", timeout=60).stdout
    apps = json.loads(out or "[]")
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(apps), encoding="utf-8")
    return apps


def find_app(name: str) -> dict | None:
    apps = app_index()
    want = ALIASES.get(name.strip().lower(), name).lower()
    names = {a["Name"].lower(): a for a in apps}
    if want in names:
        return names[want]
    starts = [a for n, a in names.items() if n.startswith(want)]
    if starts:
        return min(starts, key=lambda a: len(a["Name"]))
    inside = [a for n, a in names.items() if want in n]
    if inside:
        return min(inside, key=lambda a: len(a["Name"]))
    # the package id knows other names: the "ChatGPT" app is package OpenAI.Codex, so "codex" finds it
    squeezed = want.replace(" ", "")
    by_id = [a for a in apps if len(squeezed) >= 4 and squeezed in a.get("AppID", "").lower()]
    if by_id:
        return min(by_id, key=lambda a: len(a["Name"]))
    # only near-identical spellings ("calculater"); 0.6 matched "codecs" to Node.js (2026-12-10)
    m = difflib.get_close_matches(want, list(names), n=1, cutoff=0.82)
    return names[m[0]] if m else None


def _top_windows() -> dict:
    from pywinauto import Desktop
    out = {}
    for w in Desktop(backend="uia").windows():
        try:
            if w.is_visible():  # apps like Settings keep a hidden window alive between uses
                out[w.handle] = w
        except Exception:
            pass
    return out


def _wait_window(before: dict, title_hint: str, timeout: float = 15) -> object | None:
    """A window that appeared after launch, or an existing one whose title matches (single-window apps)."""
    end = time.time() + timeout
    hint = title_hint.lower()
    while time.time() < end:
        now = _top_windows()
        new = [w for h, w in now.items() if h not in before and w.window_text()]
        pick = [w for w in new if hint in w.window_text().lower()] or new
        if pick:
            return pick[0]
        same = [w for w in now.values() if hint and hint in w.window_text().lower()]
        if same and time.time() > end - timeout + 3:  # app reused a window it already had
            return same[0]
        time.sleep(0.2)
    return None


def open_app(name: str, target: str | None = None, title_hint: str | None = None):
    """Open an app (optionally with a file, folder or ms-settings: page). Returns (window, seconds)."""
    t0 = time.perf_counter()
    before = _top_windows()
    if target and target.startswith("ms-settings:"):
        os.startfile(target)
        hint = title_hint or "settings"
    elif target and name.lower() in ("explorer", "file explorer", "files"):
        subprocess.Popen(["explorer.exe", target])
        hint = title_hint or Path(target).name
    elif target:
        app = find_app(name)
        exe = {"notepad": "notepad.exe", "paint": "mspaint.exe"}.get((app or {}).get("Name", name).lower())
        if exe:
            subprocess.Popen([exe, target])
        else:
            os.startfile(target)
        hint = title_hint or Path(target).name
    else:
        app = find_app(name)
        if app is None:
            raise LookupError("no app called %r" % name)
        subprocess.Popen(["explorer.exe", "shell:AppsFolder\\" + app["AppID"]])
        hint = title_hint or app["Name"]
    win = _wait_window(before, hint)
    if win is None:
        raise TimeoutError("%s did not open a window" % name)
    if win.handle not in before:
        _OPENED.append((win.window_text(), set(before)))
    try:
        win.set_focus()
    except Exception:
        pass
    return win, round(time.perf_counter() - t0, 2)


def close_ours() -> int:
    """Close only the windows Atlas opened in this run. Returns how many."""
    n = 0
    while _OPENED:
        title, before = _OPENED.pop()
        # UWP apps (Settings, Calculator) may swap their window handle while loading: match by title instead
        for h, w in _top_windows().items():
            if h not in before and w.window_text() == title:
                try:
                    w.close()
                    n += 1
                except Exception:
                    pass
    return n


def read_text(win, max_lines: int = 80) -> str:
    """Visible text of a window: names of text/labels, values of fields, list and table rows. No AI, no screenshot."""
    lines, seen = [], set()
    for c in win.descendants():
        try:
            ct = c.element_info.control_type
            if ct not in ("Text", "Edit", "Document", "ListItem", "DataItem", "TreeItem", "Hyperlink", "Header",
                          "HeaderItem", "Group"):
                continue
            if not c.is_visible():
                continue
            name = re.sub(r"\s+", " ", c.element_info.name or "").strip()
            val = ""
            if ct in ("Edit", "Document"):
                try:
                    val = re.sub(r"\s+", " ", c.iface_value.CurrentValue or "").strip()
                except Exception:
                    val = ""
            s = (name + (": " + val if val and val != name else "")).strip()[:160]
            if s and s not in seen and (ct != "Group" or len(s) < 60):
                seen.add(s)
                lines.append(s)
            if len(lines) >= max_lines:
                break
        except Exception:
            continue
    return "\n".join(lines)


def front_title() -> str:
    """Title of the window in front right now."""
    import ctypes
    u = ctypes.windll.user32
    h = u.GetForegroundWindow()
    n = u.GetWindowTextLengthW(h)
    buf = ctypes.create_unicode_buffer(n + 1)
    u.GetWindowTextW(h, buf, n + 1)
    return buf.value


def bring_to_front(hint: str, timeout: float = 8) -> bool:
    """Wait (up to `timeout`) for a window whose title contains `hint`, put it in front, check it. Once the window
    exists, at most two focus tries (~1 s): a Windows flyout on top must not stall Atlas (2026-12-10: 10 s wait)."""
    hint = hint.lower()
    end = time.time() + timeout
    while time.time() < end:
        found = [w for w in _top_windows().values() if hint in w.window_text().lower() and w.window_text() != "Atlas"]
        if found:
            w = found[0]
            for _ in range(2):
                try:
                    if w.is_minimized():
                        w.restore()
                except Exception:
                    pass
                try:
                    w.set_focus()
                except Exception:
                    pass
                time.sleep(0.3)
                if hint in front_title().lower():
                    return True
            return False
        time.sleep(0.3)
    return False


# apps where pressing Enter only asks an AI / runs a search; in every other app Atlas types but never presses Enter
ENTER_OK = ("chatgpt", "codex", "claude", "copilot", "perplexity", "gemini")
NEW_CHAT = re.compile(r"^new (?:chat|thread|conversation)\b", re.I)


def _input_box(win):
    """The app's text box: an on-screen Edit named like ask/message/prompt/search, else the lowest one on screen."""
    wr = win.rectangle()
    boxes = []
    for c in win.descendants(control_type="Edit"):
        try:
            r = c.rectangle()
            if r.top >= wr.top and r.bottom <= wr.bottom + 2 and r.width() > 60 and c.is_enabled():
                boxes.append(c)
        except Exception:
            pass
    named = [c for c in boxes if re.search(r"ask|message|prompt|search|type|chat|reply", c.window_text() or "", re.I)]
    pool = named or boxes
    return max(pool, key=lambda c: c.rectangle().bottom) if pool else None


def type_into(name: str, text: str, enter: bool = False, new_chat: bool = True) -> dict:
    """Open an app, (start a new chat if it has one), paste `text` into its text box, check it landed.
    Enter is pressed only if asked AND the app is an AI/search app (never mail/messaging)."""
    from atlas import appmap
    app = find_app(name)
    if app is None:
        raise LookupError("no app called %r" % name)
    win, _ = open_app(app["Name"])
    time.sleep(1.5)
    started_new = False
    if new_chat:
        for b in win.descendants(control_type="Button"):
            try:
                if NEW_CHAT.match(b.window_text() or "") and b.is_enabled():
                    b.click_input()
                    started_new = True
                    time.sleep(1.2)
                    break
            except Exception:
                pass
    box = _input_box(win)
    if box is None:
        raise RuntimeError("I couldn't find a text box in %s" % app["Name"])
    box.click_input()
    appmap.write_text(box, text)
    time.sleep(0.3)
    seen = " ".join((box.window_text() or "").split()) + " " + " ".join(read_text(win, 120).split())
    if " ".join(text.split())[:25].lower() not in seen.lower():
        raise RuntimeError("I typed into %s but can't see the text there" % app["Name"])
    sent = False
    key = (app["Name"] + " " + app.get("AppID", "")).lower()
    if enter and any(k in key for k in ENTER_OK):
        box.type_keys("{ENTER}", set_foreground=True)
        sent = True
    return {"app": app["Name"], "typed": True, "entered": sent, "new_chat": started_new}


# ---------- macOS (2026-12-10): the same names, Mac versions (atlas/macos.py). find_app above is shared: it reads
# app_index() and ALIASES, which point at the Mac app list here.
import sys as _sys  # noqa: E402

if _sys.platform == "darwin":
    from atlas import macos as _mac  # noqa: E402
    app_index = _mac.app_index  # noqa: F811
    ALIASES = {**ALIASES, **_mac.ALIASES}
    open_app, close_ours, read_text = _mac.open_app, _mac.close_ours, _mac.read_text  # noqa: F811
    front_title, bring_to_front, type_into = _mac.front_title, _mac.bring_to_front, _mac.type_into  # noqa: F811
