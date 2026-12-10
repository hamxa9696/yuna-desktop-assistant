"""App map: the page-map idea for Windows desktop apps (pywinauto + Windows UI Automation).

A window becomes a short numbered list of the controls you can read, type into or click:
    [2] edit "Text editor" = "hello"
    [5] button "Save"
The model (or a recipe) acts by id. Reading the text of a control needs no screenshot and no AI.
Never clicks Send / Submit / Pay / Delete-type buttons on its own: act() refuses them unless allow_risky=True.
"""
from __future__ import annotations

import re
import time

RISKY = re.compile(r"\b(send|submit|pay|purchase|buy|delete|remove|erase|format|publish|post)\b", re.I)
KINDS = {"Edit": "edit", "Document": "edit", "Button": "button", "CheckBox": "checkbox", "RadioButton": "radio",
         "ComboBox": "combo", "ListItem": "item", "MenuItem": "menu", "TabItem": "tab", "Hyperlink": "link",
         "TreeItem": "item", "SplitButton": "button", "Text": "text"}


def _value(ctrl) -> str:
    for get in (lambda c: c.iface_value.CurrentValue, lambda c: c.window_text(), lambda c: c.texts()[0]):
        try:
            v = get(ctrl)
            if v:
                return re.sub(r"\s+", " ", str(v)).strip()[:80]
        except Exception:
            pass
    return ""


def read_window(win, max_items: int = 120, with_text: bool = False) -> tuple[list[dict], str]:
    """Walk the window's UI tree once; returns (items, map text). 'text' labels only if with_text."""
    items, lines = [], ["WINDOW: %s" % win.window_text()]
    for c in win.descendants():
        try:
            kind = KINDS.get(c.element_info.control_type)
            if not kind or (kind == "text" and not with_text) or not c.is_visible():
                continue
            name = re.sub(r"\s+", " ", c.element_info.name or "").strip()[:60]
            it = {"id": len(items) + 1, "kind": kind, "name": name, "ctrl": c}
            if kind in ("edit", "combo"):
                it["value"] = _value(c)
            if kind == "checkbox":
                try:
                    it["checked"] = bool(c.get_toggle_state())
                except Exception:
                    pass
            items.append(it)
            s = '[%d] %s "%s"' % (it["id"], kind, name)
            if it.get("value"):
                s += ' = "%s"' % it["value"]
            if "checked" in it:
                s += " [x]" if it["checked"] else " [ ]"
            lines.append(s)
            if len(items) >= max_items:
                break
        except Exception:
            continue
    return items, "\n".join(lines)


def _clip_get():
    import win32clipboard as cb
    cb.OpenClipboard()
    try:
        return cb.GetClipboardData(cb.CF_UNICODETEXT) if cb.IsClipboardFormatAvailable(cb.CF_UNICODETEXT) else None
    finally:
        cb.CloseClipboard()


def _clip_set(text):
    import win32clipboard as cb
    cb.OpenClipboard()
    try:
        cb.EmptyClipboard()
        if text is not None:
            cb.SetClipboardData(cb.CF_UNICODETEXT, text)
    finally:
        cb.CloseClipboard()


def write_text(c, text: str) -> None:
    """Replace a field's text reliably. 1) UI Automation 'set value' (single-line fields); 2) paste: select all +
    Ctrl+V, then put the owner's clipboard text back. Typing key by key drops letters in some apps (Win11 Notepad)."""
    try:
        if c.element_info.control_type == "Edit":
            c.iface_value.SetValue(text)
            if _value(c) == re.sub(r"\s+", " ", text).strip()[:80]:
                return
    except Exception:
        pass
    old = None
    try:
        old = _clip_get()
    except Exception:
        pass
    _clip_set(text)
    try:
        c.set_focus()
        c.type_keys("^a^v", set_foreground=True)
        time.sleep(0.2)
    finally:
        try:
            _clip_set(old)
        except Exception:
            pass


def act(items: list[dict], atlas_id: int, action: str, text: str = "", allow_risky: bool = False) -> str:
    it = next(i for i in items if i["id"] == int(atlas_id))
    c = it["ctrl"]
    if action in ("click", "invoke") and RISKY.search(it["name"]) and not allow_risky:
        return "REFUSED: '%s' looks like send/submit/pay/delete; the owner must click it" % it["name"]
    if action == "type":
        write_text(c, text)
    elif action in ("click", "invoke"):
        try:
            c.invoke()
        except Exception:
            c.click_input()
    elif action == "check":
        if not c.get_toggle_state():
            c.toggle()
    elif action == "select":
        c.select(text)
    else:
        raise ValueError(action)
    time.sleep(0.15)
    return "ok"


def read_back(items: list[dict], atlas_id: int) -> str:
    return _value(next(i for i in items if i["id"] == int(atlas_id))["ctrl"])
