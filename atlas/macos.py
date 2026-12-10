"""Open and use Mac apps by name, with no AI (2026-12-10). The macOS twin of the Windows parts of atlas/apps.py.

open_app("calculator")             -> opens Calculator (`open -a`)
open_app("notepad", "/path/x.txt") -> opens the file in TextEdit
bring_to_front("ChatGPT")          -> puts a running app in front (AppleScript)
type_into("chatgpt", "hello")      -> pastes text into the app (needs the Accessibility permission, asked once)

Apps are found by scanning /Applications (and the system app folders) for .app bundles; each bundle's
Info.plist gives its id (like com.openai.chat), so "codex" can still find the ChatGPT app the same way as on
Windows. Reading the text of a window is not built for Mac yet (read_text returns "").
"""
from __future__ import annotations

import json
import plistlib
import subprocess
import time
from pathlib import Path

INDEX = Path(__file__).resolve().parent.parent / "workspace" / "apps_index_mac.json"
APP_DIRS = ("/Applications", "/Applications/Utilities", "/System/Applications", "/System/Applications/Utilities",
            str(Path.home() / "Applications"))
# Windows names people say -> the Mac app that does that job
ALIASES = {"notepad": "TextEdit", "note pad": "TextEdit", "text editor": "TextEdit", "notes": "Notes",
           "explorer": "Finder", "file explorer": "Finder", "files": "Finder", "calc": "Calculator",
           "settings": "System Settings", "control panel": "System Settings", "browser": "Safari",
           "edge": "Microsoft Edge", "chrome": "Google Chrome", "mail": "Mail", "email": "Mail", "outlook": "Microsoft Outlook",
           "paint": "Preview", "photos": "Photos", "command prompt": "Terminal", "powershell": "Terminal", "cmd": "Terminal",
           "codex": "ChatGPT", "codecs": "ChatGPT", "codex app": "ChatGPT", "chat gpt": "ChatGPT", "chatgpt app": "ChatGPT"}
ACCESS_HELP = ("macOS needs your OK for Yuna to type into other apps: open System Settings > Privacy & Security > "
               "Accessibility, switch on Yuna (or Terminal), then ask me again.")


def _bundles() -> list[dict]:
    out, seen = [], set()
    for d in APP_DIRS:
        try:
            items = sorted(Path(d).glob("*.app"))
        except OSError:
            continue
        for app in items:
            name = app.stem
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            bid = ""
            try:
                with open(app / "Contents" / "Info.plist", "rb") as f:
                    info = plistlib.load(f)
                bid = str(info.get("CFBundleIdentifier", ""))
            except Exception:
                pass
            out.append({"Name": name, "AppID": bid, "Path": str(app)})
    return out


def app_index(refresh: bool = False) -> list[dict]:
    """Installed apps [{Name, AppID, Path}], cached for a day."""
    if not refresh and INDEX.exists() and time.time() - INDEX.stat().st_mtime < 86400:
        try:
            return json.loads(INDEX.read_text(encoding="utf-8"))
        except ValueError:
            pass
    apps = _bundles()
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(apps), encoding="utf-8")
    return apps


def _q(s: str) -> str:
    """A safe AppleScript string literal."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def osa(script: str, timeout: float = 15) -> str:
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        err = (r.stderr or "").strip()
        if "assistive" in err.lower() or "-1719" in err or "-25211" in err or "1002" in err:
            raise PermissionError(ACCESS_HELP)
        raise RuntimeError(err or "AppleScript failed")
    return r.stdout.strip()


class MacWindow:
    """What open_app returns on a Mac: the app's name (Mac apps are driven through the app, not window handles)."""

    def __init__(self, name: str):
        self.name = name

    def window_text(self) -> str:
        return self.name

    def set_focus(self) -> None:
        activate(self.name)


def activate(name: str) -> None:
    osa("tell application %s to activate" % _q(name))


def open_app(name: str, target: str | None = None, title_hint: str | None = None):
    """Open an app (optionally with a file or folder). Returns (window, seconds)."""
    from atlas import apps  # find_app is shared with Windows; on a Mac it reads this module's index
    t0 = time.perf_counter()
    app = apps.find_app(name)
    if app is None and not target:
        raise LookupError("no app called %r" % name)
    cmd = ["open"]
    if app is not None:
        cmd += ["-a", app.get("Path") or app["Name"]]
    if target:
        cmd.append(target)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "").strip() or "%s did not open" % name)
    return MacWindow(app["Name"] if app else Path(target).name), round(time.perf_counter() - t0, 2)


def running_apps() -> list[str]:
    try:
        out = osa('tell application "System Events" to get name of every application process whose background only is false')
    except Exception:
        return []
    return [x.strip() for x in out.split(",") if x.strip()]


def front_title() -> str:
    """Name of the app in front right now."""
    try:
        return osa('tell application "System Events" to get name of first application process whose frontmost is true')
    except Exception:
        return ""


def bring_to_front(hint: str, timeout: float = 8) -> bool:
    """Put the running app whose name contains `hint` in front. Websites and documents opened with `open` come to
    the front by themselves, so for a hint that is not an app name this only waits briefly and says yes."""
    h = hint.lower().strip()
    end = time.time() + timeout
    while time.time() < end:
        for name in running_apps():
            if h and (h in name.lower() or name.lower() in h) and name not in ("Yuna", "Python"):
                try:
                    activate(name)
                    return True
                except Exception:
                    return False
        time.sleep(0.5)
        if not any(h in a["Name"].lower() for a in app_index()):  # a page or a file, not an app
            return True
    return False


def close_ours() -> int:
    return 0  # Yuna does not close Mac apps


def read_text(win, max_lines: int = 80) -> str:
    return ""  # reading other apps' windows is Windows-only for now


def type_into(name: str, text: str, enter: bool = False, new_chat: bool = True) -> dict:
    """Open an app, (start a new chat if it is an AI app), paste `text` into it. Enter is pressed only if asked AND
    the app is an AI/search app (never mail/messaging). The paste goes through the clipboard (Cmd+V)."""
    from atlas import apps
    app = apps.find_app(name)
    if app is None:
        raise LookupError("no app called %r" % name)
    open_app(app["Name"])
    time.sleep(2.0)
    activate(app["Name"])
    time.sleep(0.5)
    key = (app["Name"] + " " + app.get("AppID", "")).lower()
    is_ai = any(k in key for k in apps.ENTER_OK)
    started_new = False
    try:
        if new_chat and is_ai:
            osa('tell application "System Events" to keystroke "n" using command down')
            started_new = True
            time.sleep(1.0)
        subprocess.run(["pbcopy"], input=text, text=True, timeout=10)
        osa('tell application "System Events" to keystroke "v" using command down')
        sent = False
        if enter and is_ai:
            time.sleep(0.3)
            osa('tell application "System Events" to key code 36')  # Return
            sent = True
    except PermissionError:
        raise
    except Exception as e:
        raise RuntimeError("I couldn't type into %s: %s" % (app["Name"], e))
    return {"app": app["Name"], "typed": True, "entered": sent, "new_chat": started_new}
