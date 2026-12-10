"""Which computer Yuna is running on, and the few things that differ between Windows and macOS (2026-12-10).

Everything else in Yuna is the same on both. Mac-only app control lives in atlas/macos.py.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

IS_MAC = sys.platform == "darwin"
IS_WIN = os.name == "nt"
NO_WINDOW = 0x08000000 if IS_WIN else 0  # CREATE_NO_WINDOW: Windows only (macOS refuses creationflags)
TASKBAR = "Dock" if IS_MAC else "taskbar"


def open_path(path: str | os.PathLike) -> None:
    """Open a file or folder the way a double-click would."""
    p = str(path)
    if IS_WIN:
        os.startfile(p)  # noqa: S606  (Windows only)
    elif IS_MAC:
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p])


def _mac_browsers() -> list[str]:
    home = Path.home()
    names = ("Google Chrome.app/Contents/MacOS/Google Chrome", "Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
             "Brave Browser.app/Contents/MacOS/Brave Browser", "Chromium.app/Contents/MacOS/Chromium")
    out = [str(base / n) for n in names for base in (Path("/Applications"), home / "Applications")]
    # Playwright's own Chromium (the Mac installer downloads it when no Chrome/Edge is installed)
    cache = home / "Library" / "Caches" / "ms-playwright"
    out += sorted(glob.glob(str(cache / "chromium-*" / "chrome-mac*" / "*.app" / "Contents" / "MacOS" / "*")), reverse=True)
    return out


def find_browser() -> str | None:
    """A Chromium-based browser (Edge on Windows; Chrome, Edge, Brave or Chromium on a Mac). It is used for the full
    Yuna window (app mode, no browser bars) and for the Yuna browser that Playwright attaches to."""
    if IS_MAC:
        cands = _mac_browsers()
    else:
        cands = [shutil.which("msedge"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]
    for p in cands:
        if p and Path(p).exists():
            return p
    return None
