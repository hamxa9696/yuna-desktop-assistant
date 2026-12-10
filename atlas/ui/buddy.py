"""The floating Atlas buddy: a frameless, see-through, always-on-top window in the bottom-right corner (pywebview +
WebView2). Click the buddy to talk, hover for the toolbar, open the full window from there.

See-through trick: pywebview leaves the form's grey (#F0F0F0) behind a transparent page on Windows, so we tell
Windows to treat exactly that colour as invisible (layered window + colour key). Invisible pixels are also
click-through, so the empty parts of the window never block what is underneath.

Clicks (2026-12-10): Windows decides click-through from the window's own background, not from the web page drawn on
top, so the WHOLE window was click-through and the owner's clicks did nothing. The page reports where its visible
parts are (set_hit) and we paint those spots in an almost identical grey (241,240,240) under the page: invisible,
but no longer the see-through colour, so they catch clicks.

macOS (2026-12-10): a borderless, see-through window works there as it is (Cocoa draws only the page's visible
pixels), so none of the colour-key or click-painting tricks are needed; screen size and mouse position come from
AppKit (pyobjc, installed with pywebview on a Mac).
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from pathlib import Path

IS_MAC = sys.platform == "darwin"

TITLE = "Yuna"
W, H = 400, 560


class Api:
    def __init__(self, url: str, on_full, on_quit):
        self._url, self._on_full, self._on_quit = url, on_full, on_quit
        self._window = None

    def cursor(self):
        if IS_MAC:
            cx, cy = _mac_cursor()
            return {"cx": cx, "cy": cy, "wx": self._window.x, "wy": self._window.y, "scale": 1.0}
        pt = ctypes.wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        x, y = self._window.x, self._window.y
        return {"cx": pt.x, "cy": pt.y, "wx": x, "wy": y, "scale": _scale()}

    def move_by(self, dx, dy):
        self._window.move(int(self._window.x + dx), int(self._window.y + dy))

    def set_hit(self, areas, inner_w):
        """Make the visible parts clickable (see the module note). areas: [[kind, x, y, w, h], ...] in page pixels."""
        if IS_MAC:
            return  # not needed on a Mac (see the module note)
        try:
            from System import Action
            form = self._window.native
            form.Invoke(Action(lambda: _paint_hit(form, areas, inner_w)))
        except Exception as e:
            print("set_hit failed:", e, flush=True)

    def open_full(self):
        self._on_full()

    def quit(self):
        self._on_quit()
        self._window.destroy()


def _mac_screen():
    from AppKit import NSScreen
    scr = NSScreen.mainScreen()
    return scr.frame(), scr.visibleFrame()


def _mac_cursor():
    """Mouse position in top-left screen points (AppKit counts from the bottom-left)."""
    from AppKit import NSEvent
    loc = NSEvent.mouseLocation()
    frame, _ = _mac_screen()
    return int(loc.x), int(frame.size.height - loc.y)


def _scale() -> float:
    if IS_MAC:
        return 1.0  # pywebview works in points on a Mac
    try:
        return ctypes.windll.shcore.GetScaleFactorForDevice(0) / 100.0
    except Exception:
        return 1.0


def _work_area():
    if IS_MAC:  # the screen minus the menu bar and the Dock, as left, top, right, bottom from the top-left
        frame, vis = _mac_screen()
        h = frame.size.height
        left, right = vis.origin.x, vis.origin.x + vis.size.width
        return int(left), int(h - (vis.origin.y + vis.size.height)), int(right), int(h - vis.origin.y)
    import ctypes.wintypes as wt
    r = wt.RECT()
    ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)  # SPI_GETWORKAREA (screen minus taskbar)
    return r.left, r.top, r.right, r.bottom


def _make_see_through(title: str) -> bool:
    u = ctypes.windll.user32
    for _ in range(50):
        h = u.FindWindowW(None, title)
        if h:
            u.SetWindowLongW(h, -20, u.GetWindowLongW(h, -20) | 0x80000)  # WS_EX_LAYERED
            # exact size and place in screen pixels (pywebview's own scaling made it too big / too high)
            # (this process is not DPI-aware: Windows scales it, so we work in its own units)
            left, top, right, bottom = _work_area()
            u.SetWindowPos(h, -1, right - W - 2, bottom - H, W, H, 0x10)  # HWND_TOPMOST, SWP_NOACTIVATE
            return bool(u.SetLayeredWindowAttributes(h, 0x00F0F0F0, 0, 1))  # LWA_COLORKEY
        time.sleep(0.1)
    return False


def _paint_hit(form, areas, inner_w) -> None:
    from System.Drawing import Bitmap, Color, Graphics, SolidBrush
    cs = form.ClientSize
    k = cs.Width / float(inner_w or cs.Width)
    bmp = Bitmap(cs.Width, cs.Height)
    g = Graphics.FromImage(bmp)
    g.Clear(Color.FromArgb(240, 240, 240))
    brush = SolidBrush(Color.FromArgb(241, 240, 240))
    for kind, x, y, w, h in areas:
        X, Y, Wd, Ht = int(x * k), int(y * k), max(1, int(w * k)), max(1, int(h * k))
        (g.FillEllipse if kind == "ellipse" else g.FillRectangle)(brush, X, Y, Wd, Ht)
    g.Dispose()
    old = form.BackgroundImage
    form.BackgroundImage = bmp
    if old is not None:
        old.Dispose()


def run(url: str, on_full, on_quit) -> None:
    """Show the buddy (blocks until it is closed)."""
    import webview
    if not IS_MAC:
        import ctypes.wintypes  # noqa: F401  (for POINT)
    left, top, right, bottom = _work_area()
    k = _scale()
    w, h = int(W * k), int(H * k)  # pywebview sizes and places in screen pixels
    x, y = right - w - 4, bottom - h
    api = Api(url, on_full, on_quit)
    win = webview.create_window(TITLE, url + "buddy", js_api=api, width=w, height=h, x=x, y=y, frameless=True,
                                on_top=True, transparent=True, easy_drag=False, resizable=False, background_color="#F0F0F0")
    api._window = win
    if IS_MAC:
        webview.start(private_mode=False, storage_path=None)
        return
    win.events.shown += lambda: threading.Thread(target=_make_see_through, args=(TITLE,), daemon=True).start()
    webview.start(private_mode=False, storage_path=None, icon=str(Path(__file__).with_name("yuna.ico")))
