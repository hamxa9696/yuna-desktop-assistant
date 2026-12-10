"""The Atlas browser: a normal Microsoft Edge window with its own profile (workspace/atlas_browser) where the owner
signs in to Gmail, WhatsApp, LinkedIn, Facebook and Instagram themselves, once. Atlas then reads those pages with
code (fast, no AI needed to list things) and drafts messages; it sends only after the owner clicks Send in Atlas.

Edge is started with a local-only control port (127.0.0.1:9333); Playwright attaches to it. Atlas never types
passwords or codes, and never posts on the owner's behalf (it drafts; the owner publishes).
"""
from __future__ import annotations

import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / "workspace" / "atlas_browser"
PORT = 9333
SITES = {"gmail": "https://mail.google.com/mail/u/0/#inbox", "whatsapp": "https://web.whatsapp.com/",
         "linkedin": "https://www.linkedin.com/feed/", "facebook": "https://www.facebook.com/",
         "instagram": "https://www.instagram.com/"}


def _up() -> bool:
    try:
        urllib.request.urlopen("http://127.0.0.1:%d/json/version" % PORT, timeout=1).read()
        return True
    except Exception:
        return False


def ensure(first_url: str = "about:blank") -> None:
    """Start the Atlas browser if it isn't running."""
    if _up():
        return
    from atlas.ui.server import find_edge
    edge = find_edge()
    if not edge:
        raise RuntimeError("No Chromium browser was found (Microsoft Edge on Windows; Chrome or Edge on a Mac)")
    PROFILE.mkdir(parents=True, exist_ok=True)
    subprocess.Popen([edge, "--user-data-dir=" + str(PROFILE), "--remote-debugging-port=%d" % PORT,
                      "--remote-debugging-address=127.0.0.1", "--no-first-run", "--no-default-browser-check",
                      "--window-size=1280,900", first_url])
    for _ in range(60):
        if _up():
            return
        time.sleep(0.3)
    raise RuntimeError("the Atlas browser did not start")


@contextmanager
def session():
    """(playwright, browser context) attached to the running Atlas browser."""
    from playwright.sync_api import sync_playwright
    ensure()
    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp("http://127.0.0.1:%d" % PORT)
        try:
            yield b.contexts[0]
        finally:
            pass  # leave the owner's browser open


def tab(ctx, site: str, url: str | None = None, wait_s: float = 0):
    """Reuse the tab already showing this site, else open one. Returns the page."""
    host = (url or SITES[site]).split("/")[2]
    for pg in ctx.pages:
        if host in pg.url:
            if url and pg.url != url:
                pg.goto(url)
            return pg
    pg = ctx.new_page()
    pg.goto(url or SITES[site], wait_until="domcontentloaded")
    if wait_s:
        time.sleep(wait_s)
    return pg


def open_for_signin(sites=("gmail", "whatsapp", "linkedin", "facebook", "instagram")) -> None:
    """Open each site in the Atlas browser so the owner can sign in once."""
    ensure()
    with session() as ctx:
        for s in sites:
            tab(ctx, s)
        ctx.pages[-1].bring_to_front()


def signed_in() -> dict:
    """Which sites look signed in (a quick look at each open tab's address / page)."""
    out = {}
    with session() as ctx:
        for s, url in SITES.items():
            host = url.split("/")[2]
            pg = next((p for p in ctx.pages if host in p.url), None)
            if pg is None:
                out[s] = None
                continue
            u = pg.url
            if s == "gmail":
                out[s] = "mail.google.com/mail" in u and "accounts.google" not in u
            elif s == "whatsapp":
                out[s] = pg.locator("#pane-side").count() > 0
            elif s == "linkedin":
                out[s] = "/feed" in u or "/messaging" in u
            elif s == "facebook":
                out[s] = pg.locator('[aria-label="Facebook"], [role="navigation"]').count() > 0 and "login" not in u
            elif s == "instagram":
                out[s] = "accounts/login" not in u and pg.locator('svg[aria-label="Home"]').count() > 0
    return out
