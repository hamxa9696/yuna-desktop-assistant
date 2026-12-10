"""Read and send messages through the Atlas browser (atlas/browser.py), where the owner signed in themselves.

Rules: Atlas drafts; a message goes out ONLY when the owner clicks Send on the draft card in the Atlas window
(server /api/send with the id of a draft Atlas made). Posts (LinkedIn/Facebook/Instagram) are drafts only: the owner
publishes. Atlas never types passwords or codes.

Status 2026-12-10: Gmail and WhatsApp selectors are written from their public page structure but NOT yet tested on
the owner's accounts (not signed in yet). "test" is a dummy channel that only writes a file, for testing the card.
"""
from __future__ import annotations

import time
import urllib.parse
from pathlib import Path

from atlas import browser

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = ("gmail", "whatsapp", "linkedin", "test")
NOT_SIGNED = "Please sign in to %s in the Atlas browser first (say \"open sign in\"), then ask me again."


class NotSignedIn(RuntimeError):
    pass


def channel_of(text: str) -> str:
    t = text.lower()
    for c, words in (("whatsapp", ("whatsapp", "whats app")), ("linkedin", ("linkedin", "linked in")),
                     ("gmail", ("email", "e-mail", "mail", "gmail", "inbox"))):
        if any(w in t for w in words):
            return c
    return "gmail" if "@" in t else "whatsapp"


# ---------- reading ----------
def read_inbox(channel: str, n: int = 10) -> list[dict]:
    """Newest items as [{"from","subject","preview","unread"}], by code (no AI)."""
    with browser.session() as ctx:
        if channel == "gmail":
            pg = browser.tab(ctx, "gmail", wait_s=3)
            if "accounts.google" in pg.url or pg.locator("tr.zA").count() == 0 and "mail.google.com/mail" not in pg.url:
                raise NotSignedIn(NOT_SIGNED % "Gmail")
            pg.wait_for_selector("tr.zA", timeout=15000)
            rows = pg.locator("tr.zA")
            out = []
            for i in range(min(n, rows.count())):
                r = rows.nth(i)
                out.append({"from": r.locator(".yW span[email], .yW span").first.inner_text().strip(),
                            "subject": r.locator(".bog").first.inner_text().strip(),
                            "preview": r.locator(".y2").first.inner_text().strip(" -–\n"),
                            "unread": "zE" in (r.get_attribute("class") or "")})
            return out
        if channel == "whatsapp":
            pg = browser.tab(ctx, "whatsapp", wait_s=4)
            if pg.locator("#pane-side").count() == 0:
                raise NotSignedIn(NOT_SIGNED % "WhatsApp")
            rows = pg.locator('#pane-side [role="listitem"], #pane-side [role="row"]')
            out = []
            for i in range(min(n, rows.count())):
                lines = [x.strip() for x in rows.nth(i).inner_text().split("\n") if x.strip()]
                if lines:
                    unread = next((x for x in lines[1:] if x.isdigit()), "")
                    out.append({"from": lines[0], "subject": "", "preview": " ".join(l for l in lines[1:] if l != unread)[:140],
                                "unread": bool(unread)})
            return out
        raise RuntimeError("Reading %s isn't built yet." % channel)


def inbox_text(items: list[dict], channel: str) -> str:
    if not items:
        return "Nothing new in %s." % channel
    lines = ["%d. %s%s: %s%s" % (i + 1, "(new) " if it["unread"] else "", it["from"],
                                 (it["subject"] + " - ") if it["subject"] else "", it["preview"][:110])
             for i, it in enumerate(items)]
    return "\n".join(lines)


# ---------- sending (only called after the owner clicked Send on the card) ----------
def send(channel: str, to: str, body: str, subject: str = "") -> str:
    if channel == "test":  # dummy channel for tests: writes a file, sends nothing
        p = ROOT / "workspace" / "outbox_test.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write("%s | to=%s | subject=%s\n%s\n---\n" % (time.strftime("%H:%M:%S"), to, subject, body))
        return "test message written to %s" % p.name
    with browser.session() as ctx:
        if channel == "gmail":
            url = "https://mail.google.com/mail/u/0/?view=cm&fs=1&" + urllib.parse.urlencode({"to": to, "su": subject, "body": body})
            pg = browser.tab(ctx, "gmail", url=url)
            if "accounts.google" in pg.url:
                raise NotSignedIn(NOT_SIGNED % "Gmail")
            btn = pg.locator('div[role="button"][data-tooltip^="Send"], div[role="button"]:has-text("Send")').first
            btn.wait_for(timeout=15000)
            btn.click()
            pg.wait_for_selector('text=/Message sent|Sending/', timeout=15000)
            return "Email sent to %s." % to
        if channel == "whatsapp":
            pg = browser.tab(ctx, "whatsapp", wait_s=3)
            if pg.locator("#pane-side").count() == 0:
                raise NotSignedIn(NOT_SIGNED % "WhatsApp")
            search = pg.locator('#side [contenteditable="true"]').first
            search.click()
            search.fill(to)
            time.sleep(1.5)
            hit = pg.locator('#pane-side span[title]').filter(has_text=to).first
            if hit.count() == 0:
                raise RuntimeError("I couldn't find \"%s\" in your WhatsApp chats." % to)
            hit.click()
            box = pg.locator('footer [contenteditable="true"]').first
            box.wait_for(timeout=10000)
            box.click()
            for i, line in enumerate(body.split("\n")):
                if i:
                    pg.keyboard.press("Shift+Enter")
                pg.keyboard.insert_text(line)
            pg.keyboard.press("Enter")
            return "WhatsApp message sent to %s." % to
    raise RuntimeError("Sending on %s isn't built yet." % channel)
