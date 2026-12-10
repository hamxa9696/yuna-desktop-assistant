"""Deep web search (2026-12-10): search the web in the Atlas browser (a real Edge window, human pace), open the top
results, keep only the paragraphs that match the question (done by code, no AI), and hand those to the model for a
cited report.

Rules: search engines sometimes show a "are you a robot?" check. We never try to get past it: we stop, tell the owner,
and fall back to Wikipedia/OpenAlex (atlas.research), which are open APIs.
"""
from __future__ import annotations

import re
import time
import urllib.parse

SKIP_HOSTS = ("bing.com", "microsoft.com/en-us/bing", "go.microsoft.com", "youtube.com", "facebook.com", "instagram.com",
              "tiktok.com", "pinterest.", "x.com", "twitter.com", "linkedin.com")
CHECK_RE = re.compile(r"verify you are (a )?human|are you a robot|unusual traffic|captcha|one last step", re.I)
STOP = set("a an the of to in on for and or is are was were be what how why who when which does do did with about "
           "from by at as it this that these those can could should would vs versus best top latest".split())


class Blocked(RuntimeError):
    """The search page asked for a human check. We do not bypass it."""


def words(q: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in STOP and len(w) > 1]


def best_paragraphs(text: str, query: str, max_words: int = 220) -> str:
    """Keep the paragraphs that mention the question's words most (plain counting), in page order, up to max_words."""
    keys = words(query)
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if len(p.split()) >= 12]
    scored = []
    for i, p in enumerate(paras):
        low = p.lower()
        hits = sum(low.count(k) for k in keys)
        distinct = sum(1 for k in keys if k in low)
        if distinct:
            scored.append((distinct * 3 + min(hits, 8), i, p))
    keep, n = [], 0
    for _, i, p in sorted(scored, reverse=True):
        if n >= max_words:
            break
        keep.append((i, p))
        n += len(p.split())
    out = " ".join(p for _, p in sorted(keep))
    return " ".join(out.split()[:max_words])


def search(ctx, query: str, n: int = 8) -> list[dict]:
    """Result links from Bing in the Atlas browser."""
    pg = ctx.new_page()
    try:
        pg.goto("https://www.bing.com/search?q=" + urllib.parse.quote_plus(query) + "&setlang=en", wait_until="domcontentloaded")
        pg.wait_for_timeout(1500)
        if CHECK_RE.search(pg.inner_text("body")[:3000]):
            raise Blocked("Bing asked for a human check")
        items = pg.eval_on_selector_all("li.b_algo h2 a", "els => els.map(e => ({title: e.innerText, url: e.href}))")
    finally:
        pg.close()
    out, seen = [], set()
    for it in items:
        u = it.get("url", "")
        host = urllib.parse.urlparse(u).netloc
        if not u.startswith("http") or any(s in u for s in SKIP_HOSTS) or host in seen:
            continue
        seen.add(host)
        out.append({"title": it["title"].strip(), "url": u})
        if len(out) >= n:
            break
    return out


def read_page(ctx, url: str, query: str, timeout_s: float = 12) -> str:
    pg = ctx.new_page()
    try:
        pg.goto(url, wait_until="domcontentloaded", timeout=int(timeout_s * 1000))
        pg.wait_for_timeout(800)
        text = pg.evaluate("() => (document.querySelector('article, main, [role=main]') || document.body).innerText")
        return best_paragraphs(text or "", query)
    except Exception:
        return ""
    finally:
        pg.close()


def gather(query: str, pages: int = 5, status=lambda t: None) -> tuple[list[dict], str]:
    """Sources for a question: up to `pages` web pages + Wikipedia/OpenAlex. Returns (sources, note)."""
    from atlas import browser, research
    sources, note = [], ""
    try:
        with browser.session() as ctx:
            status("Searching the web for %s..." % query)
            hits = search(ctx, query)
            for h in hits:
                if len(sources) >= pages:
                    break
                status("Reading %s..." % urllib.parse.urlparse(h["url"]).netloc.replace("www.", ""))
                t = read_page(ctx, h["url"], query)
                if len(t.split()) >= 40:
                    sources.append({**h, "text": t})
                time.sleep(0.5)  # human pace
    except Blocked:
        note = "The search page asked for a human check, so I used open sources only. You can search once in the Atlas browser and ask again."
    except Exception as e:
        note = "Web search did not work this time (%s), so I used open sources only." % type(e).__name__
    try:
        sources += research.gather(query)[:2]
    except Exception:
        pass
    return sources, note


def report_prompt(question: str, sources: list[dict]) -> str:
    src = "\n\n".join("[%d] %s (%s)\n%s" % (i + 1, s["title"], s["url"], s["text"]) for i, s in enumerate(sources))
    return ("Question: %s\n\nSOURCES FROM THE WEB:\n%s\n\nWrite a clear report in plain text (no markdown symbols): a 2-line "
            "answer first, then 5-8 key findings, each ending with its source number like [2]. Use ONLY facts from the "
            "sources. Point out where sources disagree or look like adverts. End with one line: 'Worth checking next: ...'."
            % (question, src))
