"""Research from official open sources: Wikipedia API (background) + OpenAlex API (research papers with abstracts).
The model writes a short brief citing [1], [2]... Only the search words leave the laptop. (Plain web search engines
block programs with robot checks; Atlas does not try to get around those.)"""
from __future__ import annotations

import html
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser

UA = {"User-Agent": "AtlasLocalAssistant/0.1 (personal research tool)", "Accept": "application/json"}
WEB_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/130.0 Safari/537.36 Edg/130.0"}


def _json(url: str, timeout: float = 15):
    import json
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout))


def wikipedia(query: str, n: int = 2, chars: int = 900) -> list[dict]:
    """Official Wikipedia API: best-matching articles and their opening text."""
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": n, "format": "json"})
    hits = _json("https://en.wikipedia.org/w/api.php?" + q).get("query", {}).get("search", [])
    out = []
    for h in hits:
        q2 = urllib.parse.urlencode({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                     "titles": h["title"], "format": "json"})
        pages = _json("https://en.wikipedia.org/w/api.php?" + q2).get("query", {}).get("pages", {})
        text = " ".join(p.get("extract", "") for p in pages.values()).strip()
        if text:
            out.append({"title": h["title"] + " (Wikipedia)", "text": text[:chars],
                        "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(h["title"].replace(" ", "_"))})
    return out


def papers(query: str, n: int = 3, chars: int = 700) -> list[dict]:
    """Official OpenAlex API (free, open scholarly index): relevant papers with their abstracts."""
    q = urllib.parse.urlencode({"search": query, "per-page": 8, "filter": "has_abstract:true",
                                "select": "title,publication_year,doi,id,abstract_inverted_index,cited_by_count"})
    res = _json("https://api.openalex.org/works?" + q).get("results", [])
    out = []
    for w in res:
        inv = w.get("abstract_inverted_index") or {}
        words = sorted((pos, word) for word, poss in inv.items() for pos in poss)
        abstract = " ".join(word for _, word in words)
        if len(abstract) < 200 or not w.get("title"):
            continue
        out.append({"title": "%s (%s, cited %d)" % (w["title"], w.get("publication_year"), w.get("cited_by_count", 0)),
                    "url": w.get("doi") or w.get("id"), "text": abstract[:chars]})
        if len(out) >= n:
            break
    return out


class _Text(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg", "button"}

    def __init__(self):
        super().__init__()
        self.depth, self.parts = 0, []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        elif tag in ("p", "li", "h1", "h2", "h3", "br", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data)


def page_text(url: str, max_chars: int = 900) -> str:
    """The page's main sentences (paragraph-like lines of 60+ characters), cut to max_chars."""
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers=WEB_UA), timeout=10).read(600_000)
        p = _Text()
        p.feed(raw.decode("utf-8", "replace"))
    except Exception:
        return ""
    lines = [re.sub(r"\s+", " ", l).strip() for l in "".join(p.parts).split("\n")]
    good = [l for l in lines if len(l) >= 60 and not re.search(r"cookie|subscribe|sign up|log in|javascript", l, re.I)]
    out, n = [], 0
    for l in good:
        out.append(l)
        n += len(l)
        if n >= max_chars:
            break
    return " ".join(out)[:max_chars]


def gather(query: str, academic: bool | None = None) -> list[dict]:
    """Sources for a question: Wikipedia for background + OpenAlex papers (more papers if it sounds academic)."""
    if academic is None:
        academic = bool(re.search(r"\b(research|study|studies|paper|evidence|effect|impact|psycholog|clinical|trial)", query, re.I))
    sources = []
    try:
        sources += wikipedia(query, 1 if academic else 2)
    except Exception:
        pass
    try:
        sources += papers(query, 3 if academic else 1)
    except Exception:
        pass
    return sources


def brief_prompt(question: str, sources: list[dict]) -> str:
    src = "\n\n".join("[%d] %s (%s)\n%s" % (i + 1, s["title"], s["url"], s["text"]) for i, s in enumerate(sources))
    return ("Research question: %s\n\nSOURCES:\n%s\n\nWrite a short research brief in plain text (no markdown symbols): "
            "one line summary, then 4-6 key points, each ending with the source number like [1]. Use ONLY facts from the "
            "sources; if they disagree or are thin, say so. End with one line: 'Worth checking next: ...'." % (question, src))
