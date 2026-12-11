"""The Atlas assistant: one request in, events out (for the app window).

Code decides the intent first (instant); the model only writes and summarises.
  open    "open notepad", "launch calculator", "open youtube", "open my downloads"
  write   "write a linkedin post about ...", "draft an email to ...", "open notepad and write a poem about rain"
  research "research ...", "find studies on ...", "look up ..."
  calc    "what is 12% of 2400", "15*34"
  chat    anything else (short helpful answer)
Events: {"type": "status"|"token"|"say"|"done"|"error", ...}. Never sends, posts, buys or deletes.
"""
from __future__ import annotations

import ast
import operator
import os
import re
import time
import webbrowser
from pathlib import Path

from atlas import agent, hostos, research, services

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "workspace" / "writing"
SITES = {"youtube": "https://www.youtube.com", "gmail": "https://mail.google.com", "google": "https://www.google.com",
         "linkedin": "https://www.linkedin.com", "facebook": "https://www.facebook.com", "github": "https://github.com",
         "whatsapp": "https://web.whatsapp.com", "chatgpt": "https://chatgpt.com", "claude": "https://claude.ai",
         "instagram": "https://www.instagram.com", "x": "https://x.com", "twitter": "https://x.com",
         "google drive": "https://drive.google.com", "drive": "https://drive.google.com", "maps": "https://maps.google.com",
         "wikipedia": "https://www.wikipedia.org", "canva": "https://www.canva.com", "netflix": "https://www.netflix.com",
         "google flights": "https://www.google.com/travel/flights", "flights": "https://www.google.com/travel/flights",
         "google maps": "https://maps.google.com", "calendar": "https://calendar.google.com", "google calendar": "https://calendar.google.com",
         "outlook": "https://outlook.live.com", "google docs": "https://docs.google.com", "docs": "https://docs.google.com",
         "google sheets": "https://sheets.google.com", "sheets": "https://sheets.google.com", "translate": "https://translate.google.com",
         "google translate": "https://translate.google.com", "amazon": "https://www.amazon.com", "daraz": "https://www.daraz.pk",
         "reddit": "https://www.reddit.com", "spotify": "https://open.spotify.com", "booking": "https://www.booking.com",
         "news": "https://news.google.com", "google news": "https://news.google.com", "weather": "https://www.bing.com/search?q=weather",
         "teams": "https://teams.microsoft.com", "zoom": "https://zoom.us", "notion": "https://www.notion.so", "figma": "https://www.figma.com",
         "medium": "https://medium.com", "quora": "https://www.quora.com", "pinterest": "https://www.pinterest.com", "tiktok": "https://www.tiktok.com"}
FOLDERS = {"downloads": "Downloads", "documents": "Documents", "desktop": "Desktop", "pictures": "Pictures",
           "music": "Music", "videos": "Videos"}

OPEN_RE = re.compile(r"^(?:please\s+|can you\s+|could you\s+|hey (?:atlas|yuna),?\s+|(?:atlas|yuna),?\s+)*(?:open|launch|start|run|show me|go to)\s+(?:up\s+)?(?:the\s+|my\s+)?(.+?)[.!?]*$", re.I)
WRITE_RE = re.compile(r"\b(write|draft|compose|create|make)\b.*\b(post|email|e-mail|letter|essay|poem|story|caption|"
                      r"article|blog|message|reply|summary|bio|description|script|proposal|report|tweet|speech|ad|copy|"
                      r"note|notes|outline|paragraphs?|sentences?|lines?|haiku|limerick|verse|thank you note|wish|wishes|greeting|toast|tagline|headline|title|list|cover letter|hypothesis|song|lyrics|rap|joke|quote|slogan)\b", re.I)
RESEARCH_RE = re.compile(r"^(?:please\s+|can you\s+)?(?:(?:do\s+(?:an?\s+)?)?(?:deep|extensive|full|internet|web|online)\s+(?:search|research)|"
                         r"search (?:the\s+)?(?:internet|web|online)(?:\s+for)?|research|look up|find (?:out|studies|research|papers|evidence)|"
                         r"search (?:for)?|what does (?:the )?research say)\b\s*(?:about|on|into|for)?\s*(.+)$", re.I)
CALC_RE = re.compile(r"^(?:what(?:'s| is)\s+)?([\d\s.,+\-*/x×÷()%^]+(?:\s*of\s*[\d.,]+)?)\s*[=?]*$", re.I)
NOTEPAD_IN_RE = re.compile(r"\s*\b(?:in|into|on|to)\s+(?:a\s+|the\s+)?notepad\b", re.I)
# follow-ups about the last thing Atlas wrote ("put it in notepad", "make it shorter", "copy it")
IT = r"(?:it|this|that|these|them|the (?:post|email|text|essay|poem|story|brief|research|answer|summary|letter|message|writing|content|reply))"
PUT_RE = re.compile(r"\b(?:put|paste|save|open|write|type|copy|place|add|send)\b.*\b" + IT + r"\b.*\b(?:notepad|a file|file|text file)\b"
                    r"|^(?:please\s+)?save (?:it|this|that)\b", re.I)
COPY_RE = re.compile(r"^(?:please\s+|can you\s+)?copy " + IT + r"\b(?!.*notepad)", re.I)
EDIT_RE = re.compile(r"^(?:please\s+|can you\s+|could you\s+|now\s+|ok(?:ay)?,?\s+)*(?:make (?:it|this|that)|rewrite|rephrase|"
                     r"shorten|expand|translate|fix|improve|polish|change|simplify|summari[sz]e (?:it|this|that)|turn (?:it|this|that)|"
                     r"add|remove|use)\b", re.I)
PLAY_RE = re.compile(r"^(?:please\s+|can you\s+|could you\s+|hey (?:atlas|yuna),?\s+|(?:atlas|yuna),?\s+)*(?:play|put on|open|find|search(?: for)?|show me)\s+"
                     r"(?:me\s+)?(?:the\s+|a\s+)?(?:song\s+|video\s+|music\s+|track\s+)?(.+?)\s+(?:on|in|from|at)\s+you\s?tube\b.*$"
                     r"|^(?:please\s+|can you\s+|could you\s+|(?:atlas|yuna),?\s+)*(?:open|go to)\s+you\s?tube\s+and\s+(?:search(?: for)?|play|find|look for)\s+(.+?)[.!?]*$"
                     r"|^(?:please\s+|can you\s+|could you\s+|(?:atlas|yuna),?\s+)*play\s+(?:me\s+)?(?:the\s+)?(?:song\s+)?(.+?)[.!?]*$", re.I)
# any other way of asking for music ("I want to listen to X", "put on some X", "open YouTube, play X", "I'd like to hear X")
MUSIC_RE = re.compile(r"\b(?:play|listen to|put on|hear|you\s?tube)\b", re.I)
QUESTION_RE = re.compile(r"^(?:what|why|how|who|whom|when|where|which|is|are|was|were|do|does|did|tell me|explain)\b", re.I)
MUSIC_FILLER = re.compile(r"^(?:(?:hey\s+)?(?:atlas|yuna),?|please|can you|could you|would you|will you|i want to|i wanna|i would like to|i'd like to|"
                          r"let's|lets|let me|now|ok(?:ay)?,?|just|go to|open|launch|start|you\s?tube(?: and| then|,)?|and|then|"
                          r"play|listen to|hear|put on|search(?: for)?|find|me|some|a few|a|the|please)\s+", re.I)
MUSIC_TAIL = re.compile(r"\s+(?:on|in|from|at|using)\s+(?:you\s?tube|my browser|the browser|chrome|edge)\b.*$|\s+for me\b.*$|\s+please\b.*$", re.I)


def music_query(t: str) -> str:
    q = t.strip().strip(".!?")
    while True:
        q2 = MUSIC_FILLER.sub("", q, count=1).strip(" ,")
        if q2 == q:
            break
        q = q2
    return MUSIC_TAIL.sub("", q).strip(" .!?,\"'")


WHERE_RE = re.compile(r"\s+(?:on|in|using|with)\s+(?:my\s+|the\s+)?(?:browser|chrome|edge|computer|laptop|pc)\b.*$|\s+for me\b.*$", re.I)
SPLIT_RE = re.compile(r"\s+and\s+(?=(?:then\s+)?(?:write|draft|type|compose))", re.I)

SYSTEM = ("You are Yuna, a friendly, cheerful female, capable assistant running privately on the owner's laptop (built on Qwen). "
          "Be warm and concise. Plain text only: no markdown symbols like #, ** or bullet asterisks; use simple "
          "numbered lines if a list helps.")
CHAT_RULE = (" In this chat you cannot open apps, save files, click, send or post anything, so never say you did. If the "
             "owner wants an action, tell them what to say, for example \"open Notepad\" or \"put it in Notepad\".")


def route(text: str, last: str = "") -> tuple[str, dict]:
    t = text.strip()
    from atlas import weather as _w
    if _w.WEATHER_RE.search(t) and len(t.split()) <= 14 and not WRITE_RE.search(t):
        return "weather", {"city": _w.city_in(t)}
    if last:
        if PUT_RE.search(t):
            return "put", {}
        if COPY_RE.match(t):
            return "copy", {}
        if EDIT_RE.match(t) and not OPEN_RE.match(t):
            return "edit", {"ask": t}
    m = PLAY_RE.match(t)
    if m and not WRITE_RE.search(t):
        q = (m.group(1) or m.group(2) or m.group(3) or "").strip(" .!?\"'")
        if q and q.lower() not in ("youtube", "it", "this", "that"):
            return "play", {"query": q}
    if MUSIC_RE.search(t) and not WRITE_RE.search(t) and not RESEARCH_RE.match(t) and not QUESTION_RE.match(t):
        q = music_query(t)
        if q and q.lower() not in ("youtube", "it", "this", "that", "music", "songs", "a song", "please", ""):
            return "play", {"query": q}
        if re.search(r"you\s?tube", t, re.I):
            return "open", {"target": "youtube"}
    if WRITE_RE.search(t) and NOTEPAD_IN_RE.search(t):
        return "open_write", {"app": "notepad", "ask": NOTEPAD_IN_RE.sub("", t).strip()}
    parts = SPLIT_RE.split(t, maxsplit=1)
    if len(parts) == 2 and OPEN_RE.match(parts[0]):
        return "open_write", {"app": OPEN_RE.match(parts[0]).group(1), "ask": parts[1]}
    m = RESEARCH_RE.match(t)
    if m:
        return "research", {"topic": m.group(1).strip(" ?.")}
    if WRITE_RE.search(t):
        return "write", {"ask": t}
    m = OPEN_RE.match(t)
    if m:
        return "open", {"target": m.group(1).strip()}
    m = CALC_RE.match(t)
    if m and re.search(r"\d", m.group(1)) and re.search(r"[+\-*/x×÷%^]|of", m.group(1)):
        return "calc", {"expr": m.group(1)}
    return "chat", {"ask": t}


# ---------- tools ----------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}


def calc(expr: str) -> str:
    e = expr.lower().replace(",", "").replace("×", "*").replace("x", "*").replace("÷", "/").replace("^", "**")
    m = re.match(r"^\s*([\d.]+)\s*%\s*of\s*([\d.]+)\s*$", e)
    if m:
        e = "%s/100*%s" % m.groups()

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("not arithmetic")
    v = ev(ast.parse(e, mode="eval"))
    return ("{:,.4f}".format(v).rstrip("0").rstrip(".")) if isinstance(v, float) else "{:,}".format(v)


def open_target(target: str) -> str:
    """Open an app, website or folder. Returns what was opened (plain words)."""
    from atlas import apps
    t = WHERE_RE.sub("", target.strip().strip(".!?")).lower().strip()
    t = re.sub(r"\s+(?:desktop\s+)?(app|application|website|site|web site|folder|please|program)$", "", t)
    t = re.sub(r"^(?:the|my)\s+", "", t)
    squeezed = t.replace(" ", "").replace("-", "")
    if squeezed in SITES:  # "linked in" -> linkedin, "you tube" -> youtube
        t = squeezed
    if t in FOLDERS:
        p = Path.home() / FOLDERS[t]
        hostos.open_path(p)
        apps.bring_to_front(FOLDERS[t])
        return "your %s folder" % FOLDERS[t]
    in_browser = bool(re.search(r"\b(?:browser|website|site|web|online|chrome|edge)\b", target, re.I))
    desktop = bool(re.search(r"\b(?:app|application|desktop|program)\b", target, re.I))
    if not in_browser:  # an installed app wins over the website ("ChatGPT desktop app" -> the app)
        app = apps.find_app(t) or (apps.find_app(re.sub(r"\s+(?:desktop|app|application|program)\b.*$", "", t)) if desktop else None)
        if app:
            apps.open_app(app["Name"])
            if not apps.bring_to_front(app["Name"], 4):
                return app["Name"] + " (it opened behind; check the %s)" % hostos.TASKBAR
            return app["Name"]
    if t in SITES:
        webbrowser.open(SITES[t])
        name = {"x": "X", "twitter": "X", "drive": "Drive", "google drive": "Drive"}.get(t, t.title())
        apps.bring_to_front(name.split()[0], 10)
        return t.title() + " in your browser"
    if re.match(r"^(https?://)?[\w-]+(\.[\w-]+)+(/\S*)?$", t):
        webbrowser.open(t if t.startswith("http") else "https://" + t)
        return t
    app = apps.find_app(t)
    if app:
        apps.open_app(app["Name"])
        if not apps.bring_to_front(app["Name"], 4):
            return app["Name"] + " (it opened behind; check the %s)" % hostos.TASKBAR
        return app["Name"]
    raise LookupError("I couldn't find an app or site called \"%s\"." % target)


def youtube(query: str) -> tuple[str, str]:
    """Open a song/video on YouTube in the owner's browser: the top search result if we can read it, else the results
    page. One normal page request, the same one a browser makes (no login, no bypassing)."""
    import urllib.parse
    import urllib.request
    results = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(query)
    url, how = results, "the YouTube results for"
    try:
        req = urllib.request.Request(results, headers={**research.WEB_UA, "Accept-Language": "en-US,en;q=0.9"})
        html = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", "replace")
        m = re.search(r'"videoRenderer":\{"videoId":"([\w-]{11})"', html) or re.search(r'"videoId":"([\w-]{11})"', html)
        if m:
            url, how = "https://www.youtube.com/watch?v=" + m.group(1), "the top YouTube result for"
    except Exception:
        pass
    webbrowser.open(url)
    from atlas import apps
    apps.bring_to_front("YouTube", 10)
    return url, how


def messy(q: str) -> bool:
    """A search that still reads like a sentence (e.g. misheard speech) rather than a song/artist name."""
    return len(q.split()) > 6 or bool(re.search(r"[,.;]|\b(?:i|you|me|my|need|want|do|thank|thanks)\b", q, re.I))


def music_search_words(request: str) -> str:
    """Ask the model for the YouTube search words in a messy request ('' if there is no song/artist in it)."""
    import json
    if not services.start_brain():
        return ""
    msgs = [{"role": "system", "content": "You turn a spoken music request into YouTube search words. The request came "
             "from speech recognition and may have misheard words. Reply with JSON only: {\"search\": \"...\"}. Use the "
             "song and/or artist name, fixing obvious mishearings of well-known names. If no song or artist is named, use \"\"."},
            {"role": "user", "content": request}]
    out = "".join(services.stream_chat(msgs, 40, 0.1))
    m = re.search(r"\{.*\}", out, re.S)
    try:
        return (json.loads(m.group(0)).get("search") or "").strip() if m else ""
    except ValueError:
        return ""


def video_title(url: str) -> str:
    """The video's title and channel, from YouTube's official oEmbed endpoint ('' if unknown)."""
    import json
    import urllib.parse
    import urllib.request
    if "watch?v=" not in url:
        return ""
    try:
        d = json.load(urllib.request.urlopen("https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(url, safe=""), timeout=5))
        return "%s, by %s" % (d.get("title", ""), d.get("author_name", ""))
    except Exception:
        return ""


def put_in_notepad(text: str, title: str = "atlas") -> str:
    """Save the text to workspace/writing/<title>.txt and open it in Notepad (code, no AI)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "atlas"
    p = OUT_DIR / ("%s_%s.txt" % (name, time.strftime("%Y%m%d_%H%M%S")))
    p.write_text(text, encoding="utf-8")
    import subprocess
    from atlas import apps
    if hostos.IS_MAC:  # TextEdit is the Mac's Notepad; `open -e` shows the file in it and brings it to the front
        if subprocess.run(["open", "-e", str(p)], timeout=30).returncode != 0:
            raise RuntimeError("I saved it as %s, but TextEdit didn't open. It's in your writing folder." % p.name)
        return str(p)
    try:
        apps.open_app("notepad", str(p))
    except Exception:
        pass
    # check it is really on screen (2026-12-10: once the file never showed up in an already-open Notepad)
    if not apps.bring_to_front(p.name[:30], 6):
        subprocess.Popen(["notepad.exe", str(p)])
        if not apps.bring_to_front(p.name[:30], 8):
            raise RuntimeError("I saved it as %s, but Notepad didn't show it. It's in your writing folder." % p.name)
    return str(p)


def short_title(text: str) -> str:
    first = text.strip().splitlines()[0] if text.strip() else "writing"
    return first[:60]


# ---------- drafts waiting for the owner's Send click ----------
DRAFTS: dict[str, dict] = {}


def new_draft(channel: str, to: str, subject: str, body: str) -> str:
    import uuid
    did = uuid.uuid4().hex[:12]
    DRAFTS[did] = {"channel": channel, "to": to, "subject": subject, "body": body, "made": time.time()}
    return did


def send_draft(did: str, to: str, subject: str, body: str) -> str:
    """Called only from the Send button on a draft card (the owner's click). The owner may have edited the text."""
    from atlas import messaging
    d = DRAFTS.pop(did, None)
    if d is None:
        raise RuntimeError("That draft has expired or was already sent.")
    try:
        return messaging.send(d["channel"], to or d["to"], body or d["body"], subject)
    except Exception:
        DRAFTS[did] = d  # keep it so the owner can try again
        raise


# ---------- the request runner ----------
NOTEPAD_WORD = re.compile(r"\b(?:notepad|note pad|file|save)\b", re.I)
INFO_RE = re.compile(r"\b(facts?|tell me|explain|what|who|why|how|when|where|which|list|summar|ideas?|tips?|examples?|"
                     r"meaning|define|definition|history of|information|info)\b", re.I)
FAST = ("weather", "open", "play", "put", "copy", "calc", "write", "open_write", "research", "edit")


def fast_steps(kind: str, a: dict, text: str) -> list[dict] | None:
    """Clear commands go straight to steps with no AI planning (instant). None = let the planner think."""
    if kind == "weather":
        return [{"do": "weather", "arg": a.get("city") or "", "to": ""}]
    if kind == "open":
        return [{"do": "open", "arg": a["target"], "to": ""}]
    if kind == "play":
        return None if messy(a["query"]) else [{"do": "play", "arg": a["query"], "to": ""}]
    if kind == "put":
        return [{"do": "notepad", "arg": "", "to": ""}]
    if kind == "copy":
        return [{"do": "copy", "arg": "", "to": ""}]
    if kind == "calc":
        return [{"do": "calc", "arg": a["expr"], "to": ""}]
    if kind == "write":
        return [{"do": "write", "arg": a["ask"], "to": "screen"}]
    if kind == "open_write":
        return [{"do": "write", "arg": a["ask"], "to": "notepad" if "notepad" in a["app"].lower() else "screen"}]
    if kind == "research":
        return [{"do": "research", "arg": a["topic"], "to": ""}]
    if kind == "edit":
        return [{"do": "edit", "arg": text, "to": ""}]
    return None


def _stream(emit, msgs, max_tokens, temp, style=None) -> str:
    if not services.start_brain():
        raise RuntimeError("the writing engine did not start")
    full = []
    for piece in services.stream_chat(msgs, max_tokens, temp, style=style):
        full.append(piece)
        emit({"type": "token", "text": piece})
    return "".join(full).strip()


def run_step(step: dict, ctx: dict) -> str:
    """Do one step. Returns a short result for the planner; raises if it failed."""
    emit, do, arg, to = ctx["emit"], step["do"], (step.get("arg") or "").strip(), step.get("to") or ""
    if do == "open":
        emit({"type": "status", "mood": "busy", "text": "Opening %s..." % arg})
        try:
            what = open_target(arg)
        except LookupError:  # not an installed app or a known site: find it on the web instead of stopping
            import urllib.parse
            name = WHERE_RE.sub("", arg).strip()
            webbrowser.open("https://www.bing.com/search?q=" + urllib.parse.quote_plus(name))
            from atlas import apps
            apps.bring_to_front("Bing", 8)
            emit({"type": "say", "text": "I don't have \"%s\" on this laptop, so I searched the web for it. It's in your browser." % name})
            return "not installed; showed web results for " + name
        emit({"type": "say", "text": "Opened %s." % what})
        return "opened " + what
    if do == "play":
        q = arg
        emit({"type": "status", "mood": "busy", "text": "Finding %s on YouTube..." % q})
        url, how = youtube(q)
        title = video_title(url)
        emit({"type": "say", "text": ("Playing the top YouTube result for \"%s\": %s." % (q, title)) if title
              else "Opened %s \"%s\"." % (how, q)})
        return "playing " + (title or q)
    if do == "search":
        import urllib.parse
        webbrowser.open("https://www.bing.com/search?q=" + urllib.parse.quote_plus(arg))
        from atlas import apps
        apps.bring_to_front("Bing", 8)
        asked = ctx.get("text", "") or arg
        if not INFO_RE.search(asked):
            emit({"type": "say", "text": "Here are web results for \"%s\" in your browser." % arg})
            return "showed web results"
        # the owner wants to KNOW something: answer in the chat too, not only open the browser (owner, 2026-12-10)
        emit({"type": "status", "mood": "think", "text": "Web results are open in your browser. Writing the answer here..."})
        out = _stream(emit, [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": asked + "\n\nAnswer clearly in plain text (no markdown symbols). "
                              "If you are not sure of a fact, say so."}], 700, 0.4)
        ctx["last"] = out
        emit({"type": "done", "kind": "answer", "text": out, "words": len(out.split()),
              "say": "Here you go. The web results are open in your browser too."})
        return "answered in chat and showed web results"
    if do == "weather":
        from atlas import weather
        city = arg or weather.settings().get("home_city")
        if not city:
            emit({"type": "say", "kind": "ask", "text": "Which city are you in? Say, for example, 'weather in Karachi', and I'll remember it."})
            return "asked for the city"
        if arg and not weather.settings().get("home_city"):
            weather.save_setting("home_city", arg)
        emit({"type": "status", "mood": "busy", "text": "Checking the weather in %s..." % city})
        out = weather.report(city)
        import urllib.parse
        webbrowser.open("https://www.bing.com/search?q=" + urllib.parse.quote_plus("weather " + city))
        ctx["last"] = out
        emit({"type": "done", "kind": "weather", "text": out + "\n(Open-Meteo; the full forecast is open in your browser.)",
              "say": out.split("\n")[0].replace("°C", " degrees").replace("km/h", "kilometres an hour")})
        return "weather shown"
    if do == "calc":
        v = calc(arg)
        emit({"type": "say", "text": "%s = %s" % (arg, v)})
        return v
    if do in ("notepad", "copy"):
        if not ctx["last"]:
            raise RuntimeError("there is no text yet to %s" % ("put in Notepad" if do == "notepad" else "copy"))
        if do == "notepad":
            path = put_in_notepad(ctx["last"], short_title(ctx["last"]))
            emit({"type": "say", "text": "Done, it's open in Notepad (saved as %s)." % Path(path).name})
            return "in notepad"
        emit({"type": "clipboard", "text": ctx["last"]})
        emit({"type": "say", "text": "Copied. Paste it anywhere with Ctrl+V."})
        return "copied"
    if do in ("write", "edit"):
        if do == "edit" and not ctx["last"]:
            raise RuntimeError("there is no earlier text to change")
        emit({"type": "ack", "text": "On it!" if do == "edit" else "Sure, writing that now."})
        emit({"type": "status", "mood": "think", "text": "Rewriting..." if do == "edit" else "Writing..."})
        user = ("The owner asks you to write this: %s\nWrite it as the owner, ready to use. Reply with only the text." % arg) if do == "write" else ("Here is a text:\n\n%s\n\nChange it like this: %s\nReply with only the new text."
                                         % (ctx["last"][:6000], arg))
        from atlas import style
        look = {"logit_bias": style.word_penalties()}            # fewer stock words ("thrilled", "journey"...)
        if do == "write" and style.wants_contrast(arg):
            look["contrastive"] = {"beta": 0.5, "alpha": 0.1}    # posts/stories: more specific wording
        out = _stream(emit, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], 2200, 0.7, look)
        ctx["last"] = out
        extra = {}
        names = style.new_names(out, arg) if do == "write" else []
        if names:
            extra["check"] = "Check these names - you didn't give them to me: " + ", ".join(names[:5]) + "."
        if to == "notepad":
            extra["saved"] = put_in_notepad(out, short_title(out))
        emit({"type": "done", "kind": "writing", "text": out, "words": len(out.split()), **extra,
              "say": "All done! %d words%s. Have a look." % (len(out.split()), ", and it's open in Notepad" if extra.get("saved") else "")
              + (" " + extra["check"] if extra.get("check") else "")})
        return "wrote %d words%s" % (len(out.split()), " (in Notepad)" if extra.get("saved") else "")
    if do == "research":
        emit({"type": "ack", "text": "Okay, let me look into that."})
        emit({"type": "status", "mood": "busy", "text": "Looking for sources on %s..." % arg})
        from atlas import deepsearch
        sources, note = deepsearch.gather(arg, status=lambda x: emit({"type": "status", "mood": "busy", "text": x}))
        if not sources:
            raise RuntimeError("no sources found for %r" % arg)
        if note:
            emit({"type": "status", "mood": "think", "text": note})
        emit({"type": "sources", "items": [{"title": x["title"], "url": x["url"]} for x in sources]})
        emit({"type": "status", "mood": "think", "text": "Reading %d sources and writing a brief..." % len(sources)})
        out = _stream(emit, [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": deepsearch.report_prompt(arg, sources)}], 1100, 0.3)
        ctx["last"] = out
        emit({"type": "done", "kind": "research", "text": out, "words": len(out.split()),
              "say": "Here's what I found, from %d sources." % len(sources)})
        return "research brief written"
    if do == "type":
        from atlas import apps
        app, _, words = arg.partition(":")
        if not words.strip():
            raise RuntimeError("no app or text given to type")
        emit({"type": "status", "mood": "busy", "text": "Typing into %s..." % app.strip()})
        r = apps.type_into(app.strip(), words.strip(), enter=(to == "enter"))
        emit({"type": "say", "text": "In %s I %s:\n%s" % (r["app"], "asked" if r["entered"] else
              "typed this (press Enter there when you're ready)", words.strip())})
        return "typed into %s%s" % (r["app"], " and pressed Enter" if r["entered"] else "")
    if do == "message":
        from atlas import messaging
        parts = [x.strip() for x in arg.split("|")]
        if len(parts) < 3:
            parts = [messaging.channel_of(ctx.get("text", "") + " " + arg), "", arg]
        channel, to, what = parts[0].lower(), parts[1], " | ".join(parts[2:])
        channel = channel if channel in messaging.CHANNELS else messaging.channel_of(channel + " " + ctx.get("text", ""))
        if not to:
            emit({"type": "say", "kind": "ask", "text": "Who should I send it to?"})
            return "asked who"
        emit({"type": "ack", "text": "Sure, drafting it now."})
        emit({"type": "status", "mood": "think", "text": "Drafting your %s message..." % channel})
        kind = "email (first line: Subject: ...)" if channel == "gmail" else "chat message (short, natural, no subject)"
        body = _stream(emit, [{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": "Write this %s as the owner, to %s: %s\nReply with only the message." % (kind, to, what)}],
                       700, 0.6)
        subject = ""
        m = re.match(r"\s*subject:\s*(.+)\n+", body, re.I)
        if m:
            subject, body = m.group(1).strip(), body[m.end():].strip()
        ctx["last"] = body
        did = new_draft(channel, to, subject, body)
        emit({"type": "confirm", "id": did, "channel": channel, "to": to, "subject": subject, "body": body,
              "note": "Here's the draft. Change anything you like, then press Send. Nothing is sent until you do."})
        return "draft ready for the owner to send"
    if do == "inbox":
        from atlas import messaging
        channel = arg.lower().strip() if arg.lower().strip() in messaging.CHANNELS else messaging.channel_of(arg + " " + ctx.get("text", ""))
        emit({"type": "status", "mood": "busy", "text": "Reading your %s..." % channel})
        try:
            items = messaging.read_inbox(channel)
        except messaging.NotSignedIn as e:
            emit({"type": "say", "text": str(e)})
            return "not signed in"
        text = messaging.inbox_text(items, channel)
        ctx["last"] = text
        emit({"type": "done", "kind": "writing", "text": text, "words": len(items),
              "say": "You have %d new in %s." % (sum(1 for i in items if i["unread"]), channel)})
        return "read %d items" % len(items)
    if do == "signin":
        from atlas import browser
        browser.open_for_signin()
        emit({"type": "say", "text": "I opened my browser with Gmail, WhatsApp, LinkedIn, Facebook and Instagram. "
                                     "Sign in to the ones you want me to use; I never see your passwords."})
        return "opened sign-in tabs"
    if do == "app":
        if hostos.IS_MAC:
            raise RuntimeError("Working step by step inside other apps is Windows-only for now. On a Mac I can open "
                               "apps, type into them, and do everything in the browser.")
        from atlas import appagent
        app, _, task = arg.partition(":")
        if not task.strip():
            app, task = arg, arg
        emit({"type": "status", "mood": "busy", "text": "Working in %s..." % app.strip()})
        r = appagent.run_ai(task.strip(), app.strip())
        if not r.get("ok"):
            raise RuntimeError("I couldn't finish that in %s" % app.strip())
        emit({"type": "say", "text": "Done in %s.%s" % (app.strip(), (" The answer is " + r["answer"] + ".") if r.get("answer") else "")})
        return "done in app" + ((": " + r["answer"]) if r.get("answer") else "")
    if do in ("reply", "ask"):
        emit({"type": "say", "text": arg, "kind": "ask" if do == "ask" else "reply"})
        return "said it"
    raise RuntimeError("unknown action %s" % do)


def handle(text: str, emit, history: list[dict] | None = None, last: str = "") -> None:
    kind, a = route(text, last)
    t0 = time.perf_counter()
    ctx = {"emit": emit, "last": last, "text": text}
    how = "shortcut"
    try:
        steps = fast_steps(kind, a, text) if kind in FAST else None
        failures: list[str] = []
        for attempt in range(2):  # a failed step -> the planner sees the error and tries another way (once)
            if steps is None:
                how = "planned"
                emit({"type": "status", "mood": "think", "text": "Thinking..."})
                if attempt == 0:
                    emit({"type": "ack", "text": "Let me think."})
                steps, st = agent.plan(text, history, ctx["last"], failures)
                print("plan %.1fs: %s" % (st.get("plan_s", 0), steps), flush=True)
                if not NOTEPAD_WORD.search(text):  # Notepad only when the owner says so
                    for st_ in steps:
                        if st_.get("to") == "notepad":
                            st_["to"] = "screen"
                if not steps:
                    steps = [{"do": "reply", "arg": "Sorry, I got muddled there. Could you say that another way?", "to": ""}]
            failed = False
            for n, step in enumerate(steps):
                if n:
                    emit({"type": "card"})
                try:
                    run_step(step, ctx)
                except Exception as e:
                    failures.append("Atlas tried %s %r and it failed: %s." % (step["do"], step.get("arg", ""), e))
                    print("step failed:", failures[-1], flush=True)
                    failed = True
                    break
            if not failed:
                break
            if attempt == 0:
                emit({"type": "card"})
                steps = None
            else:
                emit({"type": "error", "text": failures[-1].replace("Atlas tried", "I tried")})
    except Exception as e:
        emit({"type": "error", "text": str(e) or e.__class__.__name__})
    finally:
        emit({"type": "end", "seconds": round(time.perf_counter() - t0, 2), "intent": kind if how == "shortcut" else "planned"})
