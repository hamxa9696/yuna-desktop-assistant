"""Atlas's thinking step: the model turns ANY request into a short plan of tool steps, Atlas runs them, and if a step
fails the model sees the error and plans again (it does not just stop). Unclear request -> it asks ONE question.

Fast: the planner's fixed instructions are read once and saved (formfill.ask_fast, "saved reading"); each plan reads
only the new words (~60-120 tokens) and writes a compact JSON plan held to a grammar (~20-60 tokens).
Instant code shortcuts for clear commands stay in assistant.route(); this handles everything else.
"""
from __future__ import annotations

import time

from atlas import formfill, services

ACTIONS = ("open", "play", "search", "write", "edit", "notepad", "copy", "research", "calc", "type", "app", "message", "inbox", "signin", "reply", "ask")
MAX_STEPS = 4

PLANNER = """You are the planner of Yuna, a helpful assistant on the owner's Windows laptop. Turn the owner's request into steps. Actions:
open: open an app, website, folder or URL. arg = its name or URL.
play: play a song or video on YouTube. arg = search words (song and/or artist; fix obvious speech mishearings).
search: show web search results in the browser. arg = search words. Use for news, weather, prices, places, anything current.
write: write any text: posts, emails, messages, essays, poems, lists, plans, code, explanations longer than 3 sentences. arg = a SHORT instruction with the details (who it is to, what to say), never the finished text. to = screen or notepad.
edit: change the last text Yuna wrote. arg = the change.
notepad: put the last text Yuna wrote into Notepad.
copy: copy the last text Yuna wrote to the clipboard.
research: find studies and sources on a topic and write a short cited brief. arg = topic.
calc: arithmetic. arg = the expression, like 18/100*4500.
type: type text into a desktop app's text box, e.g. ask ChatGPT, Codex or Claude something. arg = App name: the exact text to type (write a clear, complete prompt yourself). to = enter to submit it (AI apps only, when the owner wants it asked or run), else "". Codex is the ChatGPT desktop app.
message: draft an email or WhatsApp/LinkedIn message for the owner to send with one click. arg = channel | recipient | what to say. channel = gmail, whatsapp or linkedin.
inbox: read the owner's latest emails or chats. arg = gmail or whatsapp.
signin: open Yuna's browser so the owner can sign in to Gmail, WhatsApp, LinkedIn, Facebook, Instagram.
app: do a task inside a Windows app by clicking and typing. arg = App name: task. Example: Calculator: work out 125*48.
reply: a short spoken answer of at most 3 sentences. arg = the answer. Use for greetings, quick facts, opinions, and to say what you did or cannot do.
ask: ask the owner ONE short question, only when something essential is missing and cannot be guessed. arg = the question.
Rules:
- At most 4 steps. Do things; do not ask when a sensible guess exists.
- to = notepad only when the owner mentions Notepad or a file; otherwise screen.
- Only these actions exist. Never claim to have done anything else.
- Emails and WhatsApp/LinkedIn messages: use message; the owner presses Send on the draft. Never post, buy, pay or delete: for social posts write a draft, open the site and copy it; the owner publishes.
- type opens the app itself: no open step is needed before it.
- Requests come from speech recognition and may contain misheard words: use the most likely meaning.
- When the owner asks why Yuna did something, answer only from what Yuna actually did in the conversation. Never invent reasons. For music and videos Yuna opens the top YouTube search result.
- "desktop app" or "application" means the installed app, not the website. If the owner corrects you, follow the correction.
- Use the earlier conversation: short answers like "Karachi" or "yes" usually answer Yuna's last question.
Reply with JSON only.
Examples:
open linkedin on my browser => {"steps":[{"do":"open","arg":"linkedin","to":""}]}
hey I need you to play something by miki matsubaras => {"steps":[{"do":"play","arg":"Miki Matsubara","to":""}]}
draft an email to my boss asking for Friday off and put it in notepad => {"steps":[{"do":"write","arg":"A short polite email to my boss asking for Friday off","to":"notepad"}]}
what's the weather in Karachi => {"steps":[{"do":"search","arg":"weather in Karachi today","to":""}]}
send Ali a WhatsApp message saying I'm running late => {"steps":[{"do":"message","arg":"whatsapp | Ali | I'm running late","to":""}]}
email sara@example.com that the meeting moved to 3pm => {"steps":[{"do":"message","arg":"gmail | sara@example.com | the meeting moved to 3pm","to":""}]}
check my email => {"steps":[{"do":"inbox","arg":"gmail","to":""}]}
post on linkedin about our product launch => {"steps":[{"do":"write","arg":"A LinkedIn post about our product launch","to":"screen"},{"do":"open","arg":"linkedin","to":""},{"do":"copy","arg":"","to":""},{"do":"reply","arg":"I drafted the post, opened LinkedIn and copied it. Paste it and publish when you're happy.","to":""}]}
book me a flight => {"steps":[{"do":"ask","arg":"Sure! Where are you flying from and to, and on which date?","to":""}]}
who are you => {"steps":[{"do":"reply","arg":"I'm Yuna, your private assistant. I run on this laptop and can open things, write, research and play music.","to":""}]}
give me 5 healthy breakfast ideas => {"steps":[{"do":"write","arg":"5 healthy breakfast ideas, one line each","to":"screen"}]}
open the codex app and ask it for the best research papers on cyberpsychology => {"steps":[{"do":"type","arg":"Codex: List the most important peer-reviewed research papers on cyberpsychology, with authors, year and one line on each finding.","to":"enter"}]}
open youtube and find a lofi playlist then write me a study plan for exams => {"steps":[{"do":"play","arg":"lofi playlist for studying","to":""},{"do":"write","arg":"A simple one-week study plan for exams","to":"screen"}]}

@@NOTE@@"""

GRAMMAR = "\n".join([
    'root ::= "{\\"steps\\":[" step ("," step)? ("," step)? ("," step)? "]}"',
    'step ::= "{\\"do\\":" ws act ",\\"arg\\":" ws str ",\\"to\\":" ws to "}"',
    "act ::= " + " | ".join('"\\"%s\\""' % a for a in ACTIONS),
    'to ::= "\\"screen\\"" | "\\"notepad\\"" | "\\"enter\\"" | "\\"\\""',
    r'str ::= "\"" [^"\\\n]{0,400} "\""',
    'ws ::= " "?',
])


def note_for(request: str, history: list[dict] | None, last: str, failures: list[str]) -> str:
    lines = []
    for m in (history or [])[-4:]:
        who = "Owner" if m.get("role") == "user" else "Atlas"
        lines.append("%s: %s" % (who, " ".join(str(m.get("content", "")).split())[:160]))
    if lines:
        lines.insert(0, "Earlier conversation:")
    if last:
        lines.append("The last text Atlas wrote starts: %s..." % " ".join(last.split())[:100])
    for f in failures:
        lines.append(f)
    lines.append("Request: " + request.strip())
    if failures:
        lines.append("Plan again with a DIFFERENT step so the owner still gets what they want (for example search instead of open), or ask.")
    return "\n".join(lines) + "\n=>"


def plan(request: str, history: list[dict] | None = None, last: str = "", failures: list[str] | None = None) -> tuple[list[dict], dict]:
    """The model's plan: [{"do": action, "arg": "...", "to": "screen|notepad|"}], plus timing stats."""
    if not services.start_brain():
        raise RuntimeError("the thinking engine did not start")
    t0 = time.perf_counter()
    with services.model_lock:  # one job at a time on the model (the writer uses it too)
        d, st = formfill.ask_fast(PLANNER, note_for(request, history, last, failures or []), GRAMMAR, 400)
    steps = [s for s in (d.get("steps") or []) if s.get("do") in ACTIONS][:MAX_STEPS]
    st["plan_s"] = round(time.perf_counter() - t0, 2)
    return steps, st
