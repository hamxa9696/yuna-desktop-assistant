"""Writing style helpers (2026-12-11, owner: "fix it"): fewer stock phrases, more specific wording, honest about names.

- word_penalties(): llama-server-style logit_bias that lowers the scores of overused LinkedIn words while Yuna writes
  (a penalty, not a ban: a word can still appear when nothing else fits). Only whole-word tokens are touched.
- wants_contrast(): posts and stories get contrastive writing (brain vs small "generic" model, beta 0.5).
- new_names(): capitalised names in the text that the request never gave (contrastive writing once invented "Sarah").
"""
from __future__ import annotations

import re

PENALTY = -10.0   # -6 still let " journey" through twice in 6 tasks (2026-12-11)
OVERUSED = ["thrilled", "journey", "journeys", "delve", "delving", "leverage", "leveraging", "synergy", "unlock",
            "unlocking", "elevate", "elevating", "embark", "embarking", "humbled", "testament", "passionate",
            "incredible", "incredibly", "amazing", "cutting-edge", "landscape", "game-changer", "game-changing",
            "transformative", "seamless", "seamlessly", "excited", "grateful", "tapestry", "realm", "pivotal"]


def word_penalties(words=OVERUSED, penalty: float = PENALTY) -> list:
    out = []
    for w in words:
        for v in {w, w.capitalize()}:
            out += [[v, penalty], [" " + v, penalty]]
    return out


POST_RE = re.compile(r"\b(post|linkedin|story|stories|caption|tweet|blog|article|bio|announcement|newsletter)\b", re.I)


def wants_contrast(ask: str) -> bool:
    return bool(POST_RE.search(ask or ""))


COMMON = {"I", "I'm", "I've", "I'll", "I'd", "AI", "LinkedIn", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
          "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December", "English", "Google", "Microsoft", "Excel", "CEO", "CRM", "Dear", "Hi",
          "Hello", "Thanks", "Thank", "Best", "Regards", "Sincerely", "OK", "Yuna", "Mr", "Mrs", "Ms", "Dr"}


def new_names(text: str, request: str) -> list[str]:
    """Capitalised words in the middle of a sentence that the request does not contain (possible invented names)."""
    seen, out = set(re.findall(r"[A-Za-z][\w'-]*", request.lower())), []
    for m in re.finditer(r"(?<=[a-z,;] )([A-Z][a-z]{2,})\b(?! [A-Z])", text):
        w = m.group(1)
        before = text[max(0, m.start() - 30):m.start()]
        if re.search(r"[A-Z][a-z]+ $", before):      # part of a capitalised phrase ("South Asia", a title)
            continue
        if w not in COMMON and w.lower() not in seen and w not in out:
            out.append(w)
    return out
