"""The ladder: each request stops at the cheapest gate that can handle it.

  Gate 0  seen-before   identical request answered before        -> no AI
  Gate 1  crystal       a saved skill fits the request            -> no AI
  Gate 2  reflex        Qwen3-0.6B, one-step tasks only           -> tiny AI
  Gate 3  brain         Qwen3-8B, multi-step tool loop            -> full AI
  (Gate 4 cloud: not built, off by design)

Escalation: a gate that fails, is unsure, or whose result the owner rejects passes the
request up. Owner confirmation is the v0 success check that allows crystallization.
"""
import json
import os
import re
import threading
import time
from datetime import date
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable

from . import config
from . import cache as cache_mod
from . import codecheck
from . import figures as figures_mod
from . import ledger as ledger_mod
from . import formcheck as form_mod
from . import agree as agree_mod
from . import codet
from . import lessons as lessons_mod
from . import cases as cases_mod
from . import rows as rows_mod
from . import compiler as comp_mod
from .contracts import CJK, DATA_OUT, Contract, clock, count_words, request_columns, tidy, tidy_csv
from .crystals import CrystalStore, make_crystal, normalize
from .engine import Completion, ContextOverflow, Engine, chat_prompt, free_ram_gb, system_block
from .swap import Swapper


class BigGuard:
    """Time guard for the 8B calls of one swap (config.BIG_MAX_S, BIG_BUDGET_S, BIG_MIN_TPS). Raises TimeoutError instead
    of returning an answer that was cut off by the time limit or written while the laptop was grinding; the caller then
    keeps the 4B's version. After a grinding call or a used-up budget the remaining calls are skipped at once."""

    def __init__(self, clock=time.time):
        self.spent, self.stop_why, self.clock = 0.0, "", clock

    def __call__(self, big, prompt, n):
        if self.stop_why:
            raise TimeoutError(self.stop_why)
        left = (config.BIG_BUDGET_S - self.spent) if config.BIG_BUDGET_S else None
        if left is not None and left < 30:
            self.stop_why = f"the 8B time budget of this task is used up ({self.spent:.0f} s)"
            raise TimeoutError(self.stop_why)
        lim = config.BIG_MAX_S or None
        if left is not None:
            lim = min(lim, left) if lim else left
        big.max_predict_s = lim
        t0 = self.clock()
        try:
            c = big.complete(prompt, n)
        except OSError as e:                     # socket timeout (TimeoutError is an OSError) or a dead engine
            self.stop_why = f"the 8B did not answer in time ({type(e).__name__})"
            raise TimeoutError(self.stop_why) from e
        finally:
            self.spent += self.clock() - t0
        pred_s = (c.timings or {}).get("predicted_ms", 0) / 1000 or c.seconds
        if lim and pred_s >= 0.97 * lim and c.stop_type not in ("eos", "word"):
            raise TimeoutError(f"the 8B was stopped at the time limit ({pred_s:.0f} s, {c.gen_tokens} tokens): answer dropped")
        tps = c.gen_tokens / pred_s if pred_s > 0 else 0.0
        if config.BIG_MIN_TPS and c.gen_tokens >= 20 and tps < config.BIG_MIN_TPS:
            self.stop_why = (f"the 8B wrote only {tps:.2f} tokens/s (the laptop is short of memory): answer dropped, "
                             f"no more 8B calls in this task")
            raise TimeoutError(self.stop_why)
        return c
from .memory import Memory
from .plan import PATH
from . import plan
from .tools import ToolError, Tools

FORMAT = ('Reply ONLY with JSON: {"action": <tool name or "final">, "args": {...}, "answer": "..."}. '
          'Use one tool per reply; you will get its result. When done, use action "final" and put '
          'a short reply for the owner in "answer"; leave "answer" empty ("") for tool steps. '
          'Never invent files, results or templates. If a tool returns ERROR, do not repeat the same '
          'call: fix the problem or use another tool (for new text, use write_file).')

BRAIN_SYSTEM = ("You are Atlas, a local assistant that does tasks on the owner's computer.\n"
                "Tools:\n{tools}\n" + FORMAT)

REFLEX_SYSTEM = ("You are Atlas's fast reflex. Decide if a request is SIMPLE: one single tool call "
                 "(open a website, list a folder, read a file, write one given text to a file) or a short "
                 "everyday reply. Anything else (code, several steps, reasoning, unsure) is NOT simple.\n"
                 "Tools:\n{tools}\n"
                 'Reply ONLY with JSON: {{"simple": true/false, "action": <tool or "final">, "args": {{...}}, "answer": "..."}}.')


def schema(actions: list[str], with_simple=False) -> dict:
    props = {"action": {"type": "string", "enum": actions}, "args": {"type": "object"},
             "answer": {"type": "string"}}
    req = ["action", "args", "answer"]
    if with_simple:
        props = {"simple": {"type": "boolean"}, **props}
        req = ["simple"] + req
    return {"type": "object", "properties": props, "required": req}


# A brain step is short JSON: of 290 real steps (Daily-10 v0.3-v0.6, Fresh-12 v0.4-v0.5) the median was 35 tokens and
# all but one were under 200. Long text goes through the writer. With the old budget of 1,200 one runaway string cost
# 460 s, three times in a row (Daily-10 v0.6 T5b: 1,382 s).
STEP_TOKENS = 240
ANSWER_TOKENS = 1200   # second pass, only for a long final answer to a question (no file to write) or a long dictated text
FILE_HEAD = re.compile(r"\[file: ([^\]]+)\]")
NOTE = "(Atlas: your last reply"       # how every "ask again" note starts (it is removed once a good reply arrives)


def salvage(text: str):
    """What a cut-off JSON reply had already said. -> (the object so far, field) where field is the key path of the
    text that was being written when the reply stopped, e.g. ("args", "values"), or () when it stopped between two
    fields. (None, None) when nothing usable was written."""
    levels, in_str, esc, start = [], False, False, 0       # one level per open { or [: its last key and what comes next
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                top = levels[-1] if levels else None
                if top and top["kind"] == "{" and top["want"] == "key":
                    try:
                        top["key"] = json.loads(text[start:i + 1])
                    except ValueError:
                        top["key"] = text[start + 1:i]
                    top["want"] = "colon"
                elif top:
                    top["want"] = "next"
        elif ch == '"':
            in_str, start = True, i
        elif ch in "{[":
            levels.append({"kind": ch, "key": None, "want": "key" if ch == "{" else "value"})
        elif ch in "}]":
            if levels:
                levels.pop()
            if levels:
                levels[-1]["want"] = "next"
        elif ch == ":" and levels and levels[-1]["want"] == "colon":
            levels[-1]["want"] = "value"
        elif ch == "," and levels:
            levels[-1]["want"] = "key" if levels[-1]["kind"] == "{" else "value"
    if not levels:
        return None, None
    body, field = text, ()
    if in_str and levels[-1]["kind"] == "{" and levels[-1]["want"] == "key":
        body, in_str = text[:start], False                  # stopped inside a key: drop the key
    if in_str:
        field = tuple(lv["key"] for lv in levels if lv["kind"] == "{" and lv["key"] is not None)
        body = (body[:-1] if esc else body) + '"'           # a dangling backslash cannot be closed
    else:
        body = body.rstrip()
        if levels[-1]["want"] == "colon":
            body += ": null"
        elif body.endswith(":"):
            body += " null"
        body = body.rstrip().rstrip(",")
    body += "".join("}" if lv["kind"] == "{" else "]" for lv in reversed(levels))
    try:
        obj = json.loads(body, strict=False)                # strict=False: a raw line break inside a cut string is fine
    except ValueError:
        return None, None
    return obj, field


def whole_pairs(values: str) -> dict:
    """The complete name=value pairs of a fill_template "values" text that was cut off: the last pair (the one being
    written) is dropped, the first value of a name wins, and a value longer than 200 characters is not a value."""
    parts = re.split(r"[;\n]|,\s*(?=\w+\s*=)", values)[:-1]
    out = {}
    for part in parts:
        if "=" in part:
            k, v = (x.strip() for x in part.split("=", 1))
            if k and v and len(v) <= 200:
                out.setdefault(k, v)
    return out


def to_sentence_end(text: str) -> str:
    """A text that was cut off, shortened to its last complete sentence (kept whole when there is none)."""
    cut = max(text.rfind(m) for m in (". ", ".\n", "! ", "? ", "。", "！", "？"))
    if text.rstrip().endswith((".", "!", "?", "。", "！", "？")):
        return text.rstrip()
    return text[:cut + 1].rstrip() if cut > 0 else text.rstrip()


RELATIVE_TIME = re.compile(r"\b(?:today|tonight|tomorrow|yesterday|now|current(?:ly)?|latest|recent(?:ly)?|"
                           r"this (?:week|month|year|morning|evening)|next (?:week|month|year)|last (?:week|month|year))\b", re.I)


def time_bound(text: str) -> bool:
    """Does the text depend on the day it was said: a date, a time, or a word like "today" / "latest"?"""
    return bool(RELATIVE_TIME.search(text)) or any(k in ("date", "time") for k, *_ in ledger_mod.scan(text))


ACTION_VERB = re.compile(r"\b(?:open|run|list|copy|create|save|write|send|delete|move)\b", re.I)
EDIT_VERB = re.compile(r"\b(?:write|save|create|update|fix|edit|rewrite|append|correct|change|modify|revise)\w*", re.I)
# between an edit verb and a file name: a word that makes the file the thing READ ("write a reply to msg.md", "write f in
# d.py that follows the rules in spec.md") or another file name, not the thing changed
NOT_GOVERNED = re.compile(r"\b(?:from|using|use|uses|read|reads|reading|based|about|into|with|per|for|reply|replies|respond|"
                          r"answer|answers|summari[sz]e|translate|convert|turn|then|regarding|follow|follows|following|"
                          r"according|that|which|where)\b|" + PATH.pattern, re.I)


def edits(request: str, m) -> bool:
    """Does an edit verb in the same clause govern the file name matched by `m`? ("update summary.md", "fix the bug in x.py")"""
    clause = re.split(r"[;!?\n,]|\.(?=\s)", request[:m.start()])[-1]
    verbs = list(EDIT_VERB.finditer(clause))
    if not verbs:
        return False
    between = clause[verbs[-1].end():]
    return len(between.split()) <= 6 and not NOT_GOVERNED.search(between)


def output_paths(request: str, exists=lambda p: False) -> list[str]:
    """Files the request asks Atlas to produce: every mentioned file that doesn't exist yet, an existing file that an
    edit verb governs ("update summary.md", "fix the bug in x.py"; the others are inputs), plus the first mentioned
    file when the request says to fix/update it in place."""
    ms = list(PATH.finditer(request))
    found = list(dict.fromkeys(m.group(1) for m in ms))
    outs = [p for p in found if not exists(p)]
    outs += [m.group(1) for m in ms if exists(m.group(1)) and edits(request, m)]
    outs = list(dict.fromkeys(outs))
    if found and re.search(r"\bin place\b|\b(fix|update|edit|correct) (it|this|that|the file)\b", request.lower()):
        outs = list(dict.fromkeys(outs + [found[0]]))
    return outs


def runaway(text, least=6, size=120):
    """A text that ends in the same piece over and over: (where the repeating starts, the piece, how often), else None.
    Only a real loop counts: a piece of 4 to 200 characters, at least `least` times in a row, `size` characters in all."""
    t = text.rstrip()
    for n in range(4, 201):
        piece, end, times = t[-n:], len(t), 0
        while end >= n and t[end - n:end] == piece:
            times, end = times + 1, end - n
        if times >= least and times * n >= size and piece.strip():
            return end, piece, times
    return None


# The request asks for points, bullets, steps or a list as the thing to WRITE ("5 key points", "a list of ...", "list
# the decisions"). The first rule looked for the word "list" anywhere: "a quote from my current price list" (Fresh-12
# F8) was told "Write each point as its own Markdown bullet line", and both the 4B and the 8B wrote the quote as five
# bullets, "- Dear Tanaka Foods," among them, with no line for the items and their prices.
BULLETS = re.compile(r"\b(?:points|bullets?|steps)\b|\ban? (?:[\w-]+ )?list\b|\bas (?:a )?list\b|\blist of\b"
                     r"|(?:^|[,.;:] |\band |\bthen )list (?:the|all|every|each|\d)", re.I)


def must_include(request: str) -> list[str]:
    """What the owner explicitly asked to be in the text: clauses after mention / include / tell people / with
    (Fresh-12 F4: the LinkedIn post left out the price it was asked to mention)."""
    out = []
    for m in re.finditer(r"\b(mention|include|including|tell (?:people|them|her|him)|with)\s+([^.;]+)", request,
                         re.I):
        clause = re.split(r"\b(?:and save|save|,? and write)\b", m.group(2), flags=re.I)[0].strip(" ,")
        if 3 <= len(clause) <= 120:
            out.append(clause)
    return out


def relevant(name: str, text: str) -> bool:
    """A file name looks relevant when one of its words (first 5 letters) appears in the text."""
    words = [w for w in re.split(r"[_.\-/ ]+", name.lower().rsplit(".", 1)[0]) if len(w) >= 4 and not w.isdigit()]
    t = text.lower()
    return any(w[:5] in t for w in words)


def dictated(request: str, content) -> bool:
    """True only when the owner dictated the exact text ("... containing Hello Atlas", "saying: ...", quotes).
    Fresh-12 v0.5b F11: the 0.6B copied a piece of the request itself ("Read msg_from_sato.txt and write a
    reply ...") into the reply file, which passed the old "content appears in the request" test."""
    text = str(content or "").strip().strip('"\'')
    if len(text) < 2:
        return False
    m = re.search(r"(?:containing|that says|saying|with the text|with text|reads|content)\s*:?\s*[\"'“]?(.+)$",
                  request, re.I | re.S)
    if m and text.lower() in m.group(1).lower():
        return True
    return any(text == q.strip() for q in re.findall(r"[\"“']([^\"”']+)[\"”']", request))


MONEY = re.compile(r"(?:[$¥€£]\s?\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:,\d{3})*(?:\.\d+)?\s?(?:USD|JPY|EUR|GBP|yen|円))")


def keep_number_format(values: str, request: str) -> str:
    """Template values must carry amounts exactly as the owner wrote them (Daily-10 v0.5 T5a: "$4,000" in the
    request became "price=4000"). A bare number in a value whose digits equal an amount written in the request
    is replaced by the request's own spelling of it; numbers already written with a symbol stay as they are."""
    forms = {}
    for m in MONEY.findall(request):
        forms.setdefault(re.sub(r"\D", "", m.split(".")[0]), m.strip())

    def fix(m):
        num = m.group(0)
        digits = re.sub(r"\D", "", num)
        return forms.get(digits, num) if "." not in num else num

    # a bare number: not preceded by a currency symbol/digit/comma, not followed by a digit, comma-digit or unit
    return re.sub(r"(?<![$¥€£\d,.\w])\d[\d,]*(?![\d]|,\d|\s?(?:USD|JPY|EUR|GBP|yen|円))", fix, values)


@dataclass
class Result:
    gate: str
    ok: bool
    answer: str
    seconds: float = 0.0
    prompt_tokens: int = 0
    gen_tokens: int = 0
    energy_wh: float = 0.0
    trace: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    crystal: str | None = None
    steps: list = field(default_factory=list)   # brain step log (for diagnosis)
    calls: list = field(default_factory=list)   # one row per model call: kind, tokens read/written, seconds, hit_limit
    verified: bool | None = None                # ledger switch: True only when every check passed; None = not assessed
    not_verified: list = field(default_factory=list)   # what is not verified (plain words)
    cert: dict = field(default_factory=dict)    # output file -> list of what is not verified in it


class Atlas:
    def __init__(self, tools: Tools | None = None, confirm: Callable[[str], bool] | None = None,
                 brain: Engine | None = None, reflex: Engine | None = None,
                 store: CrystalStore | None = None, memory: Memory | None = None, features=None,
                 big: Engine | None = None, cache=None, cases=None):
        self.features = set(config.FEATURES if features is None else features)
        # feature "cache": the organised SSD cache (atlas/cache.py): facts, finished pieces and saved readings of prefixes
        self.cache = (cache or cache_mod.Cache()) if "cache" in self.features else None
        # feature "cases": library of good past answers (atlas/cases.py)
        self.cases = (cases or cases_mod.Cases(config.CASES_DIR)) if "cases" in self.features else None
        self._case_flags = {}                             # output path -> why it may not be saved as a case ("" = may)
        self._in_task = False
        self._cut = 0                                     # tokens cut from every prompt's materials after a ContextOverflow (per task)
        self._esc_queue = None                            # "escalate": escalations of the running task, run together in one swap
        self.lessons_path = config.LESSONS                # switch "lessons"
        self.plans_path = config.PLANS                    # switch "compile"
        self._big, self._big_why = big, ""          # "escalate": the 8B backup, loaded only when first needed
        self.tools = tools or Tools(config.WORKSPACE)
        self.confirm = confirm or self.tools.ask
        self.store = store or CrystalStore(config.CRYSTALS)
        self.memory = memory or Memory(config.DB)
        self.brain = brain or Engine("brain", config.brain_model(), config.BRAIN_PORT, config.BRAIN_ARGS)
        self.reflex = reflex or Engine("reflex", config.REFLEX_MODEL, config.REFLEX_PORT,
                                       config.REFLEX_ARGS, config.REFLEX_ARGS_FALLBACK)
        if getattr(self.tools, "on_write", None) is None:
            # the registry of Atlas's own files (never offered as sources): what a task writes, not what the owner or a setup wrote
            self.tools.on_write = lambda path: self.memory.note_written(path) if self._in_task else None
        desc = self.tools.describe()
        brain_desc = "\n".join(
            "- write_file(path: relative path, instructions: what the file must contain and any limits): "
            "Atlas then asks you for the text separately, in plain words (never put the text itself in JSON)."
            if line.startswith("- write_file(") else line for line in desc.splitlines())
        self.brain_sys = BRAIN_SYSTEM.replace("{tools}", brain_desc)
        self.reflex_sys = REFLEX_SYSTEM.replace("{tools}", desc).replace("{{", "{").replace("}}", "}")
        self.actions = list(Tools.SPECS) + ["final"]

    @property
    def sampling(self) -> str:
        """The named sampling setting in use (ATLAS_SAMPLING: qwen | greedy); bench files record it."""
        return config.SAMPLING

    # ---------- warm-up: load engines and their saved reading in the background ----------
    def writer_prefix(self) -> str:
        """The start every writer-side prompt shares (system block + the opening of the user turn): what the fast path's
        calls begin with, so this is what the brain has to have 'read' already."""
        return system_block(self.WRITER_SYSTEM) + "<|im_start|>user" + chr(10)

    def warm_up(self, wait=False) -> threading.Thread:
        def job():
            for eng, prefix in ((self.reflex, system_block(self.reflex_sys)), (self.brain, self.writer_prefix())):
                try:
                    if self.cache is not None and eng is self.brain and hasattr(eng, "read_prefix"):
                        eng.restore_note = cache_mod.prime_prefix(self.cache, eng, prefix)       # [system] cut of the SSD cache
                    else:
                        eng.warm_prefix(prefix)
                except Exception as e:
                    eng.restore_note = f"warm-up failed: {e}"
        t = threading.Thread(target=job, daemon=True)
        t.start()
        if wait:
            t.join()
        return t

    def shutdown(self):
        self.brain.stop()
        self.reflex.stop()
        if self._big is not None:
            self._big.stop()

    # ---------- main entry ----------
    def handle(self, request: str) -> Result:
        t0 = time.perf_counter()
        self._in_task = True
        self._cut = 0
        if self.cache is not None:
            try:
                self.cache.sweep()                   # rows that contain a file which changed are removed
            except Exception:
                pass
        if config.BIG_MODE != "resident" and self._big is None:
            self._big_why = ""                       # swap mode: a failed swap is retried by the next task
        try:
            r = self._ladder(request)
        finally:
            self._in_task = False
        r.seconds = round(time.perf_counter() - t0, 3)
        r.energy_wh = self.memory.log(request, r.gate, r.ok, r.seconds, r.prompt_tokens, r.gen_tokens, r.crystal)
        return r

    def _ladder(self, request: str) -> Result:
        norm = normalize(request)
        notes = []

        # Gate 0: seen-before (answers that needed no tools)
        cached = self.memory.get_answer(norm)
        if cached is not None:
            return Result("seen-before", True, cached)

        # Gate 1: crystal
        found = self.store.find(request)
        if found:
            c, params = found
            try:
                outs = [self.tools.run(s["tool"], s["args"]) for s in c.render(params)]
                c.uses += 1
                self.store.save(c)
                return Result("crystal", True, "Done (saved skill, no AI).\n" + "\n".join(outs), crystal=c.id)
            except ToolError as e:
                if str(e).startswith("owner declined"):
                    # the owner's "no" is final and says nothing about the skill: it is not a failure, and nothing asks again
                    return Result("crystal", False, f"Not done: {e}.", crystal=c.id)
                c.fails += 1
                if c.fails >= 2:
                    c.status = "broken"
                self.store.save(c)
                notes.append(f"crystal {c.id} failed ({e}); asking the AI to redo it")

        # Gate 2: reflex
        r = self._reflex(request)
        self.pending = r
        if r.ok and self.confirm("Did that do what you wanted?"):
            r.notes = notes + r.notes
            self._learn(request, r)
            return r
        notes += r.notes + (["reflex result not accepted -> thinking brain"] if r.ok else [])
        pt, gt = r.prompt_tokens, r.gen_tokens

        # Gate 3: brain
        b = self._brain(request)
        self.pending = b
        b.notes = notes + b.notes
        b.prompt_tokens += pt
        b.gen_tokens += gt
        self._certify(b)
        if b.ok and self.confirm("Did that do what you wanted?"):
            self._learn(request, b)
        else:
            b.ok = False
        return b

    def _certify(self, r: Result) -> None:
        """Honest certificate (switch "ledger"): verified only when every check passed. Not verified -> not ok, and the
        answer starts with what is not verified. Results of other gates and tasks without an output file are not assessed."""
        if "ledger" not in self.features or r.gate != "brain":
            return
        r.verified, r.not_verified = ledger_mod.certificate(r.cert, r.ok)
        r.answer = ledger_mod.stamp(r.answer, r.verified, r.not_verified)
        if r.verified is False:
            r.ok = False

    # ---------- gates ----------
    def _reflex(self, request: str) -> Result:
        try:
            c = self.reflex.complete(chat_prompt(self.reflex_sys, [("user", request)]), 200,
                                     schema(self.actions, with_simple=True))
            out = json.loads(c.text)
        except Exception as e:
            return Result("reflex", False, "", notes=[f"reflex error: {e}"])
        res = Result("reflex", False, "", prompt_tokens=c.prompt_tokens, gen_tokens=c.gen_tokens)
        if not out.get("simple"):
            res.notes.append("reflex: not a simple task -> thinking brain")
            return res
        # the 0.6B never composes: a file to write from material, or a request naming an output file, goes up
        # (Fresh-12: it "answered" a newsletter, a status update and a client reply in 4 s each)
        if out.get("action") == "final" and self._outputs(request):
            res.notes.append("reflex: request names an output file -> thinking brain")
            return res
        if out.get("action") == "final":
            res.ok, res.answer = bool(out.get("answer")), out.get("answer", "")
            return res
        step = {"tool": out.get("action"), "args": out.get("args") or {}}
        if step["tool"] in ("write_file", "fill_template") and not dictated(request, step["args"].get("content")):
            res.notes.append("reflex: would have to compose text -> thinking brain")
            return res
        try:
            obs = self.tools.run(step["tool"], step["args"])
            res.ok, res.answer, res.trace = True, obs, [step]
        except ToolError as e:
            res.notes.append(f"reflex tool error: {e}")
        return res

    def _outputs(self, request: str) -> list[str]:
        root = Path(self.tools.workspace)
        return output_paths(request, lambda p: (root / p).exists())

    def _files_note(self) -> str:
        """Honest answers need the facts: show the brain which files exist, so it reads the ones that may hold
        status, numbers or dates instead of guessing them (Daily-10 T9a never opened the meeting notes)."""
        try:
            root = Path(self.tools.workspace)
            names = sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*")
                           if p.is_file() and len(p.relative_to(root).parts) <= 2)[:40]
        except Exception:
            return ""
        if not names:
            return ""
        # (the earlier "read every file that may hold facts" made the brain wander into unrelated files: Fresh-12)
        return ("Files available: " + ", ".join(names) + ". Read only the files this task needs: the ones the "
                "request names, plus any whose name clearly matches what is asked (prices, stats, signups, "
                "policy, availability...). Ignore unrelated files. Never guess facts.")

    def _unread_inputs(self, request, step, read, written, sources) -> list[str]:
        """Top-level text files not read yet whose NAME matches the request or what was read so far,
        when a text is about to be written (Daily-10 T9a: the meeting notes held the status)."""
        if step.get("tool") != "write_file":
            return []
        try:
            root = Path(self.tools.workspace)
            files = sorted(p.name for p in root.iterdir()
                           if p.is_file() and p.suffix.lower() in (".md", ".txt", ".csv", ".json"))
        except Exception:
            return []
        text = " ".join([request] + sources)
        return [f for f in files if f not in read and f not in written and relevant(f, text)][:5]

    def _brain(self, request: str) -> Result:
        note = ""
        if "fast" in self.features:                  # C1: "read these, write those" without the step loop
            try:
                r = self._fast(request)
                if r is not None:
                    return r
            except Exception as e:                   # never lose a task to the new path: the old loop is the fallback
                note = f"fast path failed ({type(e).__name__}: {str(e)[:100]}); used the step loop"
        r = self._loop(request)
        if note:
            r.notes.insert(0, note)
        return r

    def _mend(self, text, request, wanted, n):
        """A brain reply that is not valid JSON, usually cut off at the token budget. -> (step, what was saved, None)
        when what it had already said is enough to carry on; (None, "long", None) when it deserves one more try with
        room for a long text; otherwise (None, note for the brain, the tool whose text ran away or None)."""
        generic = (NOTE + " was cut off or was not valid JSON. Reply again with ONE short JSON step. For new text use "
                   "write_file with a short 'instructions' field and no 'content'; never put long text inside the JSON.)")
        got, field = salvage(text)
        if not isinstance(got, dict) or got.get("action") not in self.actions:
            return None, generic, None
        action = got["action"]
        args = got.get("args") if isinstance(got.get("args"), dict) else {}
        out = {"action": action, "args": args, "answer": ""}
        more = n < ANSWER_TOKENS
        if action == "final":
            if field == ("answer",) and not wanted and more:
                return None, "long", None                      # the answer itself is what the owner asked for
            out["args"], out["answer"] = {}, to_sentence_end(str(got.get("answer") or ""))
            return out, "final answer cut to its last full sentence", None
        if field[:1] != ("args",):                            # stopped in "answer" or between two fields
            return out, "step kept, the cut-off rest dropped", None
        name = field[1] if len(field) > 1 else ""
        part = str(args.get(name, "")) if name else ""
        if action == "write_file" and args.get("path") and name in ("content", "instructions"):
            if name == "instructions":
                args["instructions"] = part[:300]
                return out, "instructions shortened", None
            if more and len(part.strip()) >= 20 and part.strip() in request:
                return None, "long", None                      # the owner dictated a long text: let the copy finish
            args.pop("content")                                # long text is the writer's job, never the JSON step's
            return out, "long text handed to the writer", None
        if action == "write_file":
            return None, generic, None
        if action == "fill_template" and name == "values" and args.get("template") and args.get("output"):
            try:
                names = list(dict.fromkeys(re.findall(r"\{\{(\w+)\}\}", self.tools.read_file(str(args["template"])))))
            except ToolError:
                names = []
            pairs = whole_pairs(part)
            if names and all(k in pairs for k in names):
                args["values"] = "; ".join(f"{k}={pairs[k]}" for k in names)
                return out, "values kept, the runaway rest dropped", None
            how = ((f" The template has exactly these fields: {', '.join(names)}. Call fill_template again with one "
                    "SHORT value for each (a few words from the request): " + "; ".join(k + "=..." for k in names) + ".")
                   if names else " Call fill_template again; every value must be a few words.")
            return None, NOTE + ' was cut off inside "values": it was far too long.' + how + ")", action
        return None, (NOTE + f' was cut off inside "{name or "args"}": it was far too long. Reply again with ONE short '
                      "JSON step; every value must be short.)"), action

    def _loop(self, request: str) -> Result:
        turns = [("user", f"(Today is {date.today().isoformat()}. {self._files_note()}) {request}")]
        res = Result("brain", False, "")
        actions = [a for a in self.actions if a != "fill_template" or "template" in request.lower()]
        sch = schema(actions)
        last_failed = None
        sources, written = [request], {}     # what was read / written in this task (for contracts)
        read, nudged = set(), False
        done_calls, reads_since_write, final_refusals, idle_refused = set(), 0, 0, False
        wanted = self._outputs(request)            # files the request asks for (must exist before "final")
        bad_replies, long_reply, banned, last_bad = 0, False, None, None
        for _ in range(config.MAX_BRAIN_STEPS):
            c, salvaged = None, None
            n, long_reply = (ANSWER_TOKENS if long_reply else STEP_TOKENS), False
            try:
                c = self.brain.complete(chat_prompt(self.brain_sys, turns), n,
                                        schema([a for a in actions if a != banned]) if banned else sch)
                res.prompt_tokens += c.prompt_tokens
                res.gen_tokens += c.gen_tokens
                out = json.loads(c.text)
                if not isinstance(out, dict):
                    raise ValueError("reply is not a JSON object")
            except ContextOverflow as e:
                # the conversation outgrew the window: shorten the older tool results (the newest keeps its text), ask again
                cut = [i for i, (role, text) in enumerate(turns[:-1]) if role == "user" and text.startswith("Result: ") and len(text) > 300]
                if not cut or bad_replies >= 2:
                    res.answer = f"brain error: {e}"
                    return res
                bad_replies += 1
                for i in cut:
                    turns[i] = (turns[i][0], turns[i][1][:300] + " [cut]")
                res.notes.append(f"the conversation did not fit the window ({e.prompt_tokens} tokens); older tool results were cut")
                continue
            except Exception as e:
                # Daily-10 v0.5 T5b: one cut-off reply ended the whole task, so v0.6 asked again. v0.6 T5b: the 8B is
                # deterministic, so asking again brought the same runaway "values" string three times (1,382 s).
                # Now: use what the cut reply had already said; if that is not enough, every new attempt differs
                # from the one before (a note that names the field and the template's names, then without that tool).
                out, note, runaway = self._mend(c.text if c else "", request, wanted, n)
                if out is None and note == "long":
                    long_reply = True                # a long answer or dictated text: once more, with room for it
                    res.steps.append({"action": "(reply cut off, asked again with more room)", "args": {}, "gen": c.gen_tokens, "s": c.seconds})
                    continue
                if out is None:
                    bad_replies += 1
                    same = c is not None and last_bad == c.text       # c is None: the engine failed, not the model
                    last_bad = c.text if c is not None else None
                    if bad_replies > 2 or (same and not runaway):
                        res.answer = f"brain error: {e}"
                        return res
                    res.steps.append({"action": "(bad reply, asked again)", "args": {}, "answer": str(e)[:80],
                                      **({"gen": c.gen_tokens, "s": c.seconds} if c is not None else {})})
                    if same:                         # the same runaway twice: the next attempt may not use that tool
                        banned = runaway
                        note = note[:-1] + (f" Do not use {runaway} now: do this step another way (to make a file, "
                                            "read what you need with read_file, then use write_file with a short "
                                            "'instructions' field and no 'content').)")
                    if turns and turns[-1][0] == "user" and turns[-1][1].startswith(NOTE):
                        turns.pop()
                    turns.append(("user", note))
                    continue
                salvaged = note
            banned, last_bad = None, None
            if turns[-1][0] == "user" and turns[-1][1].startswith(NOTE):
                turns.pop()          # the note did its job; keep the conversation clean
            if out.get("action") == "fill_template" and isinstance(out.get("args"), dict):
                out["args"]["values"] = keep_number_format(str(out["args"].get("values", "")), request)
            turns.append(("assistant", json.dumps(out, ensure_ascii=False)))
            res.steps.append({"action": out.get("action"),
                              "args": {k: (str(v)[:60] + ("..." if len(str(v)) > 60 else "")) for k, v in (out.get("args") or {}).items()},
                              "answer": str(out.get("answer", ""))[:80], "gen": c.gen_tokens, "s": c.seconds,
                              **({"salvaged": salvaged} if salvaged else {})})
            if out.get("action") == "final":
                missing = [p for p in wanted if p.replace("\\", "/") not in written]
                if missing and final_refusals < 2:
                    # Fresh-12 F7: read both files, then said "done" with nothing written
                    final_refusals += 1
                    obs = ("Not done yet: the task asks for " + ", ".join(missing) + " and it has not been "
                           "written. Write it now with write_file.")
                    res.steps[-1]["result"] = obs[:100]
                    turns.append(("user", "Result: " + obs))
                    continue
                if not res.trace and not idle_refused and ACTION_VERB.search(request):
                    # T10a: "tabs opened" said with no open_url ever called: an action request needs its tool, asked once
                    idle_refused = True
                    obs = ("Not done yet: no tool has been used, so nothing has happened. Call the tool that does what the "
                           "task asks (open_url, write_file, shell, ...), then use final.")
                    res.steps[-1]["result"] = obs[:100]
                    turns.append(("user", "Result: " + obs))
                    continue
                res.ok, res.answer = True, out.get("answer", "")
                return res
            step = {"tool": out.get("action"), "args": out.get("args") or {}}
            key = json.dumps(step, sort_keys=True)
            unread = [] if nudged else self._unread_inputs(request, step, read, written, sources)
            if step == last_failed:   # repeat guard: never run the same failed call twice
                obs = ("ERROR: you already tried exactly this and it failed. Do something different "
                       "(for new text use write_file).")
            elif key in done_calls and step["tool"] in ("read_file", "list_dir", "web_read"):
                # Fresh-12 F2: read the same file 5x and never wrote
                obs = ("You already did exactly this; its result is above. Do not repeat it. Next: "
                       + ("write " + ", ".join(p for p in wanted if p not in written) if wanted else "the next step")
                       + ".")
            elif unread:
                # reply/report about to be written without reading files that may hold the facts
                # (Daily-10 T9a invented the campaign status): one reminder per task, then it's the brain's call
                nudged = True
                obs = ("Not written yet. You have NOT read: " + ", ".join(unread) + ". If any may hold facts "
                       "this text needs (status, numbers, dates, names), read it first with read_file; "
                       "otherwise call write_file again.")
            else:
                try:
                    if step["tool"] == "write_file" and "content" not in step["args"]:
                        obs, step = self._write(request, step, sources, written, res)
                    else:
                        obs = self.tools.run(step["tool"], step["args"])
                    if step["tool"] in ("read_file", "web_read"):
                        sources.append(obs)
                        read.add(str(step["args"].get("path", "")).replace("\\", "/"))
                    if step["tool"] == "write_file":
                        written[str(step["args"].get("path", "")).replace("\\", "/")] = str(step["args"].get("content", ""))
                    if step["tool"] == "fill_template":
                        written[str(step["args"].get("output", "")).replace("\\", "/")] = ""
                    res.trace.append(step)
                    last_failed = None
                    done_calls.add(key)
                    if step["tool"] in ("read_file", "list_dir", "web_read"):
                        reads_since_write += 1
                        if reads_since_write >= 3 and [p for p in wanted if p not in written]:
                            # Fresh-12 F8/F9: wandered into unrelated files until out of steps
                            obs += ("\n(Atlas: you have read enough. Write " +
                                    ", ".join(p for p in wanted if p not in written) + " now.)")
                    else:
                        reads_since_write = 0
                except ToolError as e:
                    obs = f"ERROR: {e}"
                    last_failed = step
                except Exception as e:           # the engine failed inside the writer: a step result, never a crash
                    obs = f"ERROR: the writer failed ({type(e).__name__}: {str(e)[:150]}). Tell the owner; do not retry the same call."
                    last_failed = step
            res.steps[-1]["result"] = obs[:100]
            turns.append(("user", "Result: " + obs[:config.OBSERVATION_LIMIT]))
        res.ok = bool(wanted) and all(p.replace("\\", "/") in written for p in wanted)      # every wanted file is on disk: not a failure
        res.answer = "stopped: too many steps" + (" (every file asked for was written)" if res.ok else "")
        return res

    # ---------- v0.7 C1: fast path (Atlas plans the reading, the model only writes) ----------
    def _log_call(self, res, kind, c, n):
        calls = getattr(res, "calls", None)
        if calls is not None:
            calls.append({"kind": kind, "read": c.prompt_tokens, "gen": c.gen_tokens, "s": c.seconds,
                          "hit_limit": c.hit(n)})

    def _call(self, res, kind, prompt, n, schema=None):
        """One model call for the new paths: counts the tokens and keeps a row in res.calls."""
        c = self.brain.complete(prompt, n, schema)
        res.prompt_tokens += c.prompt_tokens
        res.gen_tokens += c.gen_tokens
        self._log_call(res, kind, c, n)
        return c

    @staticmethod
    def _shown(sources, whole=None, budget=None, named=()):
        """Every material the way a prompt shows it. With a `budget` (tokens, from the engine's real window): nothing is cut
        while the whole fits, then the files the request did not name are cut before the ones it named. Without one (window
        unknown) each is cut by cost, not by characters: 3,000 Japanese characters are about 3,000 tokens, not 700, and the
        file that is being edited (`whole`) may be twice as long as the others.
        Order (round 2, so that the server can re-use its reading): the files, SORTED BY PATH, then the computed sheets
        (rows, figures). Only the files are cut against the budget, so a sheet that is added later never changes how a
        file is shown: every call of a task shows the same file text, byte for byte."""
        mats = sources[1:]
        files = sorted((m for m in mats if FILE_HEAD.match(m)), key=lambda m: FILE_HEAD.match(m).group(1))
        sheets = [m for m in mats if not FILE_HEAD.match(m)]
        if budget:
            return plan.fit_tokens(files, budget, set(named) | ({whole} if whole else set())) + [plan._cut(m, plan.room(m)) for m in sheets]
        return [plan._cut(m, 6000 if whole and m.startswith(f"[file: {whole}]") else plan.room(m)) for m in files + sheets]

    @staticmethod
    def _task_block(request, sources, whole=None, budget=None, examples=""):
        """The user turn of every writer-side prompt, up to and including the request: materials first (sorted by path), then
        "Task: <request>". The step-specific question follows it, always last. The server re-uses its reading only for a
        prompt that begins character for character the same, so this text is built in exactly one place."""
        mats = Atlas._materials_text(request, sources, whole, budget)
        return (mats + "\n\n" if mats else "") + (examples + "\n\n" if examples else "") + f"Task: {request}"

    @staticmethod
    def _materials_text(request, sources, whole=None, budget=None):
        named = {m.group(1) for m in PATH.finditer(request)}
        return "\n\n".join(f"--- material {i + 1} ---\n{s}" for i, s in enumerate(Atlas._shown(sources, whole, budget, named)))

    # ---------- feature "cache" (atlas/cache.py) ----------
    def _fp(self) -> str:
        f = getattr(self.brain, "fingerprint", None)
        try:
            return f() if f else ""
        except Exception:
            return ""

    def _file_deps(self, sources):
        """[(absolute path, content hash)] of the files named in "[file: name]" materials (what a cache row contains)."""
        deps = []
        for src in sources[1:]:
            m = FILE_HEAD.match(src)
            if m:
                path = Path(self.tools.workspace) / m.group(1)
                h = self.cache.file_sha(path)
                if h:
                    deps.append((str(path), h))
        return deps

    def _call_facts(self, res, kind, prompt, n, schema, extractor, request, sources, usable, extra=""):
        """Like _call, but an extraction (ledger facts, figures formulas, rows choice) that was made before for the same
        materials, request and engine is taken from the cache. Only a reply that `usable(text)` accepts is stored."""
        if self.cache is None:
            return self._call(res, kind, prompt, n, schema)
        key = cache_mod.facts_key(extractor, "1", "\n\n".join(sources[1:]), request, extra)
        row = None
        try:
            row = self.cache.get("facts", key, self._fp())
        except Exception as e:
            res.notes.append(f"cache lookup skipped ({type(e).__name__}: {str(e)[:60]})")
        if row:
            self.cache.hit(row)
            res.notes.append(f"{kind}: reused from the cache (saved about {row['seconds']:.0f} s)")
            return Completion(row["value"], 0, 0, 0.0)
        c = self._call(res, kind, prompt, n, schema)
        try:
            if usable(c.text):
                self.cache.put("facts", key, self._fp(), value=c.text, deps=self._file_deps(sources), seconds=c.seconds)
        except Exception as e:
            res.notes.append(f"cache store skipped ({type(e).__name__}: {str(e)[:60]})")
        return c

    def _prime_materials(self, request, sources, res):
        """Slot 0 should already hold [system + materials] when the first writer call arrives: loaded from the cache or read
        once and saved. Skipped (with a note) when the engine cannot do it."""
        eng = self.brain
        if self.cache is None or not all(hasattr(eng, a) for a in ("fingerprint", "read_prefix", "save_slot", "restore_slot")):
            return
        mats = self._materials_text(request, sources, None, self._budget())
        if not mats:
            return
        try:
            note = cache_mod.prime_prefix(self.cache, eng, self.writer_prefix() + mats + "\n\n", self._file_deps(sources))
        except Exception as e:                     # a ContextOverflow, an engine error: the prompt is read the normal way
            note = f"prefix cache skipped ({type(e).__name__}: {str(e)[:80]})"
        res.notes.append(note)

    def _go_on(self, prompt, c, budget, res, path):
        """Code cut off by the token limit but NOT looping: one more call carries on from where it stopped (the read
        text is reused, so only the new words cost time). Fresh-C C1-04 (step 3): a 4,084-character file stopped mid-string
        at 900 tokens and scored 0/14. A loop is left to the repair, which says what happened. -> merged Completion."""
        if not c.hit(budget) or runaway(c.text) or c.truncated:
            return c
        try:
            more = self.brain.complete(prompt + c.text, budget)
        except Exception as e:                        # optional: the part in hand is never lost
            res.notes.append(f"continuing {path} skipped ({type(e).__name__}: {str(e)[:80]})")
            return c
        res.notes.append(f"{path}: cut off at the limit, continued ({more.gen_tokens} more tokens)")
        return Completion(c.text + more.text, c.prompt_tokens + more.prompt_tokens, c.gen_tokens + more.gen_tokens,
                          c.seconds + more.seconds, more.timings, more.stop_type, more.truncated,
                          more.tokens_evaluated, c.n_predict + (more.n_predict or budget))

    def _budget(self, gen=None):
        """Tokens the materials of a writer prompt may cost: the window of one slot (-c / -np), less 10 % margin, the system
        prompt and what the answer may take. None when the engine does not say how large its window is."""
        slot = getattr(self.brain, "slot_ctx", lambda: None)()
        if not slot:
            return None
        return max(300, int(slot * 0.9 - plan.tokens(self.WRITER_SYSTEM) - (gen or config.WRITE_TOKENS)) - self._cut)

    @staticmethod
    def _optional(res, what, fn, default):
        """A planning call that does not fit the window is skipped (the writer still has the materials)."""
        try:
            return fn()
        except ContextOverflow as e:
            res.notes.append(f"{what} skipped: {e}")
            return default

    def _trim_after(self, e, prompt, res, what) -> None:
        """A ContextOverflow: cut more from the materials of every later prompt of this task. The engine's count is in its
        own tokens, the budget is in estimated ones, so the cut is scaled by the ratio between the two."""
        ratio = plan.tokens(prompt) / max(1, e.prompt_tokens)
        self._cut += int((e.over + 64) * min(1.0, ratio)) + 1
        res.notes.append(f"{what}: the prompt did not fit the window ({e.prompt_tokens} + {e.n_predict} of {e.ctx} tokens); "
                         f"the materials were cut by about {self._cut} more tokens and the call was repeated")

    def _tb(self, request, sources, whole=None):
        return self._task_block(request, sources, whole, self._budget())

    def _sh(self, sources):
        return self._shown(sources, None, self._budget(), {m.group(1) for m in PATH.finditer(sources[0])})

    # The first wording gave kinds of facts as examples ("prices, dates, numbers, sign-ups, availability, rules ...") and
    # allowed 3 files. First real run (Qwen3-4B, Fresh-12 F4): the model chose exactly the files named like the examples
    # (price_list_2026.md, availability.md, workshop_signups.csv), not the launch plan, and always filled all 3 places.
    # Now the question says what THIS task's text has to contain, in the request's own words, and nothing else.
    # The second wording ("list a file only if its name or first line shows it is about this very subject ... most
    # tasks need one file or none") was run on the 8B: it listed no file at all, twice (Daily-10 T9a, Fresh-12 F4), and
    # both texts were written with invented figures. An empty list was also the shortest reply the format allowed.
    # Now the model has to name a file or say "none" in so many words, and "none" has a stated condition.
    PICK_TEXT = ("(Atlas planning step: do not write the text yet.) {need}\nOther files in the folder, each with its "
                 "first line:\n{listing}\nWhich of these files is most likely to hold what the text needs and the "
                 "material above does not give? Answer with its name, or with two names if two files are needed. "
                 "Answer \"none\" only if no file here could hold it.")

    def _pick(self, request, sources, cands, res):
        names = [n for n, _ in cands]
        listing = "\n".join(f"- {n} \u2014 {first}" for n, first in cands)
        need = []
        asked = must_include(request)
        if asked:
            need.append("The text must contain: " + "; ".join(asked) + ".")
        if re.search(r"\b(reply|replies|respond|answers?|questions?)\b", request, re.I):
            need.append("The text must answer the questions asked in the material above.")
        if not need:
            need.append("The task does not name the file that holds its facts.")
        sch = {"type": "object", "properties": {"files": {"type": "array", "minItems": 1, "maxItems": 2,
               "items": {"type": "string", "enum": names + ["none"]}}}, "required": ["files"]}
        prompt = chat_prompt(self.WRITER_SYSTEM, [("user", self._tb(request, sources) + "\n\n"
                                                   + self.PICK_TEXT.format(need=" ".join(need), listing=listing))])
        c = self._call(res, "pick", prompt, 60, sch)
        try:
            got = json.loads(c.text).get("files", [])
        except Exception:
            got = []
        picked = [n for n in dict.fromkeys(got) if n in names][:2]
        res.steps.append({"action": "pick", "offered": len(names), "picked": picked, "s": c.seconds})
        return picked

    def _figures(self, request, sources, res, texts):
        """C3: -> (sheet text or "", {name: (formula, value)}). Only when the request asks for figures: the digest of
        every CSV is counted by code from the whole file (never from the cut copy the writer sees), and the model is
        asked for formulas. A request that asks for no figure gets no sheet: its column sums, marked "exact, use them
        as they are", would invite wrong numbers (Fresh F6 "last month's numbers": the sheet said "sum 34", the right
        figure is November's 14; F9: "sum 283,000" next to the one invoice of 88,000; both tasks passed before)."""
        if not figures_mod.NEEDS.search(request):
            return "", {}
        lines = figures_mod.digests(texts)
        today = date.today()
        ask = figures_mod.FIGURES_TEXT.format(date=today.isoformat(), weekday=today.strftime("%A"))
        counted = ("Counted by Atlas from the tables (exact):\n" + "\n".join(lines) + "\n\n") if lines else ""
        user = self._tb(request, sources) + "\n\n" + counted + ask
        c = self._call_facts(res, "figures", chat_prompt(self.WRITER_SYSTEM, [("user", user)]), figures_mod.FIGURES_TOKENS, None,
                             "figures-formulas", request, sources, lambda t: bool(figures_mod.calc(t, today, [])))
        seen = []
        calculated = figures_mod.calc(c.text, today, seen)
        step = {"action": "figures", "lines": len(calculated), "s": c.seconds}
        if not seen and figures_mod.ARITHMETIC.search(c.text):
            # arithmetic was written, and not one line of it could be read (Fresh-12 F8 on the 8B): ask once for the
            # strict form. What the model wrote stays in the run's record, so the next format can be taught to `calc`.
            step["unread"] = c.text.strip()[:600]
            again = chat_prompt(self.WRITER_SYSTEM, [("user", user), ("assistant", c.text.strip()[:2000]),
                                                     ("user", figures_mod.AGAIN_TEXT)])
            try:
                c2 = self._call(res, "figures", again, 200)
                calculated = figures_mod.calc(c2.text, today)
                step.update(lines=len(calculated), again=True, s=round(c.seconds + c2.seconds, 1))
            except Exception as e:                    # optional: without figures the writer still has the material
                res.notes.append(f"second figures call skipped ({type(e).__name__}: {str(e)[:80]})")
        res.steps.append(step)
        return figures_mod.sheet(lines, calculated), calculated

    def _ledger(self, request, path, outs, sources, res, contract):
        """Fact ledger for one output file: what the request makes certain (by code) plus the source facts the model says
        the text needs, kept only when their value really appears in the request or the sources."""
        led = ledger_mod.from_request(request, path, outs, sources[1:])
        if contract.is_code or contract.is_data or not sources[1:]:
            return led                       # code: names and values from the request only; data: no extra model call
        try:
            ask = ledger_mod.FACTS_TEXT.format(path=path)
            prompt = chat_prompt(self.WRITER_SYSTEM, [("user", self._tb(request, sources) + "\n\n" + ask)])
            c = self._call_facts(res, "ledger", prompt, ledger_mod.LEDGER_TOKENS, ledger_mod.FACTS_SCHEMA, "ledger-facts", request,
                                 sources, lambda t: bool(ledger_mod.parse_reply(t, salvage)), extra=path)
            ledger_mod.add_facts(led, request, sources[1:], ledger_mod.parse_reply(c.text, salvage))
        except Exception as e:               # optional: the by-code items still work
            led.brain_error = f"{type(e).__name__}: {str(e)[:80]}"
            res.notes.append(f"ledger call for {path} skipped ({led.brain_error})")
        return led

    def _fast(self, request):
        """Returns a Result, or None when the request does not have the "read these, write those" shape."""
        outs = self._outputs(request)
        if not outs or plan.NOT_FAST.search(request):
            return None
        named = {m.group(1) for m in PATH.finditer(request)}
        made = self.memory.written()
        # what Atlas wrote itself (registry) and the out/ folder are not sources, unless the request names that file
        files = plan.scan(Path(self.tools.workspace), skip=lambda n: n not in named and (n in made or n.startswith("out/")))
        if plan.missing_input(request, files):
            return None                                           # let the loop report the missing file
        chosen, why = plan.resolve(request, files, outs)
        if any("{{" in files[n] for n in chosen):
            return None                                           # a template: the loop has fill_template
        res, sources, written, texts = Result("brain", False, ""), [request], {}, {}

        def read(n, reason):                                      # through the tool: same safety rules, same trace as the loop
            texts[n] = self.tools.run("read_file", {"path": n})
            sources.append(f"[file: {n}]\n" + texts[n])
            res.trace.append({"tool": "read_file", "args": {"path": n}})
            res.steps.append({"action": "read_file(plan)", "args": {"path": n}, "why": reason})
        for n in chosen:
            read(n, why[n])
        is_code = all(o.lower().endswith(plan.CODE_EXT) for o in outs)
        if not is_code and plan.needs_pick(request, chosen):
            # 1. by code: a file with a line that says what the text needs (a question of the message, a thing the
            #    request says to mention) is read without asking the model
            parts = plan.wanted(request, must_include(request), [texts[n] for n in chosen])
            every = [n for n, _ in plan.candidates(request, files, chosen, outs, limit=len(files))]
            found = plan.evidence(parts, files, every)
            for n, line in found:
                read(n, "has the line: " + line[:80])
            for n in plan.referenced([n for n, _ in found], files, list(texts)):
                read(n, "named inside another chosen file")
            # 2. by the model: only when code found no such file, or the files found leave a part unanswered
            if not found or not plan.covered(parts, [texts[n] for n, _ in found]):
                cands = [c for c in plan.candidates(request, files, chosen, outs) if c[0] not in texts]
                picked = self._optional(res, "file pick", lambda: self._pick(request, sources, cands, res), []) if cands else []
                for n in picked + plan.referenced(picked, files, list(texts) + picked):
                    read(n, "picked")
        if not is_code:
            budget = self._budget()
            sources[1:] = (plan.fit_tokens(sources[1:], budget, {m.group(1) for m in PATH.finditer(request)}) if budget
                           else plan.fit(sources[1:], named={m.group(1) for m in PATH.finditer(request)}))
        self._prime_materials(request, sources, res)
        ctx = self._piece_context(request, texts) if self.cache is not None else None
        by_code, rows_sheet = {}, ""
        if not is_code and "rows" in self.features:               # data by code: the model only chooses, code computes
            rows_sheet, by_code = self._optional(res, "rows", lambda: self._rows(request, texts, outs, res), ("", {}))
            if rows_sheet:
                sources.append(rows_sheet)
                res.notes.append(rows_sheet)
        figures = {}
        if not is_code and "figures" in self.features and not rows_sheet:            # C3: counts and sums by code; the sheet is the last source
            figs_sheet, figures = self._optional(res, "figures", lambda: self._figures(request, sources, res, texts), ("", {}))
            if figs_sheet:
                sources.append(figs_sheet)
                res.notes.append(figs_sheet)                      # the owner can check every formula
        x_first = lambda p: 0 if {"x", "twitter", "tweet"} & set(re.split(r"[_\-./ ]+", p.lower())) else 1
        problems, failed = [], []
        self._esc_queue = [] if "escalate" in self.features else None
        try:
            self._write_outputs(request, outs, x_first, by_code, sources, written, figures, res, problems, failed, ctx)
            for path, cert in self._run_escalations(res, written):
                problems = [x for x in problems if not x.startswith(path + ":")]
                bad = [c for c in cert if c != "code: no tests were run" and not c.startswith("code: own tests disagree")]
                if bad:
                    problems.append(f"{path}: still failing: " + "; ".join(bad)[-180:])
        finally:
            self._esc_queue = None
        self._store_pieces(request, ctx, written, res, by_code)
        self._store_cases(request, written, res, by_code, ctx)
        res.ok = not failed
        res.answer = (("Wrote " + ", ".join(o for o in outs if o in written) + "." if written else "Nothing was written.")
                      + (" NOT written: " + "; ".join(failed) + "." if failed else "")
                      + (" Please check: " + " | ".join(problems) if problems else ""))
        return res

    # ---------- feature "cache": finished pieces ----------
    def _piece_context(self, request, texts):
        """What a finished piece depends on besides its path: the request, the input files (content hashes), the feature set,
        the sampling setting, the engine and the day (texts may say 'today')."""
        inputs = {n: cache_mod.sha(t) for n, t in texts.items()}
        deps = []
        for n in texts:
            p = Path(self.tools.workspace) / n
            h = self.cache.file_sha(p)
            if h:
                deps.append((str(p), h))
        return {"inputs": inputs, "deps": deps, "from_cache": set()}

    def _piece_key(self, request, ctx, path):
        return cache_mod.piece_key(request, ctx["inputs"], self.features, self.sampling + "|" + self._fp(), path, date.today().isoformat())

    def _piece_hit(self, request, ctx, path, written, res):
        """-> (obs, step) when this output was written before from the same inputs and passed every check, else None."""
        if self.cache is None or ctx is None:
            return None
        try:
            row = self.cache.get("piece", self._piece_key(request, ctx, path), self._fp())
            if not row:
                return None
            val = json.loads(row["value"])
            if val.get("checks"):
                return None
            step = {"tool": "write_file", "args": {"path": path, "content": val["text"]}}
            obs = self.tools.run("write_file", step["args"]) + " (from the cache: same request and files, every check had passed)"
            self.cache.hit(row)
            ctx["from_cache"].add(path)
            res.cert[path] = []
            res.steps.append({"action": "write(cache)", "path": path, "saved_s": round(row["seconds"], 1)})
            return obs, step
        except Exception as e:
            res.notes.append(f"piece cache skipped for {path} ({type(e).__name__}: {str(e)[:60]})")
            return None

    def _store_pieces(self, request, ctx, written, res, by_code, approved=False):
        """After the whole task: every output whose checks all passed (or that the owner approved) is kept for next time."""
        if self.cache is None or ctx is None:
            return
        for path, text in written.items():
            if path in by_code or path in ctx["from_cache"] or not text.strip():
                continue
            checks = res.cert.get(path)
            if checks is None or (checks and not approved):
                continue
            try:
                secs = sum(c.get("s", 0) for c in res.calls if c.get("kind") != "swap")
                self.cache.put("piece", self._piece_key(request, ctx, path), self._fp(), deps=ctx["deps"], seconds=secs,
                               value=json.dumps({"text": text, "checks": list(checks)}, ensure_ascii=False))
            except Exception as e:
                res.notes.append(f"piece not cached for {path} ({type(e).__name__}: {str(e)[:60]})")

    # ---------- feature "cases": good past answers (atlas/cases.py) ----------
    def _case_candidates(self, request, contract, path, res):
        """The most similar saved good answers [(score, row)]; [] with the flag off, read errors, or nothing similar enough."""
        if self.cases is None:
            return []
        try:
            return self.cases.find(request, cases_mod.kind_of(contract, path))
        except Exception as e:
            res.notes.append(f"cases skipped ({type(e).__name__}: {str(e)[:80]})")
            return []

    def _case_examples(self, request, sources, whole, pool, hint):
        """-> (example block, ids shown). Counted against the writer budget: the room left after the materials, the request
        and the hints (plus a reserve for the step text); too little room -> examples are dropped, never materials."""
        budget = self._budget()
        room = None
        if budget:
            mats = self._materials_text(request, sources, whole, budget)
            room = budget - plan.tokens(mats) - plan.tokens(request) - plan.tokens(" ".join(hint)) - 250
            if room < 120:
                return "", []
        return cases_mod.block(pool, room)

    def _case_used(self, ids, path, res):
        try:
            self.cases.used(ids)
        except Exception as e:
            res.notes.append(f"cases: use count not saved ({type(e).__name__}: {str(e)[:60]})")
        res.notes.append(f"{path}: written with {len(ids)} worked example(s) from the case library (case ids {', '.join(map(str, ids))})")
        res.calls.append({"kind": "cases", "path": path, "ids": list(ids)})

    def _store_cases(self, request, written, res, by_code, ctx):
        """After the whole task: an output that passed every check with the certificate "Verified." joins the library."""
        if self.cases is None:
            return
        for path, text in written.items():
            flag = self._case_flags.pop(path, None)
            if flag is None or not text.strip():
                continue
            kind, why = flag
            try:
                got, cid = self.cases.add(request, path, text, kind, "checked", cert=res.cert.get(path), notes=res.notes,
                                          by_code=path in by_code, from_cache=bool(ctx and path in ctx["from_cache"]),
                                          repaired_by_8b=why == "repaired by the 8B only", ledger_ran=why != "no ledger certificate")
            except Exception as e:
                res.notes.append(f"case not saved for {path} ({type(e).__name__}: {str(e)[:60]})")
                continue
            if got == "saved":
                res.notes.append(f"{path}: saved to the case library (case {cid})")
        self._case_flags.clear()

    def _write_outputs(self, request, outs, x_first, by_code, sources, written, figures, res, problems, failed, ctx=None):
        for path in sorted(outs, key=x_first):                    # the piece with the hard limit first (Daily T2a), then request order
            others = [o for o in outs if o != path]
            note = f"Write only the text that belongs in {path}; {', '.join(others)} is written separately." if others else ""
            try:
                hit = None if path in by_code else self._piece_hit(request, ctx, path, written, res)
                if hit:
                    obs, step = hit
                elif path in by_code:
                    obs, step = self._write_rows(request, path, by_code[path], sources, outs, res)
                else:
                    obs, step = self._write(request, {"tool": "write_file", "args": {"path": path, "instructions": note}},
                                            sources, written, res, figures)
            except Exception as e:
                # Once a file is on disk the step loop must not take over: it would read that file as an input, give
                # its limits to the wrong output and ask the owner again. An owner's "no" to overwriting is final too
                # (the loop would write the whole text a second time before asking the same question).
                # (an engine error is the same: the loop would ask the same engine to write the same text again)
                failed.append(f"{path} ({e if isinstance(e, ToolError) else type(e).__name__ + ': ' + str(e)[:100]})")
                res.cert[path] = ["not written: " + (str(e) if isinstance(e, ToolError) else type(e).__name__)[:100]]
                continue
            res.trace.append(step)
            written[path] = step["args"]["content"]
            if "still failing" in obs or "still disagree" in obs:
                problems.append(f"{path}: {obs[-200:]}")

    # ---------- "rows": data tasks computed by code ----------
    def _rows(self, request, texts, outs, res):
        """-> (sheet text, {output path: content written by code}); ("", {}) when the task is not a data task or the
        model's choice is not usable (then the normal path runs)."""
        if not rows_mod.NEEDS.search(PATH.sub(" ", request)):
            return "", {}
        tabs = rows_mod.tables(texts)
        if not tabs:
            return "", {}
        ask = rows_mod.ASK.format(files=", ".join(tabs), today=date.today().isoformat())
        user = f"Tables (code reads every row):\n{rows_mod.listing(tabs)}\n\nTask: {request}\n\n{ask}"
        c = self._call_facts(res, "rows", chat_prompt(self.WRITER_SYSTEM, [("user", user)]), rows_mod.ROWS_TOKENS, rows_mod.SCHEMA,
                             "rows-choice", request, [request] + [f"[file: {n}]\n{t}" for n, t in sorted(texts.items())],
                             lambda t: bool(rows_mod.run(rows_mod.parse_reply(t, salvage), tabs, request)))
        got = rows_mod.run(rows_mod.parse_reply(c.text, salvage), tabs, request)
        norm = lambda cols: [re.sub(r"\s+", "", x).lower() for x in cols]
        cols = request_columns(request)
        if got and cols and norm(cols) != norm(got["header"]):
            got = None                                        # the request spells the header out: only the writer's path keeps it exactly
        res.steps.append({"action": "rows", "valid": bool(got), "s": c.seconds, **({"summary": got["summary"]} if got else {})})
        if not got:
            return "", {}
        one = len(outs) == 1 and bool(DATA_OUT.search(PATH.sub(" ", request)))
        data = [o for o in outs if o.lower().endswith((".csv", ".tsv", ".json")) or one]
        return rows_mod.sheet(got), {o: rows_mod.render(o, got["header"], got["rows"]) for o in data}

    def _write_rows(self, request, path, text, sources, outs, res):
        step = {"tool": "write_file", "args": {"path": path, "content": text}}
        obs = self.tools.run("write_file", step["args"]) + " (computed by code from the table)"
        bad = form_mod.check(text, path, request, sources[1:], outs, csv_too=True) if "types" in self.features else []
        res.cert[path] = bad if "types" in self.features else [ledger_mod.ROWS_NOTE]      # no check ran: not "Verified"
        res.steps.append({"action": "write(rows)", "path": path, "fails": bad})
        return obs, step

    # ---------- "compile": Intelligence Compiler v1 (atlas/compiler.py) ----------
    def _compile_calls(self, res, jobs):
        """jobs = [(kind label, prompt, n_predict)] -> Completions. At the same time in separate slots when the engine has
        them (complete_parallel and more than one slot), else one after the other. Every call is logged as compile:<label>."""
        eng = self.brain
        outs = None
        if len(jobs) > 1 and hasattr(eng, "complete_parallel") and 1 < config.TOURNAMENT_K and len(jobs) <= config.TOURNAMENT_K:
            try:
                outs = eng.complete_parallel([j[1] for j in jobs], [j[2] for j in jobs])
            except Exception as e:
                res.notes.append(f"parallel sections skipped ({type(e).__name__}: {str(e)[:80]}); writing them one by one")
        if outs is None:
            outs = [self.brain.complete(j[1], j[2]) for j in jobs]
        for (label, _, n), c in zip(jobs, outs):
            res.prompt_tokens += c.prompt_tokens
            res.gen_tokens += c.gen_tokens
            self._log_call(res, "compile:" + label, c, n)
        return outs

    def _compile(self, request, path, contract, led, sources, res, full_check):
        """Text by plan: CODE writes what code can write, the AI only the blanks. -> {"completion", "key", "secs", "recipe"}
        for a text that is ready for the normal checks, or None (reason in the step record) when the normal path must run."""
        t0 = time.time()
        info = {"action": "compile", "path": path}

        def stop(why):
            info.update(fallback=why, s=round(time.time() - t0, 1))
            res.steps.append(info)
            return None
        if CJK.search(request):
            return stop("not an English request")
        kind = comp_mod.detect_kind(request, path)
        items = list(led.items) if led else []
        signoff = comp_mod.signoff_name(request, items)
        who = contract.who
        key = comp_mod.shape_key(kind, request)
        hint = comp_mod.PlanCache(self.plans_path).get(key)
        secs = comp_mod.plan_for(kind, request, who, contract.need_subject, signoff, comp_mod.named_headings(request),
                                 comp_mod.posts_asked(contract, led), hint)
        hit = bool(hint) and [s.key for s in secs] == [p.get("key") for p in hint if isinstance(p, dict)]
        ai = [s for s in secs if s.label != "CODE"]
        if not ai:
            return stop("no section for the AI")
        mat = sources[1:]
        comp_mod.assign_facts(secs, items, mat, who, signoff, path)
        owner = {i: s.key for s in secs for i in s.facts}
        total = comp_mod.target_words(contract, kind)
        words = comp_mod.split_words(secs, total)
        fixed_chars = sum(len(s.text) for s in secs if s.label == "CODE")
        whole = sum(s.share for s in ai) or 1.0
        prefix = f"Task: {request}\n\n"          # the same for every section: the server reads it once
        private = [h for h in contract.hints() if h.startswith("The material marks")]

        def job(sec, n_words, extra=""):
            cap = ""
            if contract.limit:
                cap = f" At most {max(20, int((contract.limit - fixed_chars) * sec.share / whole) - 5)} characters."
            elif getattr(contract, "post_cap", None):
                cap = f" At most {contract.post_cap - 10} characters."
            facts = comp_mod.slice_for(sec, items, mat, request)
            if not facts:
                lines = (self._sh(sources) if sec.main else comp_mod.top_lines(sec.purpose, request, mat))
                facts = ("Material:\n" + "\n\n".join(lines)) if lines else ""
            musts = [items[i].label for i in sec.facts if items[i].kind != "code"]
            counts = ("; ".join(c.label for c in led.counts) if led and sec.main else "")
            user = (prefix + f"You are writing ONE part of a larger text (this part is '{sec.key}'). Atlas writes or adds the other "
                    f"parts ({', '.join(x.key for x in secs if x is not sec)}): do not write them.\n"
                    f"This part: {sec.purpose}.\nWrite about {n_words} words, never more than {int(n_words * 1.3) + 5}.{cap}\n\n"
                    + (facts + "\n\n" if facts else "")
                    + ("This part must contain (write each exactly like this): " + "; ".join(musts) + ".\n" if musts else "")
                    + (f"Counts to respect: {counts}.\n" if counts else "")
                    + (" ".join(private) + "\n" if private else "")
                    + (extra + "\n" if extra else "")
                    + "Output only the text of this part: no greeting, no sign-off, no heading"
                    + (", no 'Subject:' prefix" if sec.key == "subject" else "") + ".")
            return (sec.label, chat_prompt(self.WRITER_SYSTEM, [("user", user)]), comp_mod.tokens_for(n_words))

        def run(todo):
            outs = self._compile_calls(res, [job(s, words[s.key], x) for s, x in todo])
            for (s, _), c in zip(todo, outs):
                s.text = comp_mod.clean_part(c.text, s)

        def build():
            return self._tidy(comp_mod.assemble(secs, kind, contract), path, request, contract, True, False)
        run([(s, s.extra) for s in ai])
        text = build()
        fails = full_check(text) if text.strip() else ["empty"]
        first, regen = len(fails), []
        wanted = {}
        for f in fails:
            if f.startswith("missing: "):
                lab = f[len("missing: "):]
                for i, it in enumerate(items):
                    k = owner.get(i)
                    if lab.startswith(it.label) and k in {s.key for s in ai}:
                        wanted.setdefault(k, []).append(f"The part must contain, written exactly like this: {it.label}.")
            elif re.search(r"\d+ words|too long|characters, limit", f):
                big = max(ai, key=lambda s: count_words(s.text))
                now, goal = count_words(text), total
                words[big.key] = max(10, int(words[big.key] * (goal / max(now, 1)) * (0.9 if now > goal else 1.0)))
                wanted.setdefault(big.key, []).append("Your last version had the wrong length: follow the word count exactly.")
        if wanted and text.strip():
            keep = {s.key: s.text for s in ai}
            regen = list(wanted)
            run([(s, " ".join(wanted[s.key])) for s in ai if s.key in wanted])
            new_text = build()
            new_fails = full_check(new_text) if new_text.strip() else ["empty"]
            if len(new_fails) <= len(fails):
                text, fails = new_text, new_fails
            else:
                for s in ai:
                    s.text = keep[s.key]
        info.update(recipe=kind, key=key, cache_hit=hit, sections=[{"key": s.key, "label": s.label, "facts": len(s.facts),
                    **({"words": words[s.key]} if s.label != "CODE" else {})} for s in secs],
                    facts=len(items), regenerated=regen, fails_first=first, fails=fails)
        if not text.strip() or len(fails) > 2:      # more than the normal path typically leaves: one clean write the old way
            return stop(f"{len(fails)} checks still failing after the compiled draft"
                        + (f" (sections rewritten: {', '.join(regen)})" if regen else "")) or None
        info.update(s=round(time.time() - t0, 1))
        res.steps.append(info)
        return {"completion": Completion(text, 0, 0, info["s"]), "key": key, "secs": secs, "recipe": info}

    # ---------- "escalate": the 8B as backup (by swap: atlas/swap.py) ----------
    def _big_path(self):
        """The 8B's model file; raises with the reason when it cannot be used."""
        path = config.big_model()
        if not path.exists():
            raise FileNotFoundError(f"8B model file not found: {path}")
        if getattr(self.brain, "model", None) == path:
            raise RuntimeError("the main brain is already the 8B")
        return path

    def _big_engine(self):
        """Resident mode (ATLAS_BIG_MODE=resident) only: the 8B next to the 4B, built on first use, processor only. None (with
        the reason in self._big_why) when it cannot be used; asked only once."""
        if self._big is None and not self._big_why:
            try:
                path = self._big_path()
                free, need = free_ram_gb(), path.stat().st_size / 1e9 + float(os.environ.get("ATLAS_BIG_MIN_FREE_GB", "1.0"))
                if free is not None and free < need:
                    raise MemoryError(f"not enough free memory: {free:.1f} GB free, {need:.1f} GB needed")
                self._big = Engine("escalate", path, config.BIG_PORT, config.big_args(on_card=False))
            except Exception as e:
                self._big_why = f"{type(e).__name__}: {str(e)[:140]}"
        return self._big

    def _escalate_one(self, res, prompt, n):
        """One call to a resident (or injected) 8B, logged as kind "escalate"; None when it cannot be used."""
        eng = self._big_engine()
        if eng is None:
            return None
        try:
            c = eng.complete(prompt, n)
        except Exception as e:
            self._big_why = f"{type(e).__name__}: {str(e)[:140]}"
            self._big = None
            return None
        res.prompt_tokens += c.prompt_tokens
        res.gen_tokens += c.gen_tokens
        self._log_call(res, "escalate", c, n)
        return c

    def _escalate_batch(self, res, jobs):
        """jobs = [(prompt, n_predict)] -> one Completion (or None) each. With an injected or resident 8B: one call after the
        other. Otherwise ONE swap for all of them (save the 4B's reading, stop 4B + reflex, run the 8B on card + processor,
        stop it, start the 4B again, load its reading back); the timings go to res.calls (kind "swap") and res.notes."""
        if self._big is not None or config.BIG_MODE == "resident":
            return [self._escalate_one(res, p, n) for p, n in jobs]
        try:
            path = self._big_path()
        except Exception as e:
            self._big_why = f"{type(e).__name__}: {str(e)[:140]}"
            return [None] * len(jobs)
        swapper = Swapper(self.brain, self.reflex, path, config.big_args(on_card=True))
        guard = BigGuard()
        results, rep = swapper.run([(lambda big, p=p, n=n: guard(big, p, n)) for p, n in jobs])
        total = round(rep.swap_out_s + rep.load_s + rep.run_s + rep.swap_back_s, 2)
        res.calls.append({"kind": "swap", "read": 0, "gen": 0, "s": total, "hit_limit": False, **rep.timings(),
                          "ok": rep.ok, "slot_restored": rep.slot_restored})
        res.notes.append(f"8B swap for {len(jobs)} escalation(s): swap_out_s={rep.swap_out_s} load_s={rep.load_s} "
                         f"run_s={rep.run_s} swap_back_s={rep.swap_back_s}"
                         + (f"; {rep.note}" if rep.note else "") + "".join(f"; {x}" for x in rep.notes))
        for c, (_, n) in zip(results, jobs):
            if c is not None:
                res.prompt_tokens += c.prompt_tokens
                res.gen_tokens += c.gen_tokens
                self._log_call(res, "escalate", c, n)
        if not rep.ok:
            self._big_why = rep.note or "swap failed"
        elif any(c is None for c in results):
            self._big_why = next((x for x in rep.notes if x.startswith("escalation")), "the 8B did not answer")
        return results

    def _escalate_call(self, res, prompt, n):
        """One escalation, logged as kind "escalate"; None when it cannot be used (reason in self._big_why)."""
        return self._escalate_batch(res, [(prompt, n)])[0]

    def _run_escalations(self, res, written):
        """The escalations collected while the task's files were written, in one swap. Returns [(path, certificate)] for the
        files where the 8B's version was kept."""
        queue, self._esc_queue = self._esc_queue or [], None
        if not queue:
            return []
        changed = []
        for p, c in zip(queue, self._escalate_batch(res, [(q["prompt"], q["n"]) for q in queue])):
            p["apply"](c)
            best, fails, cert, tested, checks = p["get"]()
            step = p["step"]
            step["fails"] = list(fails)
            step["self_test"] = "skipped" if tested is None else ("pass" if not tested else "fail")
            if p["esc"].get("kept") == "8b":
                self.tools._safe(p["path"]).write_text(best, encoding="utf-8")     # Atlas's own file, written a moment ago
                p["new_step"]["args"]["content"] = best
                written[p["path"]] = best
                res.cert[p["path"]] = cert
                changed.append((p["path"], cert))
        return changed

    # ---------- two-channel writing + best-of-K contract tournament ----------
    WRITER_SYSTEM = ("You are Atlas's writer. Output ONLY the final text of the file: no preamble, no notes, "
                     "no code fences around it. Write in your own words: never copy sentences from the material. "
                     "Use only facts, names and numbers that appear in the material or the task; if something "
                     "needed is unknown, write [owner: fill in]. Write amounts exactly as the material writes them "
                     "(keep currency symbols and commas, e.g. $4,000). Follow every length limit exactly.")

    def _write(self, request, step, sources, written, res, figures=None):
        """The brain chose a file and described it; the text itself is written as plain text (never
        squeezed through JSON), K candidates at once, and code checks pick the best."""
        args = step["args"]
        path = str(args.get("path", "")).strip()
        if not path:
            raise ToolError("write_file needs a path")
        limits = "limits" in self.features
        # C4: every file this request makes (the ones already written no longer "don't exist yet", so add them back)
        outs = list(dict.fromkeys([*written, path, *self._outputs(request)])) if limits else None
        contract = Contract(request, path, sources[1:] or [], written, outs)
        budget = contract.tokens(config.WRITE_TOKENS) if limits else config.WRITE_TOKENS
        hint = []
        if contract.limit:
            hint.append(f"It must be under {contract.limit} characters in total, including spaces.")
        if written:
            hint.append("It must be clearly different from the other texts already written: " + ", ".join(written) + ".")
        asked = must_include(request)
        if asked and not contract.is_code:
            hint.append("The task explicitly asks you to include: " + "; ".join(asked) +
                        ". Every one of these must appear in this text, with the exact figures from the material.")
        required = figures_mod.required_for(asked, figures) if figures and not contract.is_code else []
        if required:
            contract.required = required
            hint.append("State these computed figures: " + "; ".join(f"{k} = {figures_mod.show(v)}" for k, v in required) + ".")
            if any("+" in figures[k][0] for k, _ in required):
                # first real run (Qwen3-4B, Fresh-12 F8): a quote with the right subtotal, tax and total, and none of
                # the item prices they are made of
                hint.append("Where a figure is a sum, first list the items it is made of with their amounts, then the figure.")
        led = None
        if "ledger" in self.features:
            try:
                led = self._ledger(request, path, list(dict.fromkeys([*written, path, *self._outputs(request)])),
                                   sources, res, contract)
            except Exception as e:
                res.notes.append(f"ledger for {path} skipped ({type(e).__name__}: {str(e)[:80]})")
        if led:
            hint.append(ledger_mod.hint(led))
        gate = led if led and not contract.is_data else None      # data files: checked and reported, never rewritten
        full_check = (lambda t: contract.check(t) + ledger_mod.check(gate, t, path)) if gate else contract.check
        if "types" in self.features and not contract.is_code:     # typed steps: the form of the file, by code
            base_check, form_outs = full_check, outs or [path]
            full_check = lambda t: base_check(t) + form_mod.check(t, path, request, sources[1:], form_outs, csv_too=not limits)
        hint += contract.hints()
        if contract.is_data:
            hint.append("Output only the data itself (for CSV: the exact header asked for, then one row per item), "
                        "copying values exactly from the material.")
        if contract.is_code:
            hint.append("Output only the code.")
        else:
            if path.endswith(".md") and BULLETS.search(plan.PATH.sub(" ", request)):
                hint.append("Write each point as its own Markdown bullet line starting with '- '.")
            if contract.is_thread:
                hint.append("Write each post as its own short paragraph (under 270 characters), separated by a "
                            "blank line, with no headings or dates.")
            hint.append(f"(Today is {date.today().isoformat()}: mention a date only if the text really needs one.)")
        if "lessons" in self.features:                             # earlier mistakes of this kind, 3 at most
            try:
                note = lessons_mod.hint(self.lessons_path, request, path, contract.is_code, contract.is_data)
                if note:
                    hint.append(note)
            except Exception as e:
                res.notes.append(f"lessons skipped ({type(e).__name__}: {str(e)[:80]})")
        old = ""
        if contract.is_code and path.endswith(".py") and ("merge" in self.features or "codecheck" in self.features):
            try:
                old = self.tools.read_file(path)
            except ToolError:
                old = ""
        # C6: an existing .py file is fixed by merging: the model may write only the functions it changes (Fresh F2)
        merge = (old, codecheck.protected(request, old)) if old and "merge" in self.features else None
        whole = path if merge else None
        if merge:
            hint.append("You may output only the functions you change, each one complete from its def line to its "
                        "last line; everything you leave out stays exactly as it is.")
        chk = None
        if "codecheck" in self.features and contract.is_code and path.endswith(".py"):
            # C2: examples and rules taken from the task text, not from the model's own code (T8, F1, F2, F3)
            material = "\n\n".join(x for x in sources[1:] if not codecheck.CODE_SRC.match(x) and not (old and x.strip() == old.strip()))
            chk = codecheck.plan_checks(request, material, old)
            if not chk.empty():
                hint.append(chk.hint())
        case_pool, case_shown = self._case_candidates(request, contract, path, res), []

        def make_user():
            ex = ""
            if case_pool:                                   # feature "cases": examples never push materials out of the window
                ex, case_shown[:] = self._case_examples(request, sources, whole, case_pool, hint)
            return (f"{self._task_block(request, sources, whole, self._budget(), ex)}\n\nWrite the content of {path}. "
                    f"{args.get('instructions', '')} {' '.join(hint)}").strip()
        user = make_user()
        prompt = chat_prompt(self.WRITER_SYSTEM, [("user", user)])
        py = contract.is_code and path.endswith(".py")
        clean = lambda t: code_from_reply(t, join=bool(merge)) if py else _strip_fences(t, path)
        k = config.TOURNAMENT_K if hasattr(self.brain, "complete_many") else 1
        # "select": code with examples taken from the task gets exactly 2 candidates (not K), chosen by running those examples
        sel = ("select" in self.features and py and chk is not None and bool(chk.fn) and bool(chk.tests or chk.seeds))
        if sel and k > 1:
            k = 2
        t0 = time.time()
        comp_state = None
        if "compile" in self.features and limits and not contract.is_code and not contract.is_data and not required:
            comp_state = self._compile(request, path, contract, led, sources, res, full_check)   # None = the normal path below
        if comp_state is not None:
            cands, kinds, sel = [comp_state["completion"]], ["compile"], False
        else:
            for attempt in range(3):
                try:
                    cands = (self.brain.complete_many(prompt, k, budget) if k > 1 else [self.brain.complete(prompt, budget)])
                    break
                except ContextOverflow as e:           # the materials are cut once more (by what did not fit) and the call is repeated
                    if attempt == 2:
                        raise
                    self._trim_after(e, prompt, res, f"writing {path}")
                    user = make_user()
                    prompt = chat_prompt(self.WRITER_SYSTEM, [("user", user)])
            kinds = ["write"] * len(cands)
        if comp_state is not None:
            pass
        elif sel and len(cands) == 1:      # one slot (or no slot copies): a second, differently written version, one after the other
            try:
                c2 = self.brain.complete(chat_prompt(self.WRITER_SYSTEM, [("user", user + " " + self.SELECT_NOTE)]), budget)
                cands.append(c2)
                kinds.append("select")
            except Exception as e:
                res.notes.append(f"second candidate for {path} skipped ({type(e).__name__}: {str(e)[:80]})")
        elif sel:
            kinds[1:] = ["select"] * (len(cands) - 1)
        if comp_state is None and case_shown and self.cases is not None:
            self._case_used(case_shown, path, res)
        scored = []
        for i, (c, kind) in enumerate(zip(cands, kinds)):
            if kind != "compile" and contract.is_code:
                was = prompt if kind == "write" else chat_prompt(self.WRITER_SYSTEM, [("user", user + " " + self.SELECT_NOTE)])
                c = cands[i] = self._go_on(was, c, budget, res, path)
            res.prompt_tokens += c.prompt_tokens
            res.gen_tokens += c.gen_tokens
            if kind != "compile":                     # the compiler logged its own calls
                self._log_call(res, kind, c, budget)
            text = self._tidy(clean(c.text), path, request, contract, limits, c.hit(budget))
            if merge:
                text = codecheck.merge_code(merge[0], text, merge[1])
            scored.append((full_check(text), text))
        sel_info = None
        # agreement between exactly 2 candidates is symmetric (both get the same score): it cannot break a tie, so it is only
        # used with 3 or more; with 2, the task's examples decide, then the original order (the plain write first)
        pick = ((sel and len(scored) > 1) or ("agree" in self.features and py and chk is not None and bool(chk.fn)
                                              and bool(chk.seeds) and len(scored) > 2))
        extra = [()] * len(scored)
        if pick and self.tools.ask(f"Run the task's examples on {len(scored)} versions of {path} to choose the better one "
                                   f"(separate Python process, temporary folder, 20 s limit each)?"):
            try:
                codes = [t for _, t in scored]
                ag = codet.agreement(codes, chk.fn, chk.seeds) if len(codes) > 2 else None
                cs = [codecheck.score(codecheck.run_checks(t, chk.fn, chk.seeds, chk.flags, chk.tests)) for t in codes] if sel else None
                extra = [((cs[i] if cs else ()) + ((-ag[i],) if ag else ())) for i in range(len(scored))]
                sel_info = {"checks": cs, "agree": ag}
            except Exception as e:
                res.notes.append(f"choosing between versions of {path} skipped ({type(e).__name__}: {str(e)[:80]})")
        ledger_fails = lambda i: sum(1 for f in scored[i][0] if f.startswith(ledger_mod.OWN))
        # hard (contract) failures rank before missing facts; a tie among 2 candidates that were chosen by the examples keeps the original order
        order = sorted(range(len(scored)), key=lambda i: (len(scored[i][0]) - ledger_fails(i), ledger_fails(i)) + tuple(extra[i])
                       + ((i,) if len(scored) == 2 and sel else (-len(scored[i][1]),)))
        if sel_info:
            sel_info["kept"] = order[0]
        scored = [scored[i] for i in order]
        fails, best = scored[0]
        fails0 = list(fails)
        repaired = False
        for attempt in range(2):   # repair ladder, step 1: tell the writer exactly what failed
            if not fails:
                break
            similar = [n for n in written if n != path and any(f.startswith("too similar to " + n) for f in fails)]
            if attempt == 1 and not similar:
                break      # a second repair is only for "too similar" (Daily-10 v0.5 T2a: one repair kept the same text)
            ask = "That draft failed these checks: " + "; ".join(fails) + "."
            if any(f.startswith("numbers not found in the sources") for f in fails):
                # first real run (Fresh-12 F7): "2:00" for the material's 14:00 was repeated unchanged, the check alone
                # does not say what to do; F4: an invented "31" for a date the material does not give
                ask += (" Write every number, date and time exactly the way the material writes it (same digits, same "
                        "format), and leave out any figure the material does not give.")
            for n in similar:
                # without seeing the other text the writer kept rewriting the same post (Daily-10 v0.5 T2a)
                ask += (f"\n\nThis is {n}, which your text must NOT resemble:\n{written[n][:1500]}\n\nUse a "
                        "different opening line, a different angle and structure, and none of its sentences.")
            if gate:
                ask += ledger_mod.repair_text(gate, fails)
            said = codecheck.changed_parts(merge[0], best) if merge else best      # a long file is not read twice
            loop = runaway(said)
            if loop:
                # First 8B run (Fresh-12 F3): the code was `.replace('　', '')` about 180 times, up to the 900-token cap
                # (311 s). The repair showed all of it back to the model, which wrote the same loop again (342 s) and
                # the file that was kept does not compile. Show the piece once and say what happened.
                said = said[:loop[0] + len(loop[1])] + " ..."
                ask += (f" Your reply wrote the same piece, {loop[1].strip()[:40]!r}, {loop[2]} times in a row until it was cut "
                        "off. Write every step once; where many cases are alike, use one loop, one table or one library call.")
            fix = chat_prompt(self.WRITER_SYSTEM, [("user", user), ("assistant", said),
                              ("user", ask + " Write a corrected version.")])
            try:
                c = self.brain.complete(fix, budget)
                if contract.is_code:
                    c = self._go_on(fix, c, budget, res, path)
            except Exception as e:                    # a repair is optional: the draft in hand is never lost to it
                res.notes.append(f"repair of {path} skipped ({type(e).__name__}: {str(e)[:80]})")
                break
            res.prompt_tokens += c.prompt_tokens
            res.gen_tokens += c.gen_tokens
            self._log_call(res, "repair", c, budget)
            text = self._tidy(clean(c.text), path, request, contract, limits, c.hit(budget))
            if merge:                                 # onto the best draft so far, so its fixes are kept
                text = codecheck.merge_code(best, text, merge[1])
            f2 = full_check(text)
            if len(f2) >= len(fails) or text == best or (not contract.is_code and ledger_mod.lost(best, text, sources)):
                break      # not kept (a tie, or a number, date or name of the draft got lost): the 8B is deterministic, asking again changes nothing
            fails, best, repaired = f2, text, True
        tested, checks = None, None
        own = [f for f in fails if f.startswith(ledger_mod.OWN)]      # missing facts do not stop the code checks
        if contract.is_code and path.endswith(".py") and len(own) == len(fails):
            if chk is not None:
                best, tested, checks = self._self_test2(request, user, best, path, res, chk, contract, sources, budget, merge, whole)
            else:
                best, tested = self._self_test(request, user, best, path, res)
        if led and not gate:
            fails = fails + ledger_mod.check(led, best, path)         # data: reported, rows untouched
        def build_cert():
            return list(fails) + ([] if not contract.is_code else
                [f"code: {checks['hard_fail']} of the checks taken from the task fail"] if tested and checks and checks["hard_fail"]
                else [f"code: own tests disagree ({len(tested)})"] if tested and checks and checks.get("model_fail") == len(tested)
                else [f"code: {len(tested)} of its own tests fail"] if tested
                else [] if tested == [] else ["code: no tests were run"])
        cert = build_cert()
        esc, pend = {}, None
        bad = [c for c in cert if c != "code: no tests were run" and not c.startswith("code: own tests disagree")]
        if "escalate" in self.features and bad:
            esc = {"bad": len(bad), "kept": "4b"}
            ask = "That draft still fails these checks: " + "; ".join(bad[:8]) + "."
            if gate:
                ask += ledger_mod.repair_text(gate, bad)
            if contract.is_code:
                ask += " " + self.REPAIR_WORDING.format(what=self.REPAIR_PARTS if merge else self.REPAIR_WHOLE)
            said = codecheck.changed_parts(merge[0], best) if merge else best
            fix = chat_prompt(self.WRITER_SYSTEM, [("user", user), ("assistant", said), ("user", ask + " Write a corrected version.")])
            def apply(c):             # the 8B's reply: kept only when it fails fewer checks than the 4B's draft
                nonlocal best, fails, tested, checks, cert
                if c is None:
                    esc["skipped"] = self._big_why
                    res.notes.append(f"escalate skipped for {path}: {self._big_why}")
                    return
                new = self._tidy(clean(c.text), path, request, contract, limits, c.hit(budget))
                if merge:
                    new = codecheck.merge_code(best, new, merge[1])

                def judge(text):          # every check that still counts: messages, and the task's own code checks
                    msgs = full_check(text) + (ledger_mod.check(led, text, path) if led and not gate else [])
                    code = codecheck.run_checks(text, chk.fn, chk.seeds, chk.flags, chk.tests) if chk is not None and tested is not None else []
                    return msgs, code
                (m4, c4), (m8, c8) = judge(best), judge(new)
                esc.update({"4b": len(m4) + len(c4), "8b": len(m8) + len(c8)})
                if len(m8) + len(c8) < len(m4) + len(c4) and new.strip():      # a tie keeps the 4B
                    best, fails, esc["kept"] = new, m8, "8b"
                    if chk is not None and tested is not None:
                        hard, total = codecheck.score(c8)
                        tested, checks = [m for _, m in c8], dict(checks or {}, hard_fail=hard, fail=total)
                    cert = build_cert()
            if self._esc_queue is not None and self._big is None and config.BIG_MODE != "resident":
                esc["deferred"] = True        # swap mode: all escalations of this task run together, after the 4B has written every file
                pend = {"path": path, "prompt": fix, "n": budget, "apply": apply, "esc": esc}
            else:
                apply(self._escalate_call(res, fix, budget))
        agreed = None
        if ("agree" in self.features and not contract.is_code and not contract.is_data and not cert and sources[1:]):
            try:                       # one cheap call that does not see the answer: which figures should it state?
                ask = agree_mod.AGREE_TEXT
                c = self._call(res, "agree", chat_prompt(self.WRITER_SYSTEM, [("user", self._tb(request, sources) + "\n\n" + ask)]),
                               agree_mod.AGREE_TOKENS, ledger_mod.FACTS_SCHEMA)
                unsure = agree_mod.compare(best, request, sources[1:], ledger_mod.parse_reply(c.text, salvage))
                cert = cert + unsure
                agreed = {"unsure": unsure}
            except Exception as e:     # optional: without it the answer is certified as before
                res.notes.append(f"agree check for {path} skipped ({type(e).__name__}: {str(e)[:80]})")
        if comp_state is not None and not cert:       # a run that passed every check: keep its plan for similar requests
            try:
                comp_mod.PlanCache(self.plans_path).put(comp_state["key"], comp_mod.shares_from(comp_state["secs"]))
            except Exception as e:
                res.notes.append(f"plan not saved ({type(e).__name__}: {str(e)[:80]})")
        learned = 0
        if "lessons" in self.features:
            fixed = ([f for f in fails0 if f not in fails] if repaired else [])
            if checks and checks.get("repairs"):
                fixed.append("code: repaired")
            if esc.get("kept") == "8b":
                fixed += [b for b in bad if b not in cert]
            if fixed and all(f.startswith("missing: ") for f in fixed):
                fixed = []                  # a fact added back is the task's own content, not a general lesson
            try:
                learned = lessons_mod.add(self.lessons_path, request, path, fixed, contract.is_code, contract.is_data) if fixed else 0
            except Exception as e:
                res.notes.append(f"lesson not saved ({type(e).__name__}: {str(e)[:80]})")
        if self.cases is not None:
            self._case_flags[path] = (cases_mod.kind_of(contract, path),
                                      "repaired by the 8B only" if esc.get("kept") == "8b" or esc.get("deferred") else
                                      "" if led else "no ledger certificate")
        if hasattr(res, "cert"):
            res.cert[path] = cert
        res.steps.append(step_rec := {"action": "write(tournament)", "path": path, "candidates": len(cands),
                          "passed": sum(1 for f, _ in scored if not f), "repaired": repaired,
                          "self_test": "skipped" if tested is None else ("pass" if not tested else "fail"),
                          **({"checks": checks} if checks else {}),
                          **({"ledger": {"items": len(led.items), "counts": len(led.counts),
                                         "missing": [f for f in fails if f.startswith(ledger_mod.OWN)]}} if led else {}),
                          **({"escalate": esc} if esc else {}),
                          **({"select": sel_info} if sel_info else {}),
                          **({"agree": agreed} if agreed else {}),
                          **({"lessons_new": learned} if learned else {}),
                          **({"compile": comp_state["recipe"]} if comp_state is not None else {}),
                          "fails": fails, "s": round(time.time() - t0, 1)})
        new_step = {"tool": "write_file", "args": {"path": path, "content": best}}
        obs = self.tools.run("write_file", new_step["args"])
        obs += f" (best of {len(cands)}" + ("; all checks passed)" if not fails else "; still failing: " + "; ".join(fails) + ")")
        if tested and checks and checks["hard_fail"]:
            obs += (f" Self-check note for the owner: {checks['hard_fail']} checks taken from the task still disagree "
                    "with the code: " + "; ".join(tested[:2]) + ". The file is finished: do not rewrite it.")
        elif tested:
            # after two repairs the remaining failures are often the model's own wrong tests: report them, but
            # don't send the brain into a rewrite loop (Daily-10 T8 v0.3 rewrote 4x, 753 s)
            obs += (" Self-check note for the owner: " + str(len(tested)) + " of Atlas's own tests still disagree "
                    "(they may be wrong tests): " + "; ".join(tested[:2]) + ". The file is finished: do not rewrite it.")
        elif tested == []:
            obs += " Self-tests passed. The file is finished."
        if pend is not None:
            pend.update(step=step_rec, new_step=new_step, get=lambda: (best, fails, cert, tested, checks))
            self._esc_queue.append(pend)
        return obs, new_step

    @staticmethod
    def _tidy(text, path, request, contract, on, hit_limit):
        """C4: chatter, loops, cut-off endings and duplicate rows are fixed by code before the checks run."""
        if not on or contract.is_code:
            return text
        if path.lower().endswith((".csv", ".tsv")):
            return tidy_csv(text, request, path)
        if contract.is_data:
            return text
        text = tidy(text, hit_limit)
        timed = clock(text, contract.sources)                 # "2:00 PM" -> "14:00" when that is how the material says it
        return timed if timed == text or len(contract.check(timed)) <= len(contract.check(text)) else text

    SELECT_NOTE = ("(Write it with a different structure or method than the most obvious one, but it must still follow "
                   "every rule and example above.)")
    TESTER_TEXT = ("(Atlas checking step: do not write the file.) Write 6 to 10 Python assert lines that check {signatures} "
                   "against the task and material above: one line per rule or example stated there, normal input first, then "
                   "the edge cases the rules mention. For input that must be rejected write: assert raises(ErrorName, "
                   "function, value). Do not test anything the task and material do not state. Output only the assert lines.")
    # The system prompt says "output only the text, no notes, no code fences": this reply is the stated exception,
    # otherwise the 8B has to choose between two instructions (v0.3 lesson: without the diagnosis it returns the same code).
    REPAIR_WORDING = ("This reply has its own format (the usual 'only the file text' rule does not apply to it): first, for "
                      "each failing check, one line saying which line of the code causes it and how to change it. Then "
                      "{what} in one ```python block. The corrected code must be different from your code above.")
    REPAIR_WHOLE = "the complete corrected code"
    # C6: the file is merged, so a repair of one function must not cost a rewrite of the whole file at 4 tokens/s
    REPAIR_PARTS = "only the functions you correct, each one complete from its def line to its last line,"

    def _self_test2(self, request, user, code, path, res, chk, contract, sources, n=None, merge=None, whole=None):
        """C2: checks come from the task. Run them; if no hard check fails, one tester call (it sees the task and
        material, not the code); up to two repairs, kept only when (hard failures, all failures) gets smaller.
        Returns (code, failure messages or None when not run, stats)."""
        if not self.tools.ask(f"Run self-checks on the new code for {path} "
                              f"(separate Python process, temporary folder, 20 s limit)?"):
            return code, None, None
        run = lambda c, tests: codecheck.run_checks(c, chk.fn, chk.seeds, chk.flags, tests)
        fails = run(code, chk.tests) if not chk.empty() else []
        model = []
        if not codecheck.score(fails)[0]:
            ask = self.TESTER_TEXT.format(signatures=codecheck.signatures(code, chk.funcs))
            prompt = chat_prompt(self.WRITER_SYSTEM, [("user", self._tb(request, sources, whole) + "\n\n" + ask)])
            try:
                c = self._call(res, "tester", prompt, 320)
                model = codecheck.model_tests(c.text, code, chk.funcs)
            except Exception as e:                          # optional step: the checks taken from the task still run
                res.notes.append(f"tester call for {path} skipped ({type(e).__name__}: {str(e)[:80]})")
        tests = chk.tests + [["model", t] for t in model]
        if not tests and not any(chk.flags.values()):
            return code, None, None                         # nothing to check against
        if model:
            fails = run(code, tests)
        stats = {"hard": len(chk.hard), "soft": len(chk.soft), "model": len(model), "repairs": 0}
        wording = self.REPAIR_WORDING.format(what=self.REPAIR_PARTS if merge else self.REPAIR_WHOLE)
        lost = ""          # why the last correction was not kept: without it the same question gets the same answer again
        for _ in range(2):
            if not fails:
                break
            task_side = [m for k, m in fails if k != "model"]
            model_side = [m for k, m in fails if k == "model"]
            if not task_side:
                break          # only the model's own tests disagree: a correction could not be kept (see below), so none is asked for
            ask = ""
            if task_side:
                ask += "Checks taken from the task/material (the code is wrong here):\n" + "\n".join("- " + m for m in task_side) + "\n\n"
            if model_side:
                ask += ("Extra checks written by the model (if one contradicts the task/material, ignore it):\n"
                        + "\n".join("- " + m for m in model_side) + "\n\n")
            said = codecheck.changed_parts(merge[0], code) if merge else code      # a long file is not read twice
            fix = chat_prompt(self.WRITER_SYSTEM, [("user", user), ("assistant", said), ("user", ask + lost + wording)])
            try:
                c = self._call(res, "repair", fix, n or config.WRITE_TOKENS)
            except Exception as e:                          # optional step: the code in hand is never lost to it
                res.notes.append(f"code repair of {path} skipped ({type(e).__name__}: {str(e)[:80]})")
                break
            new = code_from_reply(c.text, join=bool(merge))
            if merge:                                       # C6: the whole file is what gets tested
                new = codecheck.merge_code(code, new, merge[1])
            broken = contract.check(new)                    # must at least compile
            f2 = [] if broken else run(new, tests)
            # kept only when the checks taken from the task get better (hard first, then all task-side ones): a code that
            # merely satisfies the model's OWN tests, which may be wrong, is not an improvement
            task_score = lambda fl: (codecheck.score(fl)[0], sum(1 for k, _ in fl if k != "model"))
            if not broken and task_score(f2) < task_score(fails):
                code, fails, lost = new, f2, ""
                stats["repairs"] += 1
                continue
            why = ("it was the same code as before" if new.strip() == code.strip() else broken[0] if broken
                   else "it failed " + "; ".join(m for _, m in f2[:2]))
            stats.setdefault("lost", []).append(why[:200])        # in the log: why a correction was thrown away
            lost = f"(Your last correction was not kept: {why[:300]}. Correct the code in a different way.)\n\n"
        stats["hard_fail"], stats["fail"] = codecheck.score(fails)
        if any(k == "model" for k, _ in fails):
            stats["model_fail"] = sum(1 for k, _ in fails if k == "model")
        order = {"hard": 0, "soft": 1, "model": 2}
        return code, [m for k, m in sorted(fails, key=lambda kv: order.get(kv[0], 3))], stats

    TESTER_SYSTEM = ("You write tests. Given a task and Python code, output 5 to 8 lines, each a single "
                     "Python assert statement that checks the code does what the TASK asks (judge by the task, "
                     "not by the code). Include edge cases: input that is already in the finished form must come "
                     "back unchanged, extra/leading/trailing spaces, empty input, digits. Output only assert lines.")

    def _self_test(self, request, user, code, path, res):
        """Code check, step 2: the model writes small tests from the task, Atlas runs them in a separate
        sandboxed Python process (after asking permission), and up to two repairs are tried on failures.
        Returns (code, failing tests) or (code, None) when not run."""
        from .contracts import run_self_tests
        # only the task + code: given the writer's own instructions ("output only the code") it just echoed the code
        ask = (f"Task: {request}\n\nCode:\n{code}\n\nNow output ONLY 5 to 8 assert lines that test this code "
               "against the task. Do not repeat the code.")
        c = self._call(res, "tester", chat_prompt(self.TESTER_SYSTEM, [("user", ask)]), 300)    # logged like every other call
        tests = [ln.strip() for ln in _strip_fences(c.text, "t.py").splitlines() if ln.strip().startswith("assert ")][:8]
        if not tests or not self.tools.ask(f"Run {len(tests)} self-tests on the new code for {path} "
                                           f"(separate Python process, temporary folder, 20 s limit)?"):
            return code, None
        bad = run_self_tests(code, tests)
        for _ in range(config.SELFTEST_REPAIRS):          # blind repairs, each from the best code so far (default none: see config)
            if not bad:
                break
            # asked for "only the code", the 8B returned the same code unchanged; a one-line diagnosis
            # per failing test first makes it actually change the faulty line
            fix = chat_prompt("You fix Python code. First, for each failing test, write one line: which line of the "
                              "code causes it and how to change it. Then write the complete corrected code in one "
                              "```python block. The corrected code must be different from the original.",
                              [("user", f"Task: {request}\n\nCode:\n{code}\n\nFailing tests:\n" + "\n".join(bad))])
            c = self._call(res, "repair", fix, config.WRITE_TOKENS)
            blocks = re.findall(r"```(?:python)?\n(.*?)```", c.text, re.S)
            new = (blocks[-1].strip() + "\n") if blocks else _strip_fences(c.text, path)
            try:
                compile(new, path, "exec")
            except SyntaxError:
                continue
            bad2 = run_self_tests(new, tests)
            if len(bad2) < len(bad):
                code, bad = new, bad2
        return code, bad

    # ---------- learning ----------
    def _learn(self, request: str, r: Result) -> None:
        acts = [s for s in r.trace if s["tool"] in Tools.ACTS or s["tool"] in ("read_file", "list_dir")]
        if not acts:
            # kept only when nothing but the model's own knowledge made it: no tool of any kind ran (a read, a web page), and
            # nothing in it or in the question depends on the day (a date, a time, "today", "latest")
            if r.answer and not r.trace and not time_bound(request + " " + r.answer):
                self.memory.put_answer(normalize(request), r.answer)
                r.notes.append("answer remembered (seen-before)")
            return
        c, why = make_crystal(request, r.trace)
        if c:
            self.store.add(c)
            r.crystal = c.id
            r.notes.append(f"new saved skill {c.id}: '{' '.join(t if isinstance(t, str) else '{p%d}' % t['p'] for t in c.template)}'")
        else:
            r.notes.append(f"not saved as a skill: {why}")


FENCE = re.compile(r"```[ \t]*[\w+-]*[ \t]*\r?\n(.*?)(?:```|\Z)", re.S)


DEFINES = re.compile(r"^(?:async def|def|class) (\w+)", re.M)
CODE_WORD = re.compile(r"(?:def|class|async|if|elif|else|for|while|try|except|finally|with|import|from|return|raise|pass)\b|[@)\]}]")
POINT = re.compile(r"(?:[-*•]|\d+[.)])\s")


def code_from_reply(text: str, join=False) -> str:
    """The Python code inside a model reply, whatever is written around it. A reply that is code comes back unchanged.
    Fenced: the block that holds the file: not a snippet or usage example without a def, and after "the old code ...
    the corrected code" the later one. With join=True (the reply may hold single functions to merge) every complete
    block that defines something. A block the token budget cut before its closing fence counts as a block.
    Not fenced: the reply minus the sentences before and after the code.
    Whenever in doubt the text comes back as it is, and the caller's compile check says what is wrong with it."""
    def ok(lines):
        try:
            compile("\n".join(lines) + "\n", "reply", "exec")
            return bool(lines)
        except (SyntaxError, ValueError):
            return False
    blocks = [b.strip("\n") for b in FENCE.findall(text) if b.strip()]
    if blocks:
        cand = [b for b in blocks if DEFINES.search(b)] or blocks
        good = [b for b in cand if ok(b.splitlines())]
        if join and good:                              # functions to merge: a block that was cut off changes nothing
            return "\n\n\n".join(good).rstrip() + "\n"
        if not good or cand[-1] not in good:
            return cand[-1].rstrip() + "\n"            # broken or cut off
        names = [set(DEFINES.findall(b)) for b in good]
        if len(good) > 1 and all(not (a & b) for i, a in enumerate(names) for b in names[i + 1:]):
            return "\n\n\n".join(good).rstrip() + "\n"      # one file written as several blocks
        big = max(len(b) for b in good)
        return [b for b in good if len(b) >= 0.6 * big][-1].rstrip() + "\n"
    lines = text.strip().splitlines()
    if ok(lines):
        return text.strip() + "\n"

    def sentence(l):                                   # a line of talk (or a heading), not of code
        s = l.strip()
        if not s or s.startswith("#"):
            return True
        if (l[:1].isspace() and not POINT.match(s)) or CODE_WORD.match(s) or '"""' in s or "'''" in s:
            return False
        return bool(POINT.match(s) or re.fullmatch(r"[A-Za-z]+[.:]?", s)) or not ok([s])
    code = [i for i, l in enumerate(lines) if not sentence(l)]
    part = lines[code[0]:code[-1] + 1] if code else []
    if ok(part) and DEFINES.search("\n".join(part)):
        return "\n".join(part).rstrip() + "\n"
    return text.strip() + "\n"


def _strip_fences(text: str, path: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines[-1].strip() == "```":
            t = "\n".join(lines[1:-1])
    return t.strip() + "\n"
