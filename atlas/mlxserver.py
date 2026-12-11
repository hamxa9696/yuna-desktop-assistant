"""Yuna's brain server: Qwen3.5-4B behind the small llama-server-style HTTP interface the rest of Yuna uses.
  Mac (Apple Silicon): MLX, Apple's own engine (--engine mlx, the default).
  Windows: llama.cpp's own library called directly (--engine llamacpp, atlas/llamalib.py). Since 2026-12-11 this
  replaces llama-server: every word goes through the engine's fast writing path (~119 ms vs ~160 ms per word on the
  AMD card when written word by word through llama-server) and the full word scores are available.

Why (2026-12-11): the owner ran the same Qwen jobs on an 8 GB M1 with llama.cpp and with MLX; MLX was ~2x faster.

Endpoints (the subset of llama-server that Yuna calls):
  GET  /health                    {"status": "ok"} once the model is loaded
  POST /apply-template            messages -> the prompt text (Qwen's chat template)
  POST /tokenize                  text -> token ids
  POST /completion                prompt -> text; stream, stop, grammar (GBNF), json_schema, cache_prompt, id_slot
  POST /v1/chat/completions       OpenAI-style chat; stream; response_format json_schema
  POST /slots/N?action=save|restore {"filename": ...}  saved reading: the model's memory to/from disk

Speed ideas from MLX kept here: the model stays in the Mac's shared memory, prompts are read in large chunks without
computing the unused word scores, plain writing is pipelined (the next word is prepared while the last one is sent),
and in JSON/grammar answers every forced piece (keys, quotes, commas) is written in one pass instead of word by word.

Run: python -m atlas.mlxserver --model models/qwen3.5-4b-mlx --port 8792 --slot-save-path workspace/kv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DEFAULTS = {"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05}  # llama-server's defaults
MAX_TOKENS = 4096        # cap when a request asks for "no limit" (-1)
PREFILL_STEP = 1024      # prompt tokens per pass (smaller than mlx-lm's 2048 to spare memory on 8 GB Macs)


class BadRequest(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------
# Engines: the thing that turns tokens into word scores. MLXEngine is the real one; tests plug in small fakes.
# A "cache" holds the model's memory of every token fed so far. Invariant kept by Brain: slot.tokens == tokens fed.
# ---------------------------------------------------------------------------------------------------------------
def mask_bits(mask: bytes, n: int):
    """llguidance's allowed-token bitmask (32-bit little-endian words) -> numpy bool array of length n."""
    import numpy as np
    return np.unpackbits(np.frombuffer(mask, dtype=np.uint8), bitorder="little")[:n].astype(bool)


def apply_bias(x, sampling: dict):
    """Word penalties (numpy scores). _bias: {token: bias}; _seq_bias: [(first pieces, last piece, bias)] for words
    written in several pieces, applied to the last piece when the text so far ends with the first ones."""
    import numpy as np
    b, seq = sampling.get("_bias"), sampling.get("_seq_bias")
    if not b and not seq:
        return x
    x = np.array(x, dtype=np.float64).reshape(-1)
    if b:
        x[np.fromiter(b.keys(), dtype=np.int64)] += np.fromiter(b.values(), dtype=np.float64)
    if seq:
        ctx = sampling.get("_ctx") or []
        tail = tuple(ctx[-4:])
        for head, last, bias in seq:
            if len(head) <= len(tail) and tail[len(tail) - len(head):] == head:
                x[last] += bias
    return x


class Engine:
    vocab_size = 0
    eos: set = set()
    model_id = "engine"
    n_slots = 8                 # memories the engine can hold at once
    state_ext = ".safetensors"  # file ending of saved readings

    def encode(self, text: str) -> list[int]: raise NotImplementedError
    def decode(self, tokens: list[int]) -> str: raise NotImplementedError
    def chat_prompt(self, messages: list, kwargs: dict) -> str: raise NotImplementedError
    def tokenizer_json(self) -> str: raise NotImplementedError
    def new_cache(self): raise NotImplementedError
    def can_trim(self, cache) -> bool: return False
    def trim(self, cache, n: int) -> None: raise NotImplementedError
    def forward(self, cache, tokens: list[int], want_logits: bool = True): raise NotImplementedError
    def save(self, path: Path, cache, meta: dict) -> None: raise NotImplementedError
    def load(self, path: Path): raise NotImplementedError   # -> (cache, meta)
    def clear(self) -> None: pass

    def pick(self, logits, sampling: dict, mask: bytes | None = None) -> int:
        """Choose the next token from numpy scores (fakes use this; MLXEngine has its own)."""
        import numpy as np
        x = np.asarray(logits, dtype=np.float64).reshape(-1)
        x = apply_bias(x, sampling)
        if mask is not None:
            x = np.where(mask_bits(mask, x.size), x, -np.inf)
        t = float(sampling.get("temperature", 0) or 0)
        if t <= 0:
            return int(np.argmax(x))
        rng = sampling.setdefault("_rng", np.random.default_rng(sampling.get("seed")))
        k = int(sampling.get("top_k", 0) or 0)
        idx = np.argpartition(x, -k)[-k:] if 0 < k < x.size else np.flatnonzero(np.isfinite(x))
        z = x[idx] / t
        p = np.exp(z - np.max(z))
        p /= p.sum()
        order = np.argsort(-p)
        top_p = float(sampling.get("top_p", 1) or 1)
        if top_p < 1:  # smallest set of words whose chances add up to top_p
            order = order[:int(np.searchsorted(np.cumsum(p[order]), top_p)) + 1]
        min_p = float(sampling.get("min_p", 0) or 0)
        if min_p > 0:
            order = order[p[order] >= min_p * p[order[0]]]
        q = p[order] / p[order].sum()
        return int(idx[order[int(rng.choice(len(order), p=q))]])

    def stream(self, cache, feed: list[int], sampling: dict, max_tokens: int):
        """Plain writing: yield tokens; every yielded token has already been fed (keeps the cache invariant)."""
        logits = self.forward(cache, feed)
        for _ in range(max_tokens):
            tok = self.pick(logits, sampling)
            sampling.setdefault("_ctx", []).append(tok)
            logits = self.forward(cache, [tok])
            yield tok


class MLXEngine(Engine):
    def __init__(self, model_path: str):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import generate_step
        from mlx_lm.models import cache as C
        from mlx_lm.sample_utils import make_logits_processors, make_sampler
        self.mx, self.C, self._generate_step = mx, C, generate_step
        self._make_sampler, self._make_procs = make_sampler, make_logits_processors
        self.model, self.tok = load(model_path)
        self.hf = self.tok._tokenizer
        self.eos = set(int(i) for i in self.tok.eos_token_ids)
        self.model_id = Path(model_path).name
        self._path = Path(model_path)
        logits = self.forward(self.new_cache(), self.encode("Hello"))   # warm-up: loads weights, compiles GPU kernels
        self.vocab_size = int(logits.shape[-1])

    def encode(self, text):
        return list(self.hf.encode(text, add_special_tokens=False))

    def decode(self, tokens):
        return self.hf.decode(list(tokens), skip_special_tokens=True)

    def chat_prompt(self, messages, kwargs):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)

    def tokenizer_json(self):
        return (self._path / "tokenizer.json").read_text(encoding="utf-8")

    def new_cache(self):
        return self.C.make_prompt_cache(self.model)

    def can_trim(self, cache):
        return self.C.can_trim_prompt_cache(cache)

    def trim(self, cache, n):
        self.C.trim_prompt_cache(cache, n)

    def forward(self, cache, tokens, want_logits=True):
        mx = self.mx
        # read the prompt in chunks, keeping only the model's memory (the unused word scores are never computed)
        body = tokens[:-1] if want_logits else tokens
        for i in range(0, len(body), PREFILL_STEP):
            self.model(mx.array(body[i:i + PREFILL_STEP])[None], cache=cache)
            mx.eval([c.state for c in cache])
        if not want_logits:
            return None
        out = self.model(mx.array(tokens[-1:])[None], cache=cache)[:, -1, :]
        mx.eval(out)
        return out

    def _sampler(self, sampling):
        return self._make_sampler(temp=float(sampling.get("temperature", 0) or 0), top_p=float(sampling.get("top_p", 0) or 0),
                                  min_p=float(sampling.get("min_p", 0) or 0), top_k=int(sampling.get("top_k", 0) or 0))

    def pick(self, logits, sampling, mask=None):
        mx = self.mx
        if sampling.get("seed") is not None and not sampling.get("_seeded"):
            mx.random.seed(int(sampling["seed"]))
            sampling["_seeded"] = True
        if sampling.get("_bias"):
            ids = list(sampling["_bias"].keys())
            logits = logits.at[..., mx.array(ids)].add(mx.array(list(sampling["_bias"].values()), dtype=logits.dtype))
        if mask is not None:
            allowed = mx.array(mask_bits(mask, logits.shape[-1]))
            logits = mx.where(allowed, logits, mx.array(-float("inf"), dtype=logits.dtype))
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return int(self._sampler(sampling)(logprobs).item())

    def stream(self, cache, feed, sampling, max_tokens):
        """mlx-lm's own pipelined loop: the next token is computed on the GPU while this one is handed back."""
        mx = self.mx
        if sampling.get("seed") is not None:
            mx.random.seed(int(sampling["seed"]))
        procs = None
        for key in ("presence_penalty", "repetition_penalty", "frequency_penalty"):
            v = sampling.get("repeat_penalty" if key == "repetition_penalty" else key)
            if v and float(v) not in (0.0, 1.0 if key == "repetition_penalty" else 0.0):
                procs = (procs or []) + self._make_procs(**{key: float(v)})
        if sampling.get("_bias"):
            procs = (procs or []) + self._make_procs(logit_bias=dict(sampling["_bias"]))
        for tok, _ in self._generate_step(mx.array(feed), self.model, max_tokens=max_tokens, sampler=self._sampler(sampling),
                                          logits_processors=procs, prompt_cache=cache, prefill_step_size=PREFILL_STEP):
            yield int(tok)

    def save(self, path, cache, meta):
        self.C.save_prompt_cache(str(path), cache, {k: str(v) for k, v in meta.items()})

    def load(self, path):
        return self.C.load_prompt_cache(str(path), return_metadata=True)

    def clear(self):
        self.mx.clear_cache()


def qwen_chat(messages: list, kwargs: dict) -> str:
    """Qwen3.5's chat format (matches llama-server's /apply-template with the model's own template, 2026-12-11).
    Thinking is on unless enable_thinking is false; past answers keep only their final text."""
    out = []
    for m in messages:
        c = m.get("content") or ""
        if isinstance(c, list):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        if m.get("role") == "assistant" and "</think>" in c:
            c = c.split("</think>", 1)[1].lstrip("\n")
        out.append("<|im_start|>%s\n%s<|im_end|>\n" % (m.get("role", "user"), c))
    think = kwargs.get("enable_thinking", True)
    return "".join(out) + "<|im_start|>assistant\n" + ("<think>\n" if think else "<think>\n\n</think>\n\n")


class _Memory:
    """Handle for the one memory a llama.cpp context holds."""


class LlamaCppEngine(Engine):
    """Windows: llama.cpp's library in this process (atlas/llamalib.py), the brain fully on the AMD card."""
    n_slots = 1
    state_ext = ".state"

    def __init__(self, model_path: str, tokenizer_json: str | None = None, n_ctx: int = 8192, threads: int = 2,
                 small_path: str | None = None):
        from atlas.llamalib import Model
        self.m = Model(model_path, gpu_layers=99, n_ctx=n_ctx, threads=threads)
        self.small_path = small_path if small_path and Path(small_path).is_file() else None
        self.small, self._small_tokens, self._pool = None, [], None
        self._small_last = None
        self.model_id = Path(model_path).name
        self.vocab_size = self.m.n_vocab
        self.eos = {t for t in range(self.vocab_size) if self.m.is_end(t)}
        self._tok_json = Path(tokenizer_json) if tokenizer_json else Path(model_path).with_name("tokenizer.json")
        self.current = None
        self.forward(self.new_cache(), self.encode("Hello"))   # warm-up: prepares the graphics card's programs
        self.current = None

    def encode(self, text):
        return self.m.tokenize(text, special=True)

    def decode(self, tokens):
        return self.m.detokenize(list(tokens))

    def chat_prompt(self, messages, kwargs):
        return qwen_chat(messages, kwargs)

    def tokenizer_json(self):
        return self._tok_json.read_text(encoding="utf-8")

    def new_cache(self):
        self.m.reset()
        self.current = _Memory()
        return self.current

    def forward(self, cache, tokens, want_logits=True):
        if cache is not self.current:
            raise RuntimeError("this memory is no longer loaded")
        return self.m.eval(list(tokens))

    def can_contrast(self) -> bool:
        return self.small_path is not None

    def _small_eval(self, context: list[int]):
        """The small model reads the same tokens (continuing when the context only grew)."""
        k = len(self._small_tokens)
        if k and context[:k] == self._small_tokens:
            new = context[k:]
        else:
            self.small.reset()
            new = context
        self._small_tokens = list(context)
        return self.small.eval(new) if new else self._small_last

    def stream(self, cache, feed, sampling, max_tokens):
        c = sampling.get("_contrast")
        if not c or not self.can_contrast():
            yield from Engine.stream(self, cache, feed, sampling, max_tokens)
            return
        # contrastive writing (2026-12-11): among words the brain finds plausible, prefer those the small "generic"
        # model does not predict: (1+b)*brain - b*small. Brain on the card and small model on the CPU run at once.
        import numpy as np
        from concurrent.futures import ThreadPoolExecutor
        from atlas.llamalib import Model
        if self.small is None:
            self.small = Model(self.small_path, gpu_layers=0, n_ctx=8192, threads=4)
            self._pool = ThreadPoolExecutor(1)
        beta, log_alpha = float(c.get("beta", 0.5)), float(np.log(float(c.get("alpha", 0.1))))
        context = list(sampling.get("_context") or feed)
        fs = self._pool.submit(self._small_eval, context)
        lb = self.forward(cache, feed)
        ls = self._small_last = fs.result()
        plain = {k: v for k, v in sampling.items() if k not in ("_bias", "_seq_bias")}
        for _ in range(max_tokens):
            lbb = apply_bias(lb, sampling)          # penalties first, so a lowered word is not "the only plausible one"
            x = np.full(lbb.shape, -np.inf)
            keep = np.flatnonzero(lbb >= lbb.max() + log_alpha)
            x[keep] = (1 + beta) * lbb[keep] - beta * ls[keep]
            tok = self.pick(x, plain)
            context.append(tok)
            sampling.setdefault("_ctx", []).append(tok)
            plain["_rng"] = sampling.get("_rng", plain.get("_rng"))
            fs = self._pool.submit(self._small_eval, list(context))
            lb = self.forward(cache, [tok])
            ls = self._small_last = fs.result()
            yield tok

    def save(self, path, cache, meta):
        if cache is not self.current:
            raise RuntimeError("this memory is no longer loaded")
        head = json.dumps(meta).encode("utf-8")
        with open(path, "wb") as f:
            f.write(b"YUNA1" + len(head).to_bytes(4, "little") + head + self.m.get_state())

    def load(self, path):
        data = Path(path).read_bytes()
        if data[:5] != b"YUNA1":
            raise BadRequest("not a saved reading")
        n = int.from_bytes(data[5:9], "little")
        meta = json.loads(data[9:9 + n].decode("utf-8"))
        if meta.get("model") == self.model_id:
            self.m.set_state(data[9 + n:])
        self.current = _Memory()
        return self.current, meta


# ---------------------------------------------------------------------------------------------------------------
# Grammar (llguidance, Microsoft's open-source token-mask library; the same idea as llama.cpp's grammars)
# ---------------------------------------------------------------------------------------------------------------
def closed_objects(schema):
    """Objects get no extra fields unless the schema says so (llama-server's behaviour; seen 2026-12-11: without this
    a lead form came back with an unasked "status" field)."""
    if isinstance(schema, list):
        return [closed_objects(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: closed_objects(v) for k, v in schema.items()}
    if "properties" in out and "additionalProperties" not in out:
        out["additionalProperties"] = False
    return out


class Grammars:
    def __init__(self, engine: Engine):
        self.engine = engine
        self._tok = None

    def matcher(self, gbnf: str | None = None, schema=None):
        import llguidance
        if self._tok is None:
            self._tok = llguidance.LLTokenizer(self.engine.tokenizer_json(), n_vocab=self.engine.vocab_size,
                                               eos_token=sorted(self.engine.eos))
        if schema is not None:
            # compact JSON: no optional spaces, so every key, quote and comma is forced and written in one pass
            text = llguidance.LLMatcher.grammar_from_json_schema(closed_objects(schema), defaults={"whitespace_flexible": False})
        else:
            text = llguidance.grammar_from("gbnf", gbnf)
        m = llguidance.LLMatcher(self._tok, text, log_level=0)
        if m.is_error():
            raise BadRequest("grammar error: " + m.get_error())
        return m


# ---------------------------------------------------------------------------------------------------------------
# Text out: decode as tokens arrive, never cut a letter in half, stop at stop strings (not included, like llama.cpp)
# ---------------------------------------------------------------------------------------------------------------
class TextOut:
    def __init__(self, engine: Engine, stops):
        self.engine, self.stops = engine, [s for s in (stops or []) if s]
        self.tokens: list[int] = []
        self.sent = 0
        self.text = ""
        self.stopped = False

    def add(self, toks: list[int]) -> str:
        self.tokens += [t for t in toks if t not in self.engine.eos]
        text = self.engine.decode(self.tokens)
        for s in self.stops:
            i = text.find(s)
            if i >= 0:
                self.stopped = True
                self.text = text[:i]
                piece = self.text[self.sent:]
                self.sent = len(self.text)
                return piece
        safe = len(text.rstrip("�"))
        hold = 0
        for s in self.stops:  # keep back a tail that might be the start of a stop string
            for k in range(min(len(s) - 1, safe), 0, -1):
                if text[safe - k:safe] == s[:k]:
                    hold = max(hold, k)
                    break
        safe -= hold
        piece = text[self.sent:safe] if safe > self.sent else ""
        self.sent = max(self.sent, safe)
        self.text = text
        return piece

    def finish(self) -> str:
        if not self.stopped:
            self.text = self.engine.decode(self.tokens)
        piece = self.text[self.sent:]
        self.sent = len(self.text)
        return piece


# ---------------------------------------------------------------------------------------------------------------
# Brain: slots (each = a cache + the tokens in it), prompt reuse, plain and grammar writing, save/restore
# ---------------------------------------------------------------------------------------------------------------
class Slot:
    def __init__(self):
        self.cache = None
        self.tokens: list[int] = []


class Brain:
    def __init__(self, engine: Engine, slot_dir: Path | None = None, n_slots: int | None = None):
        self.engine = engine
        self.slot_dir = Path(slot_dir) if slot_dir else None
        self.slots = [Slot() for _ in range(n_slots or engine.n_slots)]
        self.lock = threading.Lock()   # one job at a time on the model
        self.grammars = Grammars(engine)

    def slot(self, i) -> Slot:
        i = int(i if i is not None and int(i) >= 0 else 0)
        if i >= len(self.slots):
            raise BadRequest("no slot %d" % i)
        return self.slots[i]

    def _prepare(self, slot: Slot, prompt: list[int], reuse: bool, need_logits: bool) -> list[int]:
        """Reuse what the slot already read; return the tokens still to feed (at least 1 when logits are needed)."""
        e = self.engine
        have = slot.tokens if (reuse and slot.cache is not None) else []
        k = 0
        for a, b in zip(have, prompt):
            if a != b:
                break
            k += 1
        if need_logits:
            k = min(k, len(prompt) - 1)
        if slot.cache is not None and reuse and k == len(have):
            pass                                            # the prompt simply continues what is in memory
        elif slot.cache is not None and reuse and k > 0 and e.can_trim(slot.cache):
            e.trim(slot.cache, len(have) - k)               # step back to the shared start
            slot.tokens = have[:k]
        else:
            slot.cache, slot.tokens, k = e.new_cache(), [], 0   # hybrid models (Qwen3.5) cannot step back: read anew
        return prompt[k:]

    def complete(self, prompt: list[int], n_predict: int = -1, sampling: dict | None = None, stop=None,
                 gbnf: str | None = None, schema=None, id_slot=0, cache_prompt: bool = True, on_text=None) -> dict:
        if not prompt:
            raise BadRequest("empty prompt")
        e = self.engine
        sampling = {**DEFAULTS, **(sampling or {})}
        if sampling.get("logit_bias"):
            sampling["_bias"], sampling["_seq_bias"] = self._bias(sampling.pop("logit_bias"))
        sampling.pop("logit_bias", None)
        c = sampling.pop("contrastive", None)
        if c and getattr(e, "can_contrast", lambda: False)():
            sampling["_contrast"] = c if isinstance(c, dict) else {"beta": float(c)}
        n_predict = MAX_TOKENS if n_predict is None or int(n_predict) < 0 else int(n_predict)
        matcher = self.grammars.matcher(gbnf, schema) if (gbnf or schema is not None) and n_predict > 0 else None
        with self.lock:
            slot = self.slot(id_slot)
            t0 = time.perf_counter()
            feed = self._prepare(slot, prompt, cache_prompt, need_logits=n_predict > 0)
            cached = len(prompt) - len(feed)
            out = TextOut(e, stop)
            gen: list[int] = []
            reason = "length"
            t_first = None

            def emit(toks):
                piece = out.add(toks)
                if piece and on_text:
                    on_text(piece)

            try:
                if n_predict == 0:
                    if feed:
                        e.forward(slot.cache, feed, want_logits=False)
                    slot.tokens = slot.tokens + feed
                    t_first = time.perf_counter()
                elif matcher is None:
                    sampling["_context"] = slot.tokens + feed
                    sampling["_ctx"] = list(sampling["_context"][-8:])
                    it = e.stream(slot.cache, feed, sampling, n_predict)
                    slot.tokens = slot.tokens + feed
                    for tok in it:                       # each token here is already in the model's memory
                        if t_first is None:
                            t_first = time.perf_counter()
                        gen.append(tok)
                        slot.tokens.append(tok)
                        if tok in e.eos:
                            reason = "stop"
                            break
                        emit([tok])
                        if out.stopped:
                            reason = "stop"
                            break
                        if len(gen) >= n_predict:
                            break
                    it.close()
                else:
                    logits = e.forward(slot.cache, feed)
                    slot.tokens = slot.tokens + feed
                    t_first = time.perf_counter()
                    while len(gen) < n_predict:
                        tok = e.pick(logits, sampling, matcher.compute_bitmask())
                        matcher.consume_token(tok)
                        gen.append(tok)
                        if tok in e.eos or matcher.is_stopped() or matcher.is_error():
                            if tok not in e.eos:
                                emit([tok])
                            reason = "stop"
                            break
                        step = [tok]
                        ff = matcher.compute_ff_tokens()[:max(0, n_predict - len(gen))]
                        if ff:                           # forced pieces: written in one pass, no choosing
                            matcher.consume_tokens(ff)
                            gen += ff
                            step += ff
                        emit(step)
                        if out.stopped or matcher.is_stopped():
                            reason = "stop"
                            break
                        if len(gen) >= n_predict:
                            break
                        logits = e.forward(slot.cache, step)
                        slot.tokens = slot.tokens + step
            except Exception:
                slot.cache, slot.tokens = None, []      # memory may be half-written: start clean next time
                raise
            finally:
                e.clear()
            rest = out.finish()
            if rest and on_text:
                on_text(rest)
            t1 = time.perf_counter()
            t_first = t_first or t1
            n_gen = len([t for t in gen if t not in e.eos]) or len(gen)
            pred_ms = (t1 - t_first) * 1000
            prompt_ms = (t_first - t0) * 1000
            timings = {"prompt_n": len(feed), "prompt_ms": round(prompt_ms, 3), "cache_n": cached,
                       "prompt_per_second": round(len(feed) / max(prompt_ms / 1000, 1e-9), 2) if feed else 0,
                       "predicted_n": n_gen, "predicted_ms": round(pred_ms, 3),
                       "predicted_per_second": round(n_gen / max(pred_ms / 1000, 1e-9), 2) if n_gen else 0}
            return {"content": out.text, "stop": True, "id_slot": self.slots.index(slot), "tokens_predicted": n_gen,
                    "tokens_evaluated": len(prompt), "tokens_cached": cached, "stop_type": "eos" if reason == "stop" else "limit",
                    "finish_reason": reason, "truncated": False, "timings": timings}

    def _bias(self, raw):
        """llama-server's logit_bias: [[token id or text, bias], ...] or {"text": bias}; bias false = never write it.
        A one-piece text is lowered directly. A text of 2-4 pieces is lowered at its last piece, only right after its
        first pieces (so common word starts like "am" in "amazing" stay free). Returns (single, sequences)."""
        items = raw.items() if isinstance(raw, dict) else raw
        out, seq = {}, []
        for item in items:
            key, b = item[0], item[1]
            b = -1e9 if b is False else float(b)
            ids = [key] if isinstance(key, int) else self.engine.encode(str(key))
            if not ids or not all(0 <= i < self.engine.vocab_size for i in ids):
                continue
            if len(ids) == 1:
                out[ids[0]] = out.get(ids[0], 0.0) + b
            elif len(ids) <= 4:
                seq.append((tuple(ids[:-1]), ids[-1], b))
        return out, seq

    # --- saved reading -----------------------------------------------------------------------------------------
    def _file(self, filename: str) -> Path:
        if not self.slot_dir:
            raise BadRequest("this server was started without --slot-save-path")
        if not filename or filename != os.path.basename(filename) or filename.startswith(".") or not re.fullmatch(r"[\w.\-]+", filename):
            raise BadRequest("invalid filename")
        return self.slot_dir / (filename + self.engine.state_ext)

    def save(self, id_slot, filename: str) -> dict:
        path = self._file(filename)
        with self.lock:
            slot = self.slot(id_slot)
            if slot.cache is None or not slot.tokens:
                raise BadRequest("slot %s is empty" % id_slot)
            t0 = time.perf_counter()
            self.slot_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp" + self.engine.state_ext)
            self.engine.save(tmp, slot.cache, {"tokens": json.dumps(slot.tokens), "model": self.engine.model_id})
            os.replace(tmp, path)
            return {"id_slot": int(id_slot), "filename": filename, "n_saved": len(slot.tokens),
                    "n_written": path.stat().st_size, "timings": {"save_ms": round((time.perf_counter() - t0) * 1000, 3)}}

    def restore(self, id_slot, filename: str) -> dict:
        path = self._file(filename)
        if not path.is_file():
            raise BadRequest("failed to restore slot: %s not found" % filename)
        with self.lock:
            slot = self.slot(id_slot)
            t0 = time.perf_counter()
            cache, meta = self.engine.load(path)
            if meta.get("model") != self.engine.model_id:
                slot.cache, slot.tokens = None, []
                raise BadRequest("saved reading belongs to another model")
            slot.cache, slot.tokens = cache, json.loads(meta["tokens"])
            return {"id_slot": int(id_slot), "filename": filename, "n_restored": len(slot.tokens),
                    "n_read": path.stat().st_size, "timings": {"restore_ms": round((time.perf_counter() - t0) * 1000, 3)}}


# ---------------------------------------------------------------------------------------------------------------
# Chat helpers
# ---------------------------------------------------------------------------------------------------------------
def sampling_from(body: dict) -> dict:
    keys = ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "repeat_penalty", "frequency_penalty",
            "logit_bias", "contrastive")
    return {k: body[k] for k in keys if body.get(k) is not None}


def schema_from_format(rf) -> dict | None:
    if not rf:
        return None
    kind = rf.get("type")
    if kind == "json_schema":
        js = rf.get("json_schema") or {}
        return js.get("schema", js) or {"type": "object"}
    if kind == "json_object":
        return rf.get("schema") or {"type": "object"}
    return None


class ThinkSplit:
    """When thinking is on, Qwen writes '...reasoning...</think>' first; llama.cpp returns that as reasoning_content."""
    def __init__(self, thinking: bool):
        self.thinking, self.buf, self.lead = thinking, "", thinking

    def feed(self, piece: str) -> tuple[str, str]:
        if not self.thinking:
            if self.lead:  # drop the blank lines right after </think>
                piece = piece.lstrip("\n")
                self.lead = not piece
            return "", piece
        self.buf += piece
        if "</think>" in self.buf:
            reasoning, content = self.buf.split("</think>", 1)
            self.thinking, self.buf = False, ""
            content = content.lstrip("\n")
            self.lead = not content
            return reasoning.replace("<think>", ""), content
        keep = len("</think>") - 1
        out, self.buf = self.buf[:-keep] if len(self.buf) > keep else "", self.buf[-keep:] if len(self.buf) > keep else self.buf
        return out.replace("<think>", ""), ""


# ---------------------------------------------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------------------------------------------
def make_handler(brain: Brain):
    engine = brain.engine

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

        def _send(self, code: int, obj) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code: int, msg: str) -> None:
            self._send(code, {"error": {"code": code, "message": msg, "type": "invalid_request_error" if code == 400 else "server_error"}})

        def _sse_start(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _sse(self, obj) -> None:
            data = obj if isinstance(obj, str) else json.dumps(obj)
            self.wfile.write(("data: %s\n\n" % data).encode("utf-8"))
            self.wfile.flush()

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/health":
                self._send(200, {"status": "ok"})
            elif path in ("/v1/models", "/models"):
                self._send(200, {"object": "list", "data": [{"id": engine.model_id, "object": "model", "owned_by": "local"}]})
            elif path == "/props":
                self._send(200, {"model_path": engine.model_id, "total_slots": len(brain.slots), "engine": "mlx" if isinstance(engine, MLXEngine) else "llamacpp" if isinstance(engine, LlamaCppEngine) else "test"})
            else:
                self._error(404, "not found")

        def do_POST(self):
            url = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}
                if url.path == "/apply-template":
                    self._send(200, {"prompt": engine.chat_prompt(body.get("messages") or [], body.get("chat_template_kwargs") or {})})
                elif url.path == "/tokenize":
                    self._send(200, {"tokens": engine.encode(body.get("content", ""))})
                elif url.path == "/detokenize":
                    self._send(200, {"content": engine.decode(body.get("tokens") or [])})
                elif url.path == "/completion" or url.path == "/completions":
                    self._completion(body)
                elif url.path in ("/v1/chat/completions", "/chat/completions"):
                    self._chat(body)
                elif url.path.startswith("/slots/"):
                    action = (parse_qs(url.query).get("action") or [""])[0]
                    sid = url.path.rsplit("/", 1)[1]
                    if not sid.isdigit():
                        raise BadRequest("bad slot id")
                    if action == "save":
                        self._send(200, brain.save(int(sid), body.get("filename", "")))
                    elif action == "restore":
                        self._send(200, brain.restore(int(sid), body.get("filename", "")))
                    elif action == "erase":
                        with brain.lock:
                            s = brain.slot(int(sid))
                            n_erased, s.cache, s.tokens = len(s.tokens), None, []
                        self._send(200, {"id_slot": int(sid), "n_erased": n_erased})
                    else:
                        raise BadRequest("unknown slot action")
                else:
                    self._error(404, "not found")
            except BadRequest as ex:
                self._error(400, str(ex))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as ex:  # keep serving; report the problem
                try:
                    self._error(500, "%s: %s" % (type(ex).__name__, ex))
                except Exception:
                    pass

        def _tokens_of(self, prompt):
            if isinstance(prompt, list) and all(isinstance(t, int) for t in prompt):
                return prompt
            if isinstance(prompt, list):
                prompt = "".join(p for p in prompt if isinstance(p, str))
            return engine.encode(str(prompt))

        def _completion(self, body):
            kw = dict(n_predict=body.get("n_predict", body.get("max_tokens", -1)), sampling=sampling_from(body),
                      stop=body.get("stop"), gbnf=body.get("grammar") or None, schema=body.get("json_schema"),
                      id_slot=body.get("id_slot", 0), cache_prompt=body.get("cache_prompt", True))
            tokens = self._tokens_of(body.get("prompt", ""))
            if body.get("stream"):
                self._sse_start()
                r = brain.complete(tokens, on_text=lambda p: self._sse({"content": p, "stop": False}), **kw)
                self._sse({**r, "content": ""})
            else:
                self._send(200, brain.complete(tokens, **kw))

        def _chat(self, body):
            tkw = dict(body.get("chat_template_kwargs") or {})
            prompt = engine.chat_prompt(body.get("messages") or [], tkw)
            tail = prompt[-40:]
            thinking = "<think>" in tail and "</think>" not in tail[tail.rfind("<think>"):]  # prompt opens a thinking block
            kw = dict(n_predict=body.get("max_tokens", body.get("max_completion_tokens", body.get("n_predict", -1))),
                      sampling=sampling_from(body), stop=body.get("stop"), schema=schema_from_format(body.get("response_format")),
                      gbnf=body.get("grammar") or None, id_slot=body.get("id_slot", 0), cache_prompt=body.get("cache_prompt", True))
            tokens = engine.encode(prompt)
            cid, created = "chatcmpl-%d" % int(time.time() * 1000), int(time.time())
            split = ThinkSplit(thinking)

            def chunk(delta, finish=None, extra=None):
                d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": engine.model_id,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                return {**d, **(extra or {})}

            if body.get("stream"):
                self._sse_start()
                self._sse(chunk({"role": "assistant", "content": None}))

                def on_text(p):
                    reasoning, content = split.feed(p)
                    if reasoning:
                        self._sse(chunk({"reasoning_content": reasoning}))
                    if content:
                        self._sse(chunk({"content": content}))
                r = brain.complete(tokens, on_text=on_text, **kw)
                if split.buf:
                    self._sse(chunk({"content" if not split.thinking else "reasoning_content": split.buf}))
                self._sse(chunk({}, r["finish_reason"], {"timings": r["timings"]}))
                self._sse("[DONE]")
                return
            r = brain.complete(tokens, **kw)
            text, reasoning = r["content"], None
            if thinking or "</think>" in text:
                if "</think>" in text:
                    reasoning, text = text.split("</think>", 1)
                    reasoning, text = reasoning.replace("<think>", "").strip(), text.lstrip("\n")
                elif thinking:
                    reasoning, text = text, ""
            msg = {"role": "assistant", "content": text}
            if reasoning:
                msg["reasoning_content"] = reasoning
            usage = {"prompt_tokens": r["tokens_evaluated"], "completion_tokens": r["tokens_predicted"],
                     "total_tokens": r["tokens_evaluated"] + r["tokens_predicted"]}
            self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": engine.model_id,
                             "choices": [{"index": 0, "message": msg, "finish_reason": r["finish_reason"]}],
                             "usage": usage, "timings": r["timings"]})

    return Handler


def serve(brain: Brain, host: str = "127.0.0.1", port: int = 8792) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(brain))
    httpd.daemon_threads = True
    return httpd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Yuna's brain on Apple Silicon (MLX)")
    ap.add_argument("--model", "-m", required=True, help="folder with the MLX model (config.json, model.safetensors, tokenizer.json)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--slot-save-path", default=None)
    ap.add_argument("--engine", choices=["mlx", "llamacpp"], default="mlx")
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json for grammar answers (llamacpp engine)")
    ap.add_argument("--ctx-size", "-c", type=int, default=8192)
    ap.add_argument("--small", default=None, help="small model GGUF for contrastive writing (llamacpp engine)")
    a = ap.parse_args(argv)
    t0 = time.time()
    print("loading %s ..." % a.model, flush=True)
    engine = MLXEngine(a.model) if a.engine == "mlx" else LlamaCppEngine(a.model, a.tokenizer, a.ctx_size, small_path=a.small)
    print("model ready in %.1f s (vocab %d)" % (time.time() - t0, engine.vocab_size), flush=True)
    httpd = serve(Brain(engine, Path(a.slot_save_path) if a.slot_save_path else None), a.host, a.port)
    print("listening on http://%s:%d" % (a.host, a.port), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
