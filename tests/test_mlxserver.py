"""Tests for atlas/mlxserver.py, the Mac (MLX) brain server. MLX itself only runs on Apple Silicon, so these tests plug
small fake engines into the real server (HTTP, slots, saved reading, stop words, streaming, chat format) and drive it
with Yuna's own client code. The grammar tests use the real Qwen3.5 tokenizer with llguidance when both are available
(set ATLAS_TEST_TOKENIZER to a tokenizer.json, or install the MLX model into models/qwen3.5-4b-mlx)."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

try:
    import numpy as np
except ImportError:  # numpy comes with Yuna's requirements
    raise unittest.SkipTest("needs numpy")

from atlas import mlxserver as ms

ROOT = Path(__file__).resolve().parent.parent
EOS = 256
MARK = "\x01"  # the fake chat template ends every prompt with this; the fake model answers after it


class FakeEngine(ms.Engine):
    """One token per byte. Answers `reply` after the last MARK in its memory, then EOS. Counts tokens it reads."""
    model_id = "fake-model"

    def __init__(self, reply: str = "hello world", trimmable: bool = False):
        self.reply = reply.encode("utf-8")
        self.trimmable = trimmable
        self.vocab_size = 260
        self.eos = {EOS}
        self.fed = 0

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, tokens):
        return bytes(t for t in tokens if t < 256).decode("utf-8", "replace")

    def chat_prompt(self, messages, kwargs):
        s = "".join("[%s]%s\n" % (m["role"], m["content"]) for m in messages)
        return s + ("<think>\n" if kwargs.get("enable_thinking") else "") + MARK

    def new_cache(self):
        return {"toks": []}

    def can_trim(self, cache):
        return self.trimmable

    def trim(self, cache, n):
        if n:
            del cache["toks"][-n:]

    def forward(self, cache, tokens, want_logits=True):
        cache["toks"] += list(tokens)
        self.fed += len(tokens)
        if not want_logits:
            return None
        toks = cache["toks"]
        pos = len(toks) - 1 - toks[::-1].index(1) if 1 in toks else len(toks)
        i = len(toks) - pos - 1
        nxt = self.reply[i] if i < len(self.reply) else EOS
        x = np.zeros(self.vocab_size)
        x[nxt] = 10.0
        return x

    def save(self, path, cache, meta):
        Path(path).write_text(json.dumps({"toks": cache["toks"], "meta": meta}))

    def load(self, path):
        d = json.loads(Path(path).read_text())
        return {"toks": d["toks"]}, d["meta"]


class Server:
    def __init__(self, engine, slot_dir=None):
        self.brain = ms.Brain(engine, slot_dir)
        self.httpd = ms.serve(self.brain, "127.0.0.1", 0)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def stream(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        out = []
        with urllib.request.urlopen(req, timeout=30) as r:
            for raw in r:
                line = raw.decode().strip()
                if line.startswith("data:"):
                    d = line[5:].strip()
                    out.append(d if d == "[DONE]" else json.loads(d))
        return out

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = FakeEngine("hello world")
        self.s = Server(self.engine, self.tmp)

    def tearDown(self):
        self.s.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_health_and_template(self):
        with urllib.request.urlopen(self.s.url + "/health", timeout=5) as r:
            self.assertIn(b"ok", r.read())
        p = self.s.post("/apply-template", {"messages": [{"role": "user", "content": "hi"}]})["prompt"]
        self.assertEqual(p, "[user]hi\n" + MARK)

    def test_completion_answer_and_timings(self):
        r = self.s.post("/completion", {"prompt": "Q" + MARK, "n_predict": 50, "temperature": 0})
        self.assertEqual(r["content"], "hello world")
        t = r["timings"]
        self.assertEqual(t["prompt_n"], 2)
        self.assertEqual(t["predicted_n"], len("hello world"))
        for k in ("prompt_ms", "predicted_ms", "predicted_per_second"):
            self.assertIn(k, t)

    def test_word_limit_and_stop_words(self):
        r = self.s.post("/completion", {"prompt": MARK, "n_predict": 5, "temperature": 0, "cache_prompt": False})
        self.assertEqual(r["content"], "hello")
        self.assertEqual(r["finish_reason"], "length")
        r = self.s.post("/completion", {"prompt": MARK, "n_predict": 50, "temperature": 0, "stop": [" wor"], "cache_prompt": False})
        self.assertEqual(r["content"], "hello")

    def test_streaming_pieces_join_up(self):
        events = self.s.stream("/completion", {"prompt": MARK, "n_predict": 50, "temperature": 0, "stream": True,
                                               "stop": ["xyz"]})
        self.assertEqual("".join(e["content"] for e in events), "hello world")
        self.assertTrue(events[-1]["stop"])
        self.assertIn("timings", events[-1])
        self.assertFalse(any(e["stop"] for e in events[:-1]))

    def test_unicode_never_cut_in_half(self):
        self.s.close()
        self.s = Server(FakeEngine("café ☕ ok"), self.tmp)
        events = self.s.stream("/completion", {"prompt": MARK, "n_predict": 50, "temperature": 0, "stream": True})
        pieces = [e["content"] for e in events]
        self.assertEqual("".join(pieces), "café ☕ ok")
        self.assertFalse(any("�" in p for p in pieces))

    def test_prompt_reuse_reads_only_new_words(self):
        self.s.post("/completion", {"prompt": "AAAA", "n_predict": 0})
        before = self.engine.fed
        r = self.s.post("/completion", {"prompt": "AAAA" + "BB" + MARK, "n_predict": 50, "temperature": 0})
        self.assertEqual(r["content"], "hello world")
        self.assertEqual(r["timings"]["prompt_n"], 3)
        self.assertEqual(r["timings"]["cache_n"], 4)
        self.assertGreaterEqual(self.engine.fed - before, 3)

    def test_hybrid_model_rereads_when_prompt_changes(self):
        self.s.post("/completion", {"prompt": "AAAA" + MARK, "n_predict": 50, "temperature": 0})
        r = self.s.post("/completion", {"prompt": "AAXX" + MARK, "n_predict": 50, "temperature": 0})
        self.assertEqual(r["timings"]["prompt_n"], 5)   # cannot step back: reads everything again
        self.assertEqual(r["content"], "hello world")

    def test_trimmable_model_steps_back(self):
        self.s.close()
        self.engine = FakeEngine("hello world", trimmable=True)
        self.s = Server(self.engine, self.tmp)
        self.s.post("/completion", {"prompt": "AAAA" + MARK, "n_predict": 50, "temperature": 0})
        r = self.s.post("/completion", {"prompt": "AAXX" + MARK, "n_predict": 50, "temperature": 0})
        self.assertEqual(r["timings"]["prompt_n"], 3)
        self.assertEqual(r["content"], "hello world")

    def test_same_prompt_twice_still_answers(self):
        for _ in range(2):
            r = self.s.post("/completion", {"prompt": "AB" + MARK, "n_predict": 50, "temperature": 0})
            self.assertEqual(r["content"], "hello world")

    def test_saved_reading_save_and_restore(self):
        prefix = "LONG FIXED INSTRUCTIONS "
        self.s.post("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True})
        saved = self.s.post("/slots/0?action=save", {"filename": "pre_1.bin"})
        self.assertEqual(saved["n_saved"], len(prefix))
        self.s.post("/completion", {"prompt": "something else" + MARK, "n_predict": 50, "temperature": 0})
        restored = self.s.post("/slots/0?action=restore", {"filename": "pre_1.bin"})
        self.assertEqual(restored["n_restored"], len(prefix))
        r = self.s.post("/completion", {"prompt": prefix + "note" + MARK, "n_predict": 50, "temperature": 0})
        self.assertEqual(r["timings"]["prompt_n"], len("note" + MARK))
        self.assertEqual(r["content"], "hello world")

    def test_restore_missing_or_bad_names_fail_cleanly(self):
        with self.assertRaises(urllib.error.HTTPError) as c:
            self.s.post("/slots/0?action=restore", {"filename": "nothing.bin"})
        self.assertEqual(c.exception.code, 400)
        self.s.post("/completion", {"prompt": "x", "n_predict": 0})
        for bad in ("../evil.bin", "a/b.bin", "..", ""):
            with self.assertRaises(urllib.error.HTTPError):
                self.s.post("/slots/0?action=save", {"filename": bad})
        self.assertEqual(list(self.tmp.glob("*.tmp*")), [])

    def test_restore_refuses_another_models_memory(self):
        self.s.post("/completion", {"prompt": "abc", "n_predict": 0})
        self.s.post("/slots/0?action=save", {"filename": "m.bin"})
        self.engine.model_id = "other-model"
        with self.assertRaises(urllib.error.HTTPError):
            self.s.post("/slots/0?action=restore", {"filename": "m.bin"})

    def test_chat_completion_format(self):
        r = self.s.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "temperature": 0})
        self.assertEqual(r["choices"][0]["message"]["content"], "hello world")
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        self.assertIn("predicted_n", r["timings"])
        self.assertEqual(r["usage"]["completion_tokens"], len("hello world"))

    def test_chat_streaming_format(self):
        ev = self.s.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True,
                                                    "temperature": 0})
        self.assertEqual(ev[-1], "[DONE]")
        text = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev[:-1])
        self.assertEqual(text, "hello world")
        self.assertEqual(ev[-2]["choices"][0]["finish_reason"], "stop")

    def test_thinking_goes_to_reasoning(self):
        self.s.close()
        self.s = Server(FakeEngine("weigh it up</think>\n\nThe answer."), self.tmp)
        body = {"messages": [{"role": "user", "content": "q"}], "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": True}}
        r = self.s.post("/v1/chat/completions", body)
        self.assertEqual(r["choices"][0]["message"]["content"], "The answer.")
        self.assertEqual(r["choices"][0]["message"]["reasoning_content"], "weigh it up")
        ev = self.s.stream("/v1/chat/completions", dict(body, stream=True))
        content = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev[:-1])
        reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content") or "" for e in ev[:-1])
        self.assertEqual(content, "The answer.")
        self.assertEqual(reasoning, "weigh it up")

    def test_yuna_stream_chat_uses_saved_reading(self):
        from atlas import services
        old = services.LLM
        services.LLM = self.s.url
        try:
            msgs = [{"role": "system", "content": "You are Yuna."}, {"role": "user", "content": "hello"}]
            self.assertEqual("".join(services.stream_chat(msgs, 50, 0)), "hello world")
            self.assertTrue(list(self.tmp.glob("chat_*.bin.safetensors")))
            self.assertEqual("".join(services.stream_chat(msgs[:1] + [{"role": "user", "content": "again"}], 50, 0)),
                             "hello world")
        finally:
            services.LLM = old

    def test_errors_keep_server_alive(self):
        with self.assertRaises(urllib.error.HTTPError) as c:
            self.s.post("/completion", {"prompt": "", "n_predict": 5})
        self.assertEqual(c.exception.code, 400)
        r = self.s.post("/completion", {"prompt": MARK, "n_predict": 50, "temperature": 0})
        self.assertEqual(r["content"], "hello world")


def _tokenizer_path():
    p = os.environ.get("ATLAS_TEST_TOKENIZER") or str(ROOT / "models" / "qwen3.5-4b-mlx" / "tokenizer.json")
    return p if os.path.isfile(p) else None


try:
    import llguidance  # noqa: F401
    HAVE_LLG = True
except ImportError:
    HAVE_LLG = False


class RandomEngine(ms.Engine):
    """Real Qwen3.5 tokenizer, random word scores (closing quotes favoured so strings end). Tests the grammar path."""
    model_id = "random"

    def __init__(self, tok_path, seed=0):
        import llguidance
        self.json = Path(tok_path).read_text(encoding="utf-8")
        self.lt = llguidance.LLTokenizer(self.json)
        self.vocab_size = 248320
        self.eos = {248046, 248044}
        self.rng = np.random.default_rng(seed)
        self.boost = set()
        for s in ('"', '",', '"}', '}', ',"'):
            self.boost.update(self.lt.tokenize_str(s))
        self.fed = 0

    def encode(self, text):
        return self.lt.tokenize_str(text)

    def decode(self, tokens):
        return self.lt.decode_str([t for t in tokens if t < self.lt.vocab_size])

    def tokenizer_json(self):
        return self.json

    def chat_prompt(self, messages, kwargs):
        return "".join("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]) for m in messages) + "<|im_start|>assistant\n"

    def new_cache(self):
        return []

    def forward(self, cache, tokens, want_logits=True):
        cache += tokens
        self.fed += 1
        if not want_logits:
            return None
        x = self.rng.normal(0, 1, self.vocab_size)
        x[list(self.boost)] += 8
        return x

    def save(self, path, cache, meta):
        Path(path).write_text(json.dumps({"toks": cache, "meta": meta}))

    def load(self, path):
        d = json.loads(Path(path).read_text())
        return d["toks"], d["meta"]


@unittest.skipUnless(HAVE_LLG and _tokenizer_path(), "needs llguidance and a Qwen3.5 tokenizer.json")
class GrammarTests(unittest.TestCase):
    def setUp(self):
        self.engine = RandomEngine(_tokenizer_path())
        self.brain = ms.Brain(self.engine)

    def test_json_schema_answers_always_parse(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"},
                                                   "count": {"type": "integer"}},
                  "required": ["name", "email", "count"], "additionalProperties": False}
        for seed in range(5):
            self.engine.rng = np.random.default_rng(seed)
            r = self.brain.complete(self.engine.encode("Give JSON:"), n_predict=300, schema=schema,
                                    sampling={"temperature": 0.7, "seed": seed}, cache_prompt=False)
            d = json.loads(r["content"])
            self.assertEqual(list(d), ["name", "email", "count"])
            self.assertIsInstance(d["count"], int)

    def test_fixed_json_parts_written_in_one_pass(self):
        schema = {"type": "object", "properties": {"first_name": {"type": "string"}, "last_name": {"type": "string"}},
                  "required": ["first_name", "last_name"], "additionalProperties": False}
        self.engine.fed = 0
        r = self.brain.complete(self.engine.encode("x"), n_predict=300, schema=schema, sampling={"temperature": 0},
                                cache_prompt=False)
        json.loads(r["content"])
        self.assertLess(self.engine.fed, r["tokens_predicted"])   # fewer passes than words written

    def test_yuna_form_grammar(self):
        from atlas import formfill
        g = formfill.compact_grammar(["name", "city", "plan"], enums={"plan": ["Basic", "Pro"]}, checks=())
        for seed in range(5):
            self.engine.rng = np.random.default_rng(seed)
            r = self.brain.complete(self.engine.encode("note"), n_predict=300, gbnf=g, sampling={"temperature": 0.8, "seed": seed},
                                    cache_prompt=False)
            d = json.loads(r["content"], strict=False)  # the form grammar allows tabs inside text; random scores pick them
            self.assertEqual(list(d), ["name", "city", "plan"])
            self.assertIn(d["plan"], ("", "Basic", "Pro"))

    def test_yuna_form_client_over_http(self):
        from atlas import formfill
        tmp = Path(tempfile.mkdtemp())
        s = Server(self.engine, tmp)
        old = formfill.SERVER
        formfill.SERVER = s.url
        try:
            g = formfill.compact_grammar(["name", "phone"])
            slots, stats = formfill.ask_fast("Fill the form.\nNOTE:\n" + formfill.NOTE_MARK, "Call Sara.", g)
            self.assertEqual(list(slots), ["name", "phone"])
            slots, stats = formfill.ask_fast("Fill the form.\nNOTE:\n" + formfill.NOTE_MARK, "Call Ali.", g)
            self.assertTrue(stats["restored"])
            d, st = formfill.ask_model("Give JSON", {"type": "object", "properties": {"a": {"type": "string"}},
                                                     "required": ["a"]})
            self.assertIn("a", d)
            self.assertFalse(st.get("broken"))
        finally:
            formfill.SERVER = old
            s.close()
            shutil.rmtree(tmp, ignore_errors=True)


class MacWiringTests(unittest.TestCase):
    def test_services_picks_mlx_when_the_model_is_installed(self):
        import importlib
        import sys
        from unittest import mock
        from atlas import hostos, services
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "models" / "qwen3.5-4b-mlx").mkdir(parents=True)
            with mock.patch.object(hostos, "IS_MAC", True):
                (tmp / "models" / "qwen3.5-4b-mlx" / "model.safetensors").write_bytes(b"x")
                src = (ROOT / "atlas" / "services.py").read_text(encoding="utf-8")
                self.assertIn('"atlas.mlxserver"', src)
                ns = {"__name__": "svc_test", "__file__": str(tmp / "atlas" / "services.py")}
                exec(compile(src, "services.py", "exec"), ns)
                self.assertEqual(ns["LLM_CMD"][:3], [sys.executable, "-m", "atlas.mlxserver"])
                (tmp / "models" / "qwen3.5-4b-mlx" / "model.safetensors").unlink()
                ns = {"__name__": "svc_test", "__file__": str(tmp / "atlas" / "services.py")}
                exec(compile(src, "services.py", "exec"), ns)
                self.assertTrue(ns["LLM_CMD"][0].endswith("llama-server"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            importlib.reload(services)


class WindowsOnlyEngineTests(unittest.TestCase):
    def test_llamacpp_library_engine_is_windows_only(self):
        """2026-12-11 (owner): the in-process llama.cpp brain is for Windows only; Macs keep MLX / llama-server."""
        import importlib.util
        from unittest import mock
        from atlas import hostos
        if not importlib.util.find_spec("llguidance"):
            self.skipTest("needs llguidance")
        tmp = Path(tempfile.mkdtemp())
        src = (ROOT / "atlas" / "services.py").read_text(encoding="utf-8")

        def cmd(win, mac, mlx_model=False):
            (tmp / "models" / "qwen3.5-4b").mkdir(parents=True, exist_ok=True)
            (tmp / "models" / "qwen3.5-4b" / "tokenizer.json").write_text("{}")
            m = tmp / "models" / "qwen3.5-4b-mlx" / "model.safetensors"
            m.parent.mkdir(parents=True, exist_ok=True)
            if mlx_model:
                m.write_bytes(b"x")
            elif m.exists():
                m.unlink()
            with mock.patch.object(hostos, "IS_WIN", win), mock.patch.object(hostos, "IS_MAC", mac):
                ns = {"__name__": "svc_test", "__file__": str(tmp / "atlas" / "services.py")}
                exec(compile(src, "services.py", "exec"), ns)
            return ns["LLM_CMD"]
        try:
            self.assertIn("llamacpp", cmd(True, False))                    # Windows: the new engine
            for mlx in (False, True):                                       # Mac, with and without the MLX model
                c = cmd(False, True, mlx)
                self.assertNotIn("llamacpp", c)
                self.assertNotIn("--engine", c)
            self.assertNotIn("llamacpp", cmd(False, False))                 # Linux/other: untouched
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class ClosedObjectTests(unittest.TestCase):
    def test_objects_closed_unless_schema_says(self):
        from atlas.mlxserver import closed_objects
        s = {"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "string"}}}},
             "anyOf": [{"properties": {"c": {}}}]}
        c = closed_objects(s)
        self.assertFalse(c["additionalProperties"])
        self.assertFalse(c["properties"]["a"]["additionalProperties"])
        self.assertFalse(c["anyOf"][0]["additionalProperties"])
        self.assertTrue(closed_objects({"properties": {}, "additionalProperties": True})["additionalProperties"])
        self.assertNotIn("additionalProperties", s)   # the caller's schema is not changed


if __name__ == "__main__":
    unittest.main()
