"""Round 2 fixes: context overflow, cache cap, sampling, fingerprint, fork files (engine side)."""
import os
import unittest
from unittest import mock

from atlas import config, engine
from atlas.engine import Completion, ContextOverflow
from tests.test_engine import EngineCase, sysblock, ask, setUpModule, tearDownModule  # noqa: F401


class ContextTests(EngineCase):
    def mk(self, **kw):
        e = self.make(args=["-c", "8192", "-np", "2"])
        e.start()
        srv = self.server(e)
        return e, srv

    def server(self, e):
        return next(p.server for p in self.started if p.server and p.server.port == e.port)

    def test_n_predict_is_shrunk_to_fit_the_window_using_tokenize(self):
        e, srv = self.mk()
        srv.tokenize = lambda text: [0] * 4000                       # the server counts 4,000 tokens: window of a slot = 4096
        c = e.complete("hello", 700)
        sent = [b for p, b in srv.requests if p == "/completion"][-1]
        assert sent["n_predict"] == 4096 - 16 - 4000 == 80 and c.n_predict == 80
        assert srv.tokenized                                           # the server's own count was asked for

    def test_estimate_is_used_without_a_tokenize_route(self):
        e, srv = self.mk()                                           # fake server answers 404 on /tokenize
        with self.assertRaises(ContextOverflow):
            e.complete("word " * 5000, 700)                          # ~7,000 tokens by estimate: far too big for 4,096
        assert srv.tokenized and e._tokenize_ok is False             # asked once, then estimated
        c = e.complete("word " * 300, 700)                           # ~430 by estimate: fits, nothing shrunk
        assert c.n_predict == 700

    def test_overflow_is_a_clear_error(self):
        e, srv = self.mk()
        srv.tokenize = lambda text: [0] * 4090
        with self.assertRaises(ContextOverflow) as cm:
            e.complete("x", 700)
        assert cm.exception.over >= 700 - 6 and "does not fit" in str(cm.exception)
        assert not [1 for p, _ in srv.requests if p == "/completion"]          # nothing was sent

    def test_stop_by_window_counts_as_hit_limit(self):
        e, srv = self.mk()
        srv.extra_reply = {"stop_type": "limit", "truncated": True, "tokens_evaluated": 77}
        c = e.complete("hello", 700)
        assert c.hit(700) and c.truncated and c.tokens_evaluated == 77 and c.stop_type == "limit"
        assert not Completion("x", gen_tokens=5).hit(700) and Completion("x", gen_tokens=700).hit(700)
        assert Completion("x", gen_tokens=5, stop_type="limit").hit(700)


class CacheCapTests(unittest.TestCase):
    def test_the_prompt_cache_is_always_capped(self):
        for prof in (set(), {"kv8"}, {"split"}):
            a = config.brain_args(prof, {})
            assert a[a.index("--cache-ram") + 1] == "1024", prof

    def test_lower_when_free_ram_is_low_and_env_wins(self):
        with mock.patch.object(config, "free_ram_gb", lambda: 1.5):
            assert config.brain_args(set(), {})[config.brain_args(set(), {}).index("--cache-ram") + 1] == "512"
        with mock.patch.object(config, "free_ram_gb", lambda: 0.6):
            assert config.cache_ram_mb({}) == 256
        with mock.patch.object(config, "free_ram_gb", lambda: 0.6):
            assert config.cache_ram_mb({"ATLAS_CACHE_RAM_MB": "100"}) == 100
        assert "--cache-ram" in config.big_args({}) and "--cache-ram" in config.reflex_args(set(), {})


class SamplingTests(EngineCase):
    def test_default_is_the_qwen_setting_and_greedy_is_the_old_one(self):
        e = self.make(args=["-c", "8192", "-np", "2"])
        e.complete("hi", 10)
        sent = [b for p, b in self.started[-1].server.requests if p == "/completion"][-1]
        assert (sent["temperature"], sent["top_p"], sent["top_k"], sent["presence_penalty"]) == (0.7, 0.8, 20, 1.0)
        assert sent["seed"] == config.SAMPLING_SEED
        with mock.patch.object(config, "SAMPLING", "greedy"):
            e.complete("hi again", 10)
        sent = [b for p, b in self.started[-1].server.requests if p == "/completion"][-1]
        assert sent["temperature"] == 0 and "top_k" not in sent

    def test_atlas_exposes_the_setting(self):
        from atlas.ladder import Atlas
        assert Atlas.sampling.fget(object()) == config.SAMPLING == "qwen"
        with mock.patch.object(config, "SAMPLING", "greedy"):
            assert Atlas.sampling.fget(object()) == "greedy"

    def test_candidates_get_different_seeds(self):
        e = self.make(args=["-c", "8192", "-np", "5"])
        e.complete_many("prompt", 3, 20)
        seeds = sorted(b["seed"] for p, b in self.started[-1].server.requests if p == "/completion" and b.get("n_predict") == 20)
        assert seeds == [config.SAMPLING_SEED + i for i in range(3)]


class FingerprintTests(EngineCase):
    def test_every_option_that_changes_the_memory_changes_the_fingerprint(self):
        base = self.make(args=["-c", "8192", "-np", "2"])._signature()
        for extra in (["-fa", "on"], ["-ctk", "q8_0"], ["-ctv", "q8_0"], ["-md", "x.gguf"]):
            assert self.make(args=["-c", "8192", "-np", "2"] + extra)._signature() != base, extra
        assert self.make(args=["-c", "4096", "-np", "2"])._signature() != base
        with mock.patch.object(config, "PROMPT_FORMAT", "99"):
            assert self.make(args=["-c", "8192", "-np", "2"])._signature() != base
        m = self.tmp / "model.gguf"
        m.write_bytes(b"1")
        one = self.make(args=["-c", "8192", "-np", "2"]).fingerprint()
        os.utime(m, (1000, 1000))
        assert self.make(args=["-c", "8192", "-np", "2"]).fingerprint() != one      # same size, other modification time

    def test_saved_reading_file_names_follow_the_fingerprint(self):
        a = self.make(args=["-c", "8192", "-np", "2"])
        b = self.make(args=["-c", "8192", "-np", "2", "-fa", "on"])
        a.warm_prefix(sysblock("brain"))
        b.warm_prefix(sysblock("brain"))
        assert len([f for f in (self.tmp / "kv").iterdir() if f.name.startswith("brain-")]) == 2
        assert "restored" in self.make(args=["-c", "8192", "-np", "2"]).warm_prefix(sysblock("brain"))


class ForkFileTests(EngineCase):
    def test_fork_file_is_unique_and_removed(self):
        e = self.make(args=["-c", "20480", "-np", "5"])
        e.complete_many("prompt", 3, 20)
        e.complete_many("prompt two", 3, 20)
        srv = self.started[-1].server
        names = [b["filename"] for p, b in srv.requests if p == "/slots/1?action=save"]
        assert len(names) == 2 and names[0] != names[1] and all(n.startswith("fork-") and n != "fork.bin" for n in names)
        assert not [f for f in (self.tmp / "kv").iterdir() if f.name.startswith("fork")]


# ---------------------------------------------------------------------------------------------- fix 1: the 8B swap
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

from atlas import swap  # noqa: E402
from atlas import ladder  # noqa: E402
from tests.test_atlas import FakeEngine, Step2Base  # noqa: E402


class FakeProc:
    def poll(self):
        return None


class Eng:
    """An engine that writes its life to a shared log."""
    def __init__(self, name, log, running=True, fail_start=False, replies=()):
        self.name, self.log, self.fail_start = name, log, fail_start
        self.proc = FakeProc() if running else None
        self.external, self.load_seconds, self.replies = False, 3.0, list(replies)
        self.prompts = []

    def stop(self):
        self.log.append(f"stop {self.name}")
        self.proc = None

    def start(self):
        if self.fail_start:
            self.log.append(f"start {self.name} FAILS")
            raise RuntimeError("no memory")
        self.log.append(f"start {self.name}")
        self.proc = FakeProc()

    def save_slot(self, name, slot=0):
        self.log.append(f"save {name[:5]}")

    def restore_slot(self, name, slot=0):
        self.log.append(f"restore {name[:5]}")

    def complete(self, prompt, n=100, schema=None):
        self.log.append(f"complete {self.name}")
        self.prompts.append(prompt)
        return Completion(self.replies.pop(0), 10, 5)


class SwapTests(unittest.TestCase):
    def make(self, free=8.0, big_fail=False, size=4_900_000_000, ticks=None):
        self.log = []
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        model = Path(d.name) / "8b.gguf"
        model.write_bytes(b"x")
        self.brain, self.reflex = Eng("brain", self.log), Eng("reflex", self.log)
        self.big = Eng("escalate", self.log, running=False, fail_start=big_fail, replies=["better 1", "better 2"])
        clock = iter(range(0, 1000, 1)).__next__
        sw = swap.Swapper(self.brain, self.reflex, model, ["-dev", "Vulkan1", "-ngl", "20"], free_ram=lambda: free,
                          make_engine=lambda m, p, a: self.big, clock=lambda: float(clock()))
        sw.need_gb = lambda: swap.cpu_share_gb(size, sw.args) + swap.CPU_MARGIN_GB
        return sw

    def test_cpu_share_counts_only_layers_on_the_processor(self):
        assert abs(swap.cpu_share_gb(4.9e9, ["-dev", "Vulkan1", "-ngl", "20"]) - 4.9 * 16 / 36) < 1e-9
        assert abs(swap.cpu_share_gb(4.9e9, ["-dev", "none", "-ngl", "0"]) - 4.9) < 1e-9
        assert swap.cpu_share_gb(4.9e9, ["-dev", "Vulkan1", "-ngl", "99"]) == 0

    def test_order_of_the_swap_and_the_timings(self):
        sw = self.make()
        got, rep = sw.run([lambda e: e.complete("a").text, lambda e: e.complete("b").text])
        assert got == ["better 1", "better 2"] and rep.ok and rep.slot_saved and rep.slot_restored
        assert self.log == ["save swap-", "stop reflex", "stop brain", "start escalate", "complete escalate", "complete escalate",
                            "stop escalate", "start brain", "restore swap-", "start reflex"]
        t = rep.timings()
        assert t["swap_out_s"] > 0 and t["load_s"] == 3.0 and t["swap_back_s"] > 0 and t["run_s"] > 0

    def test_not_enough_ram_skips_cleanly_and_the_4b_comes_back(self):
        sw = self.make(free=2.0)                  # needs 4.9 x 16/36 + 0.5 = 2.68 GB after the 4B is stopped
        got, rep = sw.run([lambda e: e.complete("a").text])
        assert got == [None] and not rep.ok and "not enough free memory" in rep.note and "2.7 GB needed" in rep.note
        assert "start escalate" not in self.log and self.log[-3:] == ["start brain", "restore swap-", "start reflex"]

    def test_the_8b_that_will_not_start_still_restores_the_4b(self):
        sw = self.make(big_fail=True)
        got, rep = sw.run([lambda e: e.complete("a").text])
        assert got == [None] and "did not start" in rep.note and self.brain.proc is not None and self.reflex.proc is not None
        assert self.log[-3:] == ["start brain", "restore swap-", "start reflex"]

    def test_a_job_that_raises_does_not_stop_the_others(self):
        sw = self.make()
        def boom(e): raise RuntimeError("x")
        got, rep = sw.run([boom, lambda e: e.complete("b").text])
        assert got == [None, "better 1"] and any("escalation 1 failed" in n for n in rep.notes) and rep.ok


class SwapInAtlas(Step2Base):
    REQ = "Using notes.md write two replies to Tanaka Corp that offer $4,000, save them to out/a.md and out/b.md"
    SRC = {"notes.md": "Atlas is a local assistant. It saves routines and runs them offline on your laptop."}
    BAD = "Hello team, thanks for asking about Atlas. It saves routines and runs offline."
    FEATS = ("fast", "limits", "ledger", "escalate")

    def atlas_with_swap(self, brain_replies):
        log = []
        a = self.atlas([], self.SRC, self.FEATS)
        class Brain(Eng, FakeEngine):
            def __init__(s, replies):
                Eng.__init__(s, "brain", log)
                FakeEngine.__init__(s, replies)
            complete = FakeEngine.complete
        a.brain = Brain(brain_replies)
        a.reflex = Eng("reflex", log, replies=['{"simple": false, "action": "final", "args": {}, "answer": ""}'])
        big = Eng("escalate", log, running=False, replies=["Dear Tanaka Corp, Atlas runs offline. Our price is $4,000.",
                                                           "Tanaka Corp, we offer Atlas for $4,000 and it works offline."])
        model = Path(self.root) / "Qwen3-8B.gguf"
        model.write_bytes(b"x")
        orig_big_model, orig = ladder.config.big_model, ladder.Swapper
        ladder.config.big_model = lambda env=None: model
        class S(orig):
            def __init__(s, brain, reflex, m, args=None, **kw):
                super().__init__(brain, reflex, m, args, free_ram=lambda: 16.0, make_engine=lambda *x: big)
        ladder.Swapper = S
        self.addCleanup(lambda: (setattr(ladder.config, "big_model", orig_big_model), setattr(ladder, "Swapper", orig)))
        return a, log, big

    def test_all_escalations_of_a_task_share_one_swap(self):
        facts = {"facts": []}
        a, log, big = self.atlas_with_swap([facts, self.BAD, self.BAD + " Soon.", facts, self.BAD + " Other angle.",
                                           self.BAD + " Other angle again."])
        r = a.handle(self.REQ)
        swaps = [c for c in r.calls if c["kind"] == "swap"]
        assert len(swaps) == 1 and {"swap_out_s", "load_s", "swap_back_s"} <= set(swaps[0]), r.calls
        assert log.count("start escalate") == 1 and log.count("stop brain") == 1 and log.count("start brain") == 1, log
        assert log.index("stop brain") > max(i for i, x in enumerate(log) if x == "complete brain") if "complete brain" in log else True
        assert [c["kind"] for c in r.calls].count("escalate") == 2
        assert any("swap_out_s=" in n for n in r.notes)
        assert "$4,000" in self.out(a, "out/a.md") and "$4,000" in self.out(a, "out/b.md")

    def test_a_failed_swap_keeps_the_4b_drafts_and_says_why(self):
        facts = {"facts": []}
        a, log, big = self.atlas_with_swap([facts, self.BAD, self.BAD + " Soon.", facts, self.BAD + " Other angle.",
                                           self.BAD + " Other angle again."])
        big.fail_start = True
        r = a.handle(self.REQ)
        assert a.brain.proc is not None and "start brain" in log and r.verified is False
        assert any("did not start" in n for n in r.notes)
        assert "Soon." in self.out(a, "out/a.md") or "Hello" in self.out(a, "out/a.md")


# ---------------------------------------------------------------------------------------------- fix 2 (Atlas side), 5, 6
from atlas.ladder import Atlas  # noqa: E402
from atlas.engine import chat_prompt  # noqa: E402


class Overflowing(FakeEngine):
    """Raises ContextOverflow for the first prompt it sees (as the real engine does when it cannot fit it)."""
    def __init__(self, replies, fail_first=1, window=4096):
        super().__init__(replies)
        self.fail_first, self.window = fail_first, window

    def slot_ctx(self):
        return self.window

    def complete(self, prompt, n_predict=512, schema=None):
        if self.fail_first and n_predict >= 100:
            self.fail_first -= 1
            self.seen = getattr(self, "seen", []) + [prompt]
            raise ContextOverflow(3900, n_predict, self.window)
        return super().complete(prompt, n_predict, schema)


class OverflowTrimming(Step2Base):
    BIG = {"notes.md": "Atlas saves routines. " + "Detail line about the offer and the price list. " * 400}
    REQ = "Using notes.md write a short note about Atlas and save it to out/n.md"

    def test_overflow_cuts_the_materials_and_repeats_the_call(self):
        a = self.atlas([], self.BIG, ("fast", "limits"))
        a.brain = Overflowing(["Atlas saves routines."])
        r = a.handle(self.REQ)
        assert r.ok and "Atlas saves routines" in self.out(a, "out/n.md")
        first, second = a.brain.seen[0], a.brain.prompts[-1]
        assert len(second) < len(first) and a._cut > 0
        assert any("did not fit the window" in n for n in r.notes), r.notes

    def test_the_cut_belongs_to_one_task(self):
        a = self.atlas([], self.BIG, ("fast", "limits"))
        a.brain = Overflowing(["Atlas saves routines.", "Atlas saves routines."])
        a.handle(self.REQ)
        assert a._cut > 0
        a.handle(self.REQ.replace("n.md", "m.md"))       # a new task starts without the cut
        assert a._cut == 0


class Layout(Step2Base):
    FILES = {"b.md": "Beta file text.", "a.md": "Alpha file text.", "c.md": "Gamma file text."}
    REQ = "Using a.md, b.md and c.md write a short note and save it to out/n.md"

    def test_materials_sorted_by_path_then_request_then_question(self):
        a = self.atlas([], {}, ("fast",))
        src = [self.REQ, "[file: b.md]\nB", "[file: a.md]\nA", "SHEET"]
        block = Atlas._task_block(self.REQ, src)
        assert block.index("[file: a.md]") < block.index("[file: b.md]") < block.index("SHEET") < block.index("Task: " + self.REQ)
        assert block.endswith("Task: " + self.REQ) and block.startswith("--- material 1 ---")

    def test_a_sheet_added_later_does_not_change_how_a_file_is_shown(self):
        big = "[file: a.md]\n" + "word " * 3000
        before = Atlas._shown(["r", big], None, 1500, {"a.md"})
        after = Atlas._shown(["r", big, "[sheet]\nsum 3"], None, 1500, {"a.md"})
        assert before[0] == after[0] and after[1].startswith("[sheet]")

    def test_every_writer_side_call_shares_the_materials_prefix(self):
        a = self.atlas([{"facts": []}, "A note about all three."], self.FILES, ("fast", "limits", "ledger"))
        a.handle(self.REQ)
        ledger_prompt, write_prompt = a.brain.prompts[0], a.brain.prompts[1]
        import os
        head = ledger_prompt[:ledger_prompt.index("Task: ")]
        assert head.startswith(chat_prompt(Atlas.WRITER_SYSTEM, [("user", "")]).split("<|im_start|>assistant")[0].removesuffix("<|im_end|>\n"))
        assert write_prompt.startswith(head) and len(os.path.commonprefix([ledger_prompt, write_prompt])) > len(head) + len("Task: " + self.REQ)
        assert write_prompt.index("Write the content of") > write_prompt.index("Task: " + self.REQ)


class WarmUp(Step2Base):
    def test_the_brain_warms_the_writer_prefix_and_every_writer_prompt_starts_with_it(self):
        a = self.atlas([], {}, ("fast",))
        seen = {}
        a.reflex.warm_prefix = lambda p: seen.__setitem__("reflex", p)
        a.brain.warm_prefix = lambda p: seen.__setitem__("brain", p)
        a.warm_up(wait=True)
        assert seen["brain"] == a.writer_prefix() and seen["reflex"].startswith("<|im_start|>system\nYou are Atlas's fast reflex")
        assert chat_prompt(Atlas.WRITER_SYSTEM, [("user", "Task: x")]).startswith(seen["brain"])
        assert not chat_prompt(a.brain_sys, [("user", "x")]).startswith(seen["brain"])
