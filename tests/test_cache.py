"""The organised SSD cache (atlas/cache.py) and its wiring behind the feature 'cache'."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from atlas import cache as cm, config
from atlas.cache import Cache
from tests.test_atlas import FakeEngine, Step2Base, NOT_SIMPLE
from tests.test_engine import EngineCase, setUpModule, tearDownModule  # noqa: F401


class CacheBase(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)
        self.c = Cache(self.tmp / "cache", cap_mb=1)

    def tearDown(self):
        self.c.close()
        self._d.cleanup()

    def file(self, name, text):
        p = self.tmp / name
        p.write_text(text, encoding="utf-8")
        return p

    def blob(self, size=100):
        name = self.c.new_blob_name()
        (self.c.blobs / name).write_bytes(b"x" * size)
        return name


class RowsAndInvalidation(CacheBase):
    def test_get_put_hit_and_stats(self):
        assert self.c.get("facts", "k", "F1") is None
        self.c.put("facts", "k", "F1", value='["a"]', seconds=7)
        row = self.c.get("facts", "k", "F1")
        assert row["value"] == '["a"]'
        self.c.hit(row)
        st = self.c.stats()["facts"]
        assert (st["entries"], st["hits"], st["misses"], st["seconds_saved"]) == (1, 1, 1, 7.0)
        assert "facts" in self.c.report() and "total seconds saved: 7.0" in self.c.report()

    def test_another_fingerprint_is_never_used(self):
        self.c.put("facts", "k", "F1", value="x")
        assert self.c.get("facts", "k", "F2") is None and self.c.get("facts", "k", "F1")

    def test_changed_file_invalidates_every_row_that_contains_it(self):
        a, b = self.file("a.md", "one"), self.file("b.md", "two")
        self.c.put("facts", "r1", "F", value="1", deps=[(a, self.c.file_sha(a)), (b, self.c.file_sha(b))])
        self.c.put("piece", "r2", "F", value="2", deps=[(a, self.c.file_sha(a))])
        self.c.put("piece", "r3", "F", value="3", deps=[(b, self.c.file_sha(b))])
        a.write_text("one changed", encoding="utf-8")
        assert self.c.get("facts", "r1", "F") is None and self.c.get("piece", "r2", "F") is None
        assert self.c.get("piece", "r3", "F")                                   # untouched file: kept

    def test_sweep_removes_rows_of_changed_or_deleted_files(self):
        a, b = self.file("a.md", "one"), self.file("b.md", "two")
        self.c.put("facts", "r1", "F", value="1", deps=[(a, self.c.file_sha(a))])
        self.c.put("facts", "r2", "F", value="2", deps=[(b, self.c.file_sha(b))])
        a.write_text("changed!", encoding="utf-8")
        b.unlink()
        assert self.c.sweep() == 2 and self.c.stats()["facts"]["entries"] == 0

    def test_hash_only_when_stat_changed(self):
        a = self.file("a.md", "one")
        first = self.c.file_sha(a)
        with mock.patch.object(cm.hashlib, "sha256", side_effect=AssertionError("hashed again")):
            assert self.c.file_sha(a) == first                                  # same mtime + size: no hashing
        os.utime(a, (1000, 1000))
        assert self.c.file_sha(a) == first                                      # touched: hashed again, same content

    def test_blob_is_removed_with_its_row_and_missing_blob_is_a_miss(self):
        n = self.blob()
        self.c.put("prefix", "p", "F", file=n)
        (self.c.blobs / n).unlink()
        assert self.c.get("prefix", "p", "F") is None and self.c.stats()["prefix"]["entries"] == 0
        n2 = self.blob()
        i = self.c.put("prefix", "q", "F", file=n2)
        self.c.delete(i)
        assert not (self.c.blobs / n2).exists()

    def test_eviction_by_lowest_hits_x_seconds_saved_per_byte(self):
        c = Cache(self.tmp / "small", cap_mb=0.0003)                            # ~314 bytes
        n1, n2, n3 = (self.blob_in(c, 120) for _ in range(3))
        i1 = c.put("prefix", "1", "F", file=n1, seconds=5)
        i2 = c.put("prefix", "2", "F", file=n2, seconds=5)
        c.hit(c.get("prefix", "1", "F"))                                         # row 1 earned time, row 2 did not
        c.put("prefix", "3", "F", file=n3, seconds=5)                            # over the cap: the row with the lowest score goes
        left = {r["key"] for r in c.db.execute("SELECT key FROM entries")}
        assert left == {"1", "3"} and not (c.blobs / n2).exists() and (c.blobs / n1).exists()
        assert c.prefix_bytes() <= c.cap
        c.close()

    def blob_in(self, c, size):
        name = c.new_blob_name()
        (c.blobs / name).write_bytes(b"x" * size)
        return name


class PrefixWithEngine(EngineCase):
    def setUp(self):
        super().setUp()
        self.c = Cache(self.tmp / "cache")
        self.addCleanup(self.c.close)

    def test_materials_prefix_is_read_once_saved_then_loaded_even_after_a_restart(self):
        text = "<|im_start|>system\nwriter<|im_end|>\n<|im_start|>user\n--- material 1 ---\n" + "price line\n" * 200
        e = self.make(args=["-c", "8192", "-np", "2"])
        note = cm.prime_prefix(self.c, e, text)
        assert "saved to the cache" in note
        blobs = list((self.c.blobs).iterdir())
        assert len(blobs) == 1 and not [f for f in (self.tmp / "kv").iterdir() if f.name.startswith("cache-")]   # moved out of the server's folder
        e.stop()
        e2 = self.make(args=["-c", "8192", "-np", "2"])
        e2.start()
        assert "restored from the cache" in cm.prime_prefix(self.c, e2, text)
        srv = self.started[-1].server
        assert srv.slots[0] == text + "x" or srv.slots[0].startswith(text)
        assert self.c.stats()["prefix"]["hits"] == 1
        assert not [f for f in (self.tmp / "kv").iterdir() if f.name.startswith("cache-")]                        # staged link removed

    def test_another_engine_setup_never_uses_the_row(self):
        text = "<|im_start|>system\nw<|im_end|>\n" + "x" * 300
        a = self.make(args=["-c", "8192", "-np", "2"])
        cm.prime_prefix(self.c, a, text)
        b = self.make(args=["-c", "8192", "-np", "2", "-fa", "on"])
        assert "saved to the cache" in cm.prime_prefix(self.c, b, text)
        assert self.c.stats()["prefix"]["entries"] == 2

    def test_a_server_that_cannot_save_is_skipped_without_error(self):
        e = self.make(args=["-c", "8192", "-np", "2"])
        e.start()
        self.started[-1].server.fail_save = True
        assert "not saved" in cm.prime_prefix(self.c, e, "abc" * 100)
        assert "cannot save" in cm.prime_prefix(self.c, e, "abc" * 100) and self.c.stats()["prefix"]["entries"] == 0

    def test_a_blob_the_engine_will_not_load_is_forgotten(self):
        text = "t" * 400
        e = self.make(args=["-c", "8192", "-np", "2"])
        cm.prime_prefix(self.c, e, text)
        blob = next(self.c.blobs.iterdir())
        blob.write_text("BROKEN" + blob.read_text())
        e.stop()
        e2 = self.make(args=["-c", "8192", "-np", "2"])
        assert "saved to the cache" in cm.prime_prefix(self.c, e2, text)       # damaged: read again and saved afresh
        assert self.c.stats()["prefix"]["entries"] == 1


FILES = {"faq.md": "# FAQ\nEvery new client gets a 30-day free trial. Support hours: 9 to 5."}
ASK = "Using faq.md, write a short note about the offer and save it to out/note.md. Sign off as Hanako."
GOOD = "Welcome! Enjoy a 30-day free trial. Hanako"
FEATS = ("fast", "limits", "ledger", "cache")


class WiredIn(Step2Base):
    def atlas_c(self, brain, files=FILES, features=FEATS):
        a = self.atlas(brain, files, features)
        a.cache = Cache(self.root / f"cache{self.n}")
        self.addCleanup(a.cache.close)
        return a

    def test_off_by_default(self):
        assert "cache" not in config.FEATURES
        a = self.atlas([], {}, ("fast",))
        assert a.cache is None

    def test_a_finished_piece_is_reused_without_any_model_call(self):
        a = self.atlas_c([{"facts": ["30-day free trial"]}, GOOD])
        r = a.handle(ASK)
        assert r.verified is True and a.brain.calls == 2 and a.cache.stats()["piece"]["entries"] == 1
        b = self.atlas([], FILES, FEATS)                       # another run (another folder, same files), same cache
        b.cache = a.cache
        r2 = b.handle(ASK)
        assert b.brain.calls == 0 and r2.ok and r2.verified is True, (r2.answer, r2.notes)
        assert self.out(b, "out/note.md") == self.out(a, "out/note.md") and GOOD in self.out(b, "out/note.md")
        assert any(s.get("action") == "write(cache)" for s in r2.steps)
        assert a.cache.stats()["piece"]["hits"] == 1

    def test_facts_are_reused_when_only_the_piece_cannot_be(self):
        a = self.atlas_c([{"facts": ["30-day free trial"]}, GOOD])
        a.handle(ASK)
        b = self.atlas([GOOD], FILES, FEATS + ("types",))      # another feature set: the piece is another key, the facts are not
        b.cache = a.cache
        r = b.handle(ASK)
        assert b.brain.calls == 1, b.brain.calls                # only the writing: the ledger question came from the cache
        assert any("ledger: reused from the cache" in n for n in r.notes) and a.cache.stats()["facts"]["hits"] == 1
        assert [c["kind"] for c in r.calls] == ["write"]

    def test_a_changed_input_file_removes_its_rows(self):
        a = self.atlas_c([{"facts": ["30-day free trial"]}, GOOD])
        a.handle(ASK)
        st = a.cache.stats()
        assert st["piece"]["entries"] == 1 and st["facts"]["entries"] == 1
        a.tools.write_file("faq.md", FILES["faq.md"] + "\nNew line.")
        assert a.cache.sweep() == 2
        assert a.cache.stats()["piece"]["entries"] == 0 and a.cache.stats()["facts"]["entries"] == 0

    def test_the_owner_can_approve_a_piece_with_failing_checks(self):
        a = self.atlas_c([{"facts": ["30-day free trial"]}, "Welcome! Hanako", "Welcome! Hanako again"])
        r = a.handle(ASK)
        assert r.verified is False and a.cache.stats()["piece"]["entries"] == 0
        a._store_pieces(ASK, a._piece_context(ASK, {"faq.md": FILES["faq.md"]}), {"out/note.md": "Welcome! Hanako"}, r, {}, approved=True)
        assert a.cache.stats()["piece"]["entries"] == 1

    def test_a_piece_with_failing_checks_is_not_stored(self):
        a = self.atlas_c([{"facts": ["30-day free trial"]}, "Welcome! Hanako", "Welcome! Hanako again"])
        r = a.handle(ASK)
        assert r.verified is False and a.cache.stats()["piece"]["entries"] == 0


class Primed(FakeEngine):
    def __init__(self, replies, kv):
        super().__init__(replies)
        self.kv, self.read, self.restored = kv, [], []

    def fingerprint(self): return "F1"
    def read_prefix(self, text): self.read.append(text)
    def save_slot(self, name, slot=0): (self.kv / name).write_text("slot")
    def restore_slot(self, name, slot=0): self.restored.append(name)


class PrefixInAtlas(WiredIn):
    def test_materials_are_primed_once_and_every_writer_prompt_starts_with_them(self):
        kv = self.root / "kvdir"
        kv.mkdir()
        with mock.patch.object(config, "KV", kv):
            a = self.atlas_c([{"facts": ["30-day free trial"]}, GOOD])
            a.brain = Primed([{"facts": ["30-day free trial"]}, GOOD], kv)
            r = a.handle(ASK)
            assert len(a.brain.read) == 1 and any("saved to the cache" in n for n in r.notes), r.notes
            assert all(p.startswith(a.brain.read[0]) for p in a.brain.prompts), "the writer calls must begin with the primed text"
            assert a.brain.read[0].startswith(a.writer_prefix()) and a.brain.read[0].endswith("\n\n")
            b = self.atlas([GOOD], FILES, FEATS + ("types",))
            b.cache = a.cache
            b.brain = Primed([{"facts": ["30-day free trial"]}, GOOD], kv)
            r2 = b.handle(ASK)
            assert b.brain.read == [] and len(b.brain.restored) == 1 and any("restored from the cache" in n for n in r2.notes), r2.notes
            assert a.cache.stats()["prefix"]["hits"] == 1

    def test_warm_up_uses_the_cache_for_the_system_cut(self):
        kv = self.root / "kvdir2"
        kv.mkdir()
        with mock.patch.object(config, "KV", kv):
            a = self.atlas_c([])
            a.brain = Primed([], kv)
            a.brain.warm_prefix = lambda p: (_ for _ in ()).throw(AssertionError("old way used"))
            a.reflex.warm_prefix = lambda p: "x"
            a.warm_up(wait=True)
            assert a.brain.read == [a.writer_prefix()] and "saved to the cache" in a.brain.restore_note


class StatsCommand(CacheBase):
    def test_cache_stats_command_prints_the_numbers_and_starts_no_engine(self):
        import io
        from contextlib import redirect_stdout
        from atlas import __main__ as m
        self.c.put("facts", "k", "F", value="v", seconds=3)
        self.c.hit(self.c.get("facts", "k", "F"))
        buf = io.StringIO()
        with mock.patch.object(config, "CACHE_DIR", self.tmp / "cache"), mock.patch("sys.argv", ["atlas", "--cache-stats"]), \
                mock.patch.object(m, "Atlas", side_effect=AssertionError("no Atlas needed")), redirect_stdout(buf):
            m.sys.stdout.reconfigure = lambda **kw: None
            m.main()
        out = buf.getvalue()
        assert "facts" in out and "total seconds saved: 3.0" in out and "hits" in out
