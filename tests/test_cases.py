"""The case library (feature "cases", atlas/cases.py): what is saved, what is refused, retrieval, and the prompt."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from atlas import cases as cm, config, plan
from atlas.cases import Cases
from tests.test_atlas import NOT_SIMPLE, make

GOOD = "Welcome aboard! Enjoy a 30-day free trial of our service. Hanako"
REQ_A = "Using faq.md, write a short note about the offer and save it to out/note.md. Sign off as Hanako."
FILES = {"faq.md": "# FAQ\nEvery new client gets a 30-day free trial. Support hours: 9 to 5."}
BASE = ("fast", "ledger")


class Base(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._d.name)
        self.lib = Cases(self.root / "cases")
        self._env = mock.patch.dict(os.environ)
        self._env.start()
        os.environ.pop("ATLAS_CASES_READONLY", None)
        os.environ.pop("ATLAS_CASES_K", None)
        self._cfg = mock.patch.object(config, "CASES_DIR", self.root / "cases")
        self._cfg.start()

    def tearDown(self):
        self._cfg.stop()
        self._env.stop()
        self.lib.close()
        self._d.cleanup()

    def put(self, request, text=GOOD + " extra words to be long enough", kind="text", source="checked", path="o.md"):
        return self.lib.add(request, path, text, kind, source, cert=[] if source == "checked" else None)

    def atlas(self, brain, features=BASE + ("cases",), files=FILES):
        self.n = getattr(self, "n", 0) + 1
        a = make(self.root / f"a{self.n}", brain=brain, reflex=[NOT_SIMPLE], features=features)
        for name, text in files.items():
            a.tools.write_file(name, text)
        return a


class SaveRules(Base):
    def test_checked_needs_clean_certificate(self):
        assert self.lib.add("r one", "o.md", GOOD, "text", "checked", cert=[])[0] == "saved"
        for cert in (None, ["missing: x"], ["unsure: $40 vs $30"]):
            assert self.lib.add("r two", "o.md", GOOD + str(cert), "text", "checked", cert=cert)[0].startswith("refused")
        assert self.lib.stats()["count"] == 1

    def test_each_refusal(self):
        for why in ({"by_code": True}, {"from_cache": True}, {"repaired_by_8b": True}, {"ledger_ran": False}):
            got, _ = self.lib.add("r", "o.md", GOOD + str(why), "text", "checked", cert=[], **why)
            assert got.startswith("refused"), why
        for note in ("agree: unsure: $40 vs $30", "Not verified: x", "invented number 77", "numbers not found in the sources"):
            assert self.lib.add("r", "o.md", GOOD + note, "text", "checked", cert=[], notes=["fine", note])[0].startswith("refused")
        assert self.lib.stats()["count"] == 0
        assert self.lib.add("r", "o.md", "tiny", "text", "approved")[0].startswith("refused")      # too short
        assert self.lib.add("r", "o.md", "x" * (cm.MAX_ONE + 1), "text", "approved")[0].startswith("refused")

    def test_readonly_env_refuses_everything(self):
        os.environ["ATLAS_CASES_READONLY"] = "1"
        assert self.lib.add("r", "o.md", GOOD, "text", "checked", cert=[])[0].startswith("refused")
        assert self.lib.add("r", "o.md", GOOD, "text", "approved")[0].startswith("refused")
        assert "READ-ONLY" in self.lib.report()

    def test_dedupe_and_upgrade_to_approved(self):
        a = self.put("write a note about trial")
        assert a[0] == "saved"
        assert self.lib.add("other words entirely", "o.md", "  " + GOOD + " extra words to be long enough\n", "text", "checked", cert=[])[0] == "duplicate"
        assert self.lib.stats()["count"] == 1
        assert self.lib.add("r", "o.md", GOOD + " extra words to be long enough", "text", "approved")[0] == "duplicate"
        assert self.lib.stats()["by_source"] == {"approved": 1}

    def test_eviction_checked_first_least_used_then_oldest_approved_last(self):
        ids = {}
        for i, src in enumerate(["approved", "checked", "checked", "approved"]):
            ids[i] = self.put(f"request number {i} alpha", f"{GOOD} body number {i} padding padding", source=src)[1]
        self.lib.used([ids[1]])                                     # case 2 is the least used checked one
        assert self.lib.evict(max_cases=3) == 1
        left = {r["id"] for r in self.lib.db.execute("SELECT id FROM cases")}
        assert left == {ids[0], ids[1], ids[3]}
        self.lib.evict(max_cases=2)                                  # then the other checked one
        assert {r["source"] for r in self.lib.db.execute("SELECT source FROM cases")} == {"approved"}
        self.lib.evict(max_cases=1)                                  # only now an approved one, the older goes first... least used/oldest
        assert self.lib.stats()["count"] == 1

    def test_new_case_survives_its_own_cap_and_size_cap(self):
        with mock.patch.object(cm, "MAX_CASES", 2):
            for i in range(4):
                self.put(f"request {i} beta", f"{GOOD} unique body {i} padding padding")
        assert self.lib.stats()["count"] == 2
        newest = self.lib.db.execute("SELECT MAX(id) FROM cases").fetchone()[0]
        assert self.lib.db.execute("SELECT 1 FROM cases WHERE id=?", (newest,)).fetchone()
        with mock.patch.object(cm, "MAX_BYTES", 300):
            self.put("request big gamma", "z" * 250 + " padding words")
        assert self.lib.stats()["bytes"] <= 300 or self.lib.stats()["count"] == 1


class Retrieval(Base):
    def setUp(self):
        super().setUp()
        self.put("write a friendly email to a client about the trial offer", "Subject: Trial\nHello! Enjoy your trial offer. Hanako", "email")
        self.put("write an x post announcing the trial offer", "Trial offer is live! Join today for a free trial of Atlas.", "x-post")
        self.put("write python code to slugify strings", "def slugify(t):\n    return t.lower().replace(' ', '-')\n", "code")

    def test_same_kind_similar_first(self):
        got = self.lib.find("email the client about our trial offer", "email", k=2)
        assert got and got[0][1]["kind"] == "email"
        got = self.lib.find("x post about the trial offer", "x-post", k=2)
        assert got[0][1]["kind"] == "x-post"

    def test_threshold_and_k(self):
        assert self.lib.find("quarterly tax filing deadlines accounting", "email") == []
        assert self.lib.find("", "email") == []
        assert len(self.lib.find("trial offer", "email", k=1)) <= 1
        os.environ["ATLAS_CASES_K"] = "0"
        assert self.lib.find("trial offer client email", "email") == []

    def test_other_kind_needs_higher_score(self):
        for q in ("trial offer client", "slugify strings python", "x post trial"):
            for score, row in self.lib.find(q, "doc", k=3, min_score=0.2):
                assert score >= 0.2 * cm.OTHER_KIND_FACTOR - 1e-9, (q, score, row["kind"])      # none is of kind doc

    def test_block_labels_cuts_and_trims(self):
        long = "word " * 3000
        self.put("write a long document about the trial offer client", long, "doc")
        found = self.lib.find("document about the trial offer client", "doc", k=2)
        text, ids = cm.block(found)
        assert text.startswith("--- Example of a good answer to a similar earlier request (for structure and tone only")
        assert "do NOT apply here" in text and ids
        assert plan.tokens(text) < 2 * (cm.EXAMPLE_TOKENS + 150)
        one, ids1 = cm.block(found, tokens_room=cm.EXAMPLE_TOKENS + 120)
        assert len(ids1) <= len(ids)
        assert cm.block(found, tokens_room=5) == ("", [])


class Prompt(Base):
    def run_task(self, features, replies=None):
        a = self.atlas(replies or [{"facts": ["30-day free trial"]}, GOOD], features)
        r = a.handle(REQ_A)
        return a, r

    def test_flag_off_prompt_is_byte_identical_and_no_db(self):
        self.put("write a note about the offer and trial for new clients", "Dear client, a 30-day free trial is on us. Regards Hanako")
        off, _ = self.run_task(BASE)
        base_prompts = list(off.brain.prompts)
        assert off.cases is None and "worked example" not in "".join(base_prompts) and "Example of a good answer" not in "".join(base_prompts)
        ref = self.atlas([{"facts": ["30-day free trial"]}, GOOD], BASE)
        ref.handle(REQ_A)
        assert ref.brain.prompts == base_prompts
        from atlas.ladder import Atlas
        assert Atlas._task_block("req", ["", "[file: a.md]\nhello"]) == Atlas._task_block("req", ["", "[file: a.md]\nhello"], examples="")

    def test_example_block_sits_right_before_task_and_after_materials(self):
        cid = self.put("write a note about the offer and trial for new clients", "Dear client, a 30-day free trial is on us. Regards Hanako")[1]
        a, r = self.run_task(BASE + ("cases",))
        p = a.brain.prompts[1]
        i_mat, i_ex, i_task = p.index("--- material 1 ---"), p.index("--- Example of a good answer"), p.index("Task: " + REQ_A)
        assert i_mat < i_ex < i_task
        assert "Dear client, a 30-day free trial is on us" in p[i_ex:i_task] and "do NOT apply here" in p[i_ex:i_task]
        assert any("case ids " + str(cid) in n for n in r.notes) and {"kind": "cases", "path": "out/note.md", "ids": [cid]} in r.calls
        assert self.lib.db.execute("SELECT uses FROM cases WHERE id=?", (cid,)).fetchone()[0] == 1
        assert "Example of a good answer" not in a.brain.prompts[0]          # the ledger call has none

    def test_budget_drops_examples_never_materials(self):
        self.put("write a note about the offer and trial for new clients", "Dear client, trial. " + "filler " * 700)
        a = self.atlas([{"facts": ["30-day free trial"]}, GOOD], BASE + ("cases",))
        a.brain.slot_ctx = lambda: 1400
        full = a._materials_text(REQ_A, ["", "[file: faq.md]\n" + FILES["faq.md"]], None, a._budget())
        a.handle(REQ_A)
        p = a.brain.prompts[1]
        assert "Example of a good answer" not in p and full in p and "Task: " + REQ_A in p

    def test_good_output_is_saved_and_bad_is_not(self):
        a = self.atlas([{"facts": ["30-day free trial"]}, GOOD], BASE + ("cases",))
        r = a.handle(REQ_A)
        assert r.verified is True
        assert self.lib.stats()["by_source"] == {"checked": 1}
        row = self.lib.db.execute("SELECT * FROM cases").fetchone()
        assert row["output"] == GOOD and row["source"] == "checked", dict(row)
        assert row["kind"] in ("text", "doc")
        a = self.atlas([{"facts": ["30-day free trial"]}, "Welcome aboard! Hanako", "Welcome aboard, friend. Hanako"], BASE + ("cases",))
        r = a.handle(REQ_A.replace("short note", "brief note"))
        assert r.verified is False
        assert self.lib.stats()["count"] == 1
        os.environ["ATLAS_CASES_READONLY"] = "1"
        a = self.atlas([{"facts": ["30-day free trial"]}, GOOD + " More words, a better version."], BASE + ("cases",))
        assert a.handle(REQ_A.replace("short note", "tiny note")).verified is True
        assert self.lib.stats()["count"] == 1

    def test_8b_only_repair_is_refused_by_the_library(self):
        a = self.atlas([{"facts": ["30-day free trial"]}, GOOD], BASE + ("cases",))
        got = a.cases.add("r", "o.md", GOOD + " 8b", "text", "checked", cert=[], repaired_by_8b=True)
        assert got[0].startswith("refused")


class Cli(Base):
    def run_cli(self, *args):
        class Out(io.StringIO):
            def reconfigure(self, **kw):
                pass
        out = Out()
        from atlas import __main__ as m
        with mock.patch.object(sys, "argv", ["atlas", *args]), redirect_stdout(out), mock.patch("atlas.__main__.Atlas") as A:
            try:
                m.main()
            except SystemExit as e:
                return out.getvalue(), e.code
            assert not A.called, "no engine may start"
        return out.getvalue(), 0

    def test_add_and_stats(self):
        req = self.root / "request.txt"
        outp = self.root / "reply.md"
        req.write_text("Write an email to a client about the trial", encoding="utf-8")
        outp.write_text("Subject: Trial\n\nHello, enjoy the free trial. Hanako", encoding="utf-8")
        text, code = self.run_cli("--cases-add", str(req), str(outp))
        assert code == 0 and text.startswith("saved") and "kind email" in text
        text, code = self.run_cli("--cases-add", str(req), str(outp))
        assert text.startswith("duplicate")
        text, _ = self.run_cli("--cases-stats")
        assert "1 of 500 cases" in text and "email" in text and "approved: 1" in text
        os.environ["ATLAS_CASES_READONLY"] = "1"
        outp.write_text("Subject: Other\n\nA completely different body of text.", encoding="utf-8")
        text, code = self.run_cli("--cases-add", str(req), str(outp))
        assert code == 1 and text.startswith("refused")
        text, code = self.run_cli("--cases-add", str(req))
        assert code == 2


if __name__ == "__main__":
    unittest.main()
