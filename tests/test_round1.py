"""Round 1 fixes (review findings): ledger wording, names, repair acceptance, ranking, pipeline."""
import tempfile
import unittest
from pathlib import Path

from atlas import ledger, plan
from atlas.ladder import Atlas, output_paths


class LedgerWording(unittest.TestCase):
    def probe(self, quote, source, text, request="Write a note."):
        src = [f"[file: a.md]\n{source}"]
        led = ledger.from_request(request, "n.md", ["n.md"])
        ledger.add_facts(led, request, src, [quote])
        assert led.items, "the fact was dropped"
        return ledger.check(led, text, "n.md")

    def test_same_fact_in_other_words_is_not_missing(self):
        assert not self.probe("Deadline: Dec 12", "Deadline: Dec 12.", "Please register by December 12.")
        assert not self.probe("$49/month", "Plan costs $49/month.", "It costs $49 per month.")
        assert not self.probe("$1.2 million", "Budget: $1.2 million.", "The budget is $1,200,000.")
        assert not self.probe("15% off", "Get 15% off today.", "You get a 15 percent discount.")

    def test_real_misses_still_flagged(self):
        assert self.probe("Deadline: Dec 12", "Deadline: Dec 12.", "Register by December 13.")
        assert self.probe("$49/month", "Plan costs $49/month.", "It costs $59 per month.")

    def test_text_fact_matches_on_content_words(self):
        assert not self.probe("free parking included", "We offer free parking, included.", "Parking is included and free.")
        assert self.probe("free parking included", "We offer free parking, included.", "Come by bus.")

    def test_style_words_are_not_required_names(self):
        led = ledger.from_request("Write a reply in a Friendly tone. Keep it Short. Save it to a.md", "a.md", ["a.md"])
        assert not [i for i in led.items if i.kind == "name"]
        led = ledger.from_request("Write to Hanako Tanaka about Acme. Save it to a.md", "a.md", ["a.md"], ["[file: x.md]\nAcme sells things"])
        assert {i.label for i in led.items if i.kind == "name"} == {"Hanako Tanaka", "Acme"}
        led = ledger.from_request('Write about "Zed" please. Save to a.md', "a.md", ["a.md"])
        assert [i.label for i in led.items if i.kind == "name"] == ["Zed"]


from tests.test_atlas import FakeEngine, NOT_SIMPLE, Step2Base, make  # noqa: E402

FAQ = {"faq.md": "# FAQ\nEvery new client gets a 30-day free trial. Support hours: 9 to 5."}
ASK = "Using faq.md, write a short note about the offer and save it to out/note.md. Sign off as Hanako."
LEDGER = ("fast", "limits", "ledger")


class RepairAcceptance(Step2Base):
    def test_repair_that_loses_a_figure_is_not_kept(self):
        a = self.atlas([{"facts": ["30-day free trial"]}, "Welcome! We are open 9 to 5. Hanako",
                        "Welcome! Enjoy a 30-day free trial. Hanako"], FAQ, LEDGER)
        r = a.handle(ASK)
        assert "9 to 5" in self.out(a, "out/note.md") and r.verified is False

    def test_repair_that_keeps_everything_and_fixes_is_kept(self):
        a = self.atlas([{"facts": ["30-day free trial"]}, "Welcome! We are open 9 to 5. Hanako",
                        "Welcome! We are open 9 to 5 and enjoy a 30-day free trial. Hanako"], FAQ, LEDGER)
        r = a.handle(ASK)
        assert r.verified is True and "30-day" in self.out(a, "out/note.md")

    def test_a_tie_is_not_kept(self):
        a = self.atlas([{"facts": ["30-day free trial"]}, "Welcome! We are open 9 to 5. Hanako",
                        "Hello! We are open 9 to 5. Hanako"], FAQ, LEDGER)
        a.handle(ASK)
        assert self.out(a, "out/note.md").startswith("Welcome!")

    def test_repair_prompt_asks_for_natural_addition(self):
        a = self.atlas([{"facts": ["30-day free trial"]}, "Welcome! Hanako", "Welcome! 30 days free. Hanako"], FAQ, LEDGER)
        a.handle(ASK)
        p = a.brain.prompts[2]
        assert "exactly as given" not in p and "naturally" in p and "missing: 30" in p

    def test_lost_helper(self):
        src = ["[file: f.md]\nOpen 9 to 5 at Acme Corp for $40 on December 12."]
        assert ledger.lost("Acme Corp, $40, December 12 and 9", "Acme Corp, $40, Dec 12 and 9", src) == []
        got = ledger.lost("Acme Corp, $40, December 12", "Hello there", src)
        assert set(got) == {"Acme Corp", "$40", "December 12"}
        assert ledger.lost("a $99 invention", "nothing", src) == []        # not in the sources: not a loss


from tests.test_step3 import CODE, ODD, REQ as CODE_REQ, SPEC, UP1, ManyEngine  # noqa: E402


class Ranking(Step2Base):
    def test_best_of_k_ranks_hard_failures_before_ledger_failures(self):
        req = "Using faq.md write a note to Tanaka Corp that offers $4,000, under 60 characters. Save it to out/n.md"
        short = "Dear Tanaka Corp, thanks for asking."                                # fits, misses one fact (1 ledger failure)
        long = "Dear Tanaka Corp, our price is $4,000 and we are very happy to help you with everything today."   # has both facts, too long (1 hard failure)
        a = self.atlas([], FAQ, LEDGER)
        a.brain = ManyEngine([{"facts": []}, long, short])
        old = __import__("atlas.config", fromlist=["x"]).TOURNAMENT_K
        import atlas.config as cfg
        cfg.TOURNAMENT_K = 2
        try:
            a._write(req, {"tool": "write_file", "args": {"path": "out/n.md", "instructions": ""}}, [req, "[file: faq.md]\n" + FAQ["faq.md"]],
                     {}, type("R", (), {"prompt_tokens": 0, "gen_tokens": 0, "steps": [], "cert": {}, "calls": [], "notes": []})())
        finally:
            cfg.TOURNAMENT_K = old
        assert self.out(a, "out/n.md").strip() == short


class AgreementNeedsThree(Step2Base):
    def test_two_candidates_keep_the_original_order_not_agreement(self):
        a = self.atlas([UP1, ODD, "assert shout('a') == 'A'"], SPEC, CODE + ("select",))
        a.handle(CODE_REQ)
        assert "upper" in self.out(a, "util.py")


import tests.test_atlas as ta  # noqa: E402


class RowsCertificate(Step2Base):
    def test_rows_output_is_verified_only_when_a_check_ran(self):
        files = {"invoices.csv": ta.RowsTests.CSV}
        a = self.atlas([ta.RowsTests.CHOICE], files, ("fast", "limits", "rows", "ledger"))
        r = a.handle(ta.RowsTests.REQ)
        assert r.verified is False and ledger.ROWS_NOTE in r.not_verified and r.answer.startswith("Not verified: rows:")
        a = self.atlas([ta.RowsTests.CHOICE], files, ("fast", "limits", "rows", "ledger", "types"))
        r = a.handle(ta.RowsTests.REQ)
        assert r.verified is True and r.cert["out/totals.csv"] == []




class OwnTests(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    DRAFT = "def conv(t):\n    if t == '':\n        raise ValueError('e')\n    return t.upper() if t in 'ab' else '?'\n"
    FIXED = DRAFT.replace("'ab'", "'abc'")

    def run_it(self, extra, features=("fast", "codecheck")):
        a = make(self.tmp, brain=[self.DRAFT, "assert conv('c') == 'C'"] + extra, reflex=[NOT_SIMPLE], features=set(features))
        a.tools.write_file("rules.md", ta.CodeCheckTests.SPEC)
        r = a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        return a, r, (self.tmp / "ws" / "code" / "c.py").read_text()

    def test_a_repair_that_only_satisfies_the_models_own_tests_is_not_kept(self):
        a, r, code = self.run_it(["```python\n" + self.FIXED + "```"] * 2)
        assert code == self.DRAFT
        w = [s for s in r.steps if s["action"] == "write(tournament)"][0]
        assert w["checks"]["repairs"] == 0 and w["checks"]["hard_fail"] == 0

    def test_failing_own_tests_alone_are_a_note_not_a_hard_failure(self):
        a, r, code = self.run_it(["```python\n" + self.FIXED + "```"] * 2)
        assert r.cert["code/c.py"] == ["code: own tests disagree (1)"], r.cert

    def test_own_tests_alone_do_not_call_the_8b(self):
        big = FakeEngine(["```python\n" + self.FIXED + "```"])
        a = make(self.tmp, brain=[self.DRAFT, "assert conv('c') == 'C'"], reflex=[NOT_SIMPLE], features={"fast", "codecheck", "escalate"})
        a._big = big
        a.tools.write_file("rules.md", ta.CodeCheckTests.SPEC)
        a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        assert big.calls == 0




class DeclinedCrystal(unittest.TestCase):
    def test_a_declined_overwrite_is_not_a_crystal_failure(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        tmp = Path(d.name)
        brain = [{"action": "write_file", "args": {"path": "hello.txt", "content": "Hello Atlas"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "Created hello.txt"}]
        a = make(tmp, brain=brain, reflex=[NOT_SIMPLE])
        c = a.handle("create a file hello.txt containing Hello Atlas").crystal
        a.tools.ask = lambda q: False                        # the owner says no to overwriting
        r = a.handle("create a file hello.txt containing Hello Again")
        crystal = a.store.items[c]
        assert crystal.fails == 0 and crystal.status != "broken"
        assert not r.ok and "declined" in r.answer and a.brain.calls == 2 and (tmp / "ws" / "hello.txt").read_text() == "Hello Atlas"


class OwnOutputsAreNotSources(Step2Base):
    FILES = {"msg.md": "Dana: Do you ship to Osaka? Thanks, Dana", "stats.md": "# Shipping\nWe ship to Osaka in 3 days.",
             "posts/old_reply.md": "# Old reply\nHello, an older answer by Atlas."}

    def pick_prompt(self, request, extra=()):
        a = self.atlas([{"files": ["none"]}, "We ship to Osaka in 3 days."], self.FILES, ("fast",))
        a.tools.write_file("posts/atlas_made.md", "# Atlas made this\nA draft Atlas wrote earlier.")
        a.memory.note_written("posts/atlas_made.md")                                      # recorded as Atlas's own
        (a.tools.workspace / "out").mkdir(exist_ok=True)
        (a.tools.workspace / "out" / "f4_linkedin.md").write_text("# LinkedIn\nOld post", encoding="utf-8")   # in out/: never a source
        a.handle(request)
        return a.brain.prompts[0]

    def test_files_atlas_wrote_are_not_offered_as_sources(self):
        p = self.pick_prompt("write a short reply to msg.md and save it to reply.md")
        assert "stats.md" in p and "old_reply.md" in p
        assert "atlas_made.md" not in p and "f4_linkedin.md" not in p

    def test_a_file_the_request_names_is_still_used(self):
        p = self.pick_prompt("write a short reply to msg.md using out/f4_linkedin.md and save it to reply.md")
        assert "LinkedIn" in p                                    # read as a named input, not offered as a candidate

    def test_scan_skip(self):
        root = Path(tempfile.mkdtemp())
        (root / "out").mkdir()
        (root / "out" / "a.md").write_text("x")
        (root / "b.md").write_text("y")
        assert sorted(plan.scan(root)) == ["b.md", "out/a.md"]
        assert sorted(plan.scan(root, skip=lambda n: n.startswith("out/"))) == ["b.md"]

    def test_task_writes_are_registered_setup_writes_are_not(self):
        a = self.atlas(["A short post about Osaka shipping."], {"notes.md": "We ship to Osaka."}, ("fast",))
        assert a.memory.written() == set()
        a.handle("turn notes.md into a post and save it to posts/x.md")
        assert a.memory.written() == {"posts/x.md"}


class OutputPaths(unittest.TestCase):
    EX = {"summary.md", "notes.md", "x.py", "log.md", "msg.md", "README.md", "faq.md", "words.txt", "util.py"}.__contains__

    def test_a_named_existing_file_is_an_output_when_an_edit_verb_governs_it(self):
        op = lambda r: output_paths(r, self.EX)
        assert op("update summary.md using notes.md") == ["summary.md"]
        assert op("Fix the bug in x.py") == ["x.py"]
        assert op("rewrite README.md") == ["README.md"]
        assert op("append the totals to log.md") == ["log.md"]
        assert op("read notes.md, then update summary.md") == ["summary.md"]
        assert op("edit summary.md and save it") == ["summary.md"]
        assert op("Write a function in util.py that reads words.txt") == ["util.py"]

    def test_reading_verbs_keep_a_file_an_input(self):
        op = lambda r: output_paths(r, self.EX)
        assert op("write a reply to msg.md and save it to reply.md") == ["reply.md"]
        assert op("summarise notes.md into out/s.md") == ["out/s.md"]
        assert op("Using faq.md, write a note and save it to out/note.md") == ["out/note.md"]
        assert op("write a post about notes.md and save it to p.md") == ["p.md"]
        assert op("Write f in code/d.py that follows the rules in notes.md.") == ["code/d.py"]
        assert op("turn notes.md into a post") == []


class ActionNeedsATool(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def test_final_without_a_tool_call_is_refused_once_for_an_action_request(self):
        brain = [{"action": "final", "args": {}, "answer": "Tabs opened"},
                 {"action": "open_url", "args": {"url": "https://example.com"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "done"}]
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE])
        r = a.handle("open https://example.com in a tab")
        assert r.ok and [s["tool"] for s in r.trace] == ["open_url"] and a.brain.calls == 3
        assert "Call the tool" in a.brain.prompts[1]

    def test_it_asks_only_once_and_not_for_questions(self):
        a = make(self.tmp, brain=[{"action": "final", "args": {}, "answer": "Tabs opened"}] * 2, reflex=[NOT_SIMPLE])
        r = a.handle("open the tabs for my morning routine")
        assert r.answer == "Tabs opened" and a.brain.calls == 2          # asked again once, then accepted
        b = make(self.tmp / "b", brain=[{"action": "final", "args": {}, "answer": "Because it is fast."}], reflex=[NOT_SIMPLE])
        assert b.handle("why is recursion elegant").answer == "Because it is fast." and b.brain.calls == 1


class EngineErrorInLoop(unittest.TestCase):
    def test_an_engine_error_in_the_writer_is_a_step_result_not_a_crash(self):
        class Dying(FakeEngine):
            def complete(self, prompt, n_predict=512, schema=None):
                if self.replies and isinstance(self.replies[0], Exception):
                    self.calls += 1
                    raise self.replies.pop(0)
                return super().complete(prompt, n_predict, schema)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            a = make(Path(d), brain=[], reflex=[NOT_SIMPLE])
            a.brain = Dying([{"action": "write_file", "args": {"path": "a.md", "instructions": "a note"}, "answer": ""},
                             RuntimeError("HTTP 400: context size"),
                             {"action": "final", "args": {}, "answer": "could not write"}])
            r = a.handle("make a.md with a short note about nothing in particular")
            assert any("ERROR" in s.get("result", "") and "context size" in s.get("result", "") for s in r.steps), r.steps
            assert not (Path(d) / "ws" / "a.md").exists()


class OutOfStepsAfterWriting(unittest.TestCase):
    def test_all_wanted_files_written_is_ok_even_when_the_steps_run_out(self):
        steps = [{"action": "write_file", "args": {"path": "out.md", "content": "Hello team"}, "answer": ""}] + \
                [{"action": "list_dir", "args": {"path": "."}, "answer": ""}] * 5
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            a = make(Path(d), brain=steps, reflex=[NOT_SIMPLE])
            r = a.handle("create out.md saying Hello team")
            assert r.answer.startswith("stopped: too many steps") and r.ok
            b = make(Path(d) / "b", brain=[{"action": "list_dir", "args": {"path": "."}, "answer": ""}] * 6, reflex=[NOT_SIMPLE])
            assert not b.handle("create out.md saying Hello team").ok


from atlas.engine import Engine  # noqa: E402


class MaterialBudget(unittest.TestCase):
    def test_token_estimates(self):
        assert round(plan.tokens("a" * 350)) == 100 and round(plan.tokens("あ" * 120)) == 100

    def test_engine_slot_window_comes_from_its_options(self):
        assert Engine("t", Path("m.gguf"), 1, ["-c", "20480", "-np", "5"]).slot_ctx() == 4096
        assert Engine("t", Path("m.gguf"), 1, ["-c", "8192"]).slot_ctx() == 8192
        assert Engine("t", Path("m.gguf"), 1, ["-t", "4"]).slot_ctx() is None

    def test_nothing_is_cut_while_the_total_fits(self):
        big = ["[file: a.md]\n" + "word " * 1200]               # 6,000 characters: the old per-file cut was 3,000
        assert plan.fit_tokens(big, 2800, {"a.md"}) == big
        out = plan.fit_tokens(big + ["[file: b.md]\n" + "word " * 1200], 2800, {"a.md"})
        assert sum(plan.tokens(s) for s in out) <= 2800 + 5 and out[1].endswith(plan.MARK)

    def test_extra_files_are_cut_before_named_ones(self):
        named, extra = "[file: n.md]\n" + "x" * 3500, "[file: e.md]\n" + "y" * 3500            # 1,000 tokens each
        out = plan.fit_tokens([named, extra], 1300, {"n.md"})
        assert out[0] == named and out[1].endswith(plan.MARK) and plan.tokens(out[1]) < 400
        out = plan.fit_tokens([named, extra], 600, {"n.md"})                                   # not even the named one fits whole
        assert out[0].endswith(plan.MARK) and plan.tokens(out[1]) <= 205

    def test_prompt_shows_a_whole_file_when_the_window_has_room(self):
        src = ["req", "[file: a.md]\n" + "word " * 1000]
        assert Atlas._task_block("use a.md", src).count("word ") < 1000                        # no window known: the old cut
        class Win(FakeEngine):
            def slot_ctx(self): return 4096
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            a = make(Path(d), brain=[], reflex=[NOT_SIMPLE])
            a.brain = Win([])
            assert a._tb("use a.md", src).count("word ") == 1000
            a.brain.slot_ctx = lambda: 1024                                                    # a small window cuts it
            assert a._tb("use a.md", src).count("word ") < 1000


class NamedFirst(Step2Base):
    def test_old_fit_cuts_unnamed_files_before_named_ones(self):
        srcs = ["[file: n.md]\n" + "a" * 5000, "[file: e.md]\n" + "b" * 5000]
        plain, first = plan.fit(srcs, 4000), plan.fit(srcs, 4000, named={"n.md"})
        assert len(plain[0]) == len(plain[1])                        # no names: lowered together, as before
        assert len(first[0]) > len(first[1]) and sum(map(len, first)) <= 4000 + 30

    def test_an_empty_pick_is_accepted(self):
        files = {"msg.txt": "Hi, what are your opening hours?", "hours.md": "# Hours\nMonday to Friday, 9 to 5."}
        for reply in ({"files": ["none"]}, {"files": []}):
            a = self.atlas([reply, "Thanks for asking!"], files, ("fast",))
            r = a.handle("Read msg.txt and write a reply that answers her questions. Save it to out/reply.md.")
            assert r.ok and [s for s in r.steps if s["action"] == "pick"][0]["picked"] == []


class NotFastIsNarrow(unittest.TestCase):
    def test_tool_requests_still_go_to_the_loop(self):
        for r in ("read https://example.com/page and save 5 points to out/a.md", "open the browser and save notes to a.md",
                  "open 3 tabs for my morning routine", "open these links and note the titles in out/t.md",
                  "copy notes.md to the clipboard", "run the script build.ps1 and save its output to out/log.md",
                  "run the command dir and save the result to out/dir.md", "fill the template into out/a.md",
                  "write out/a.md from invoice_template.md", "pip install requests and note the version in out/v.md"):
            assert plan.NOT_FAST.search(r), r

    def test_plain_words_do_not_send_a_writing_task_to_the_loop(self):
        for r in ("turn these tab-separated rows in data.tsv into out/rows.csv", "write an email template for customers, save it to out/t.md",
                  "summarise the weekly run report in notes.md into out/s.md", "use the sales notes in notes.md to write out/post.md",
                  "write an install guide for the product in out/guide.md", "open a conversation with Dana: write out/dm.md from notes.md",
                  "write a post about our open source license in out/p.md", "executive summary of notes.md into out/e.md"):
            assert not plan.NOT_FAST.search(r), r


class SeenBefore(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def say(self, request, answer, trace=()):
        a = make(self.tmp / str(abs(hash(request))), reflex=[{"simple": True, "action": "final", "args": {}, "answer": answer}])
        from atlas.ladder import Result
        r = Result("reflex", True, answer, trace=list(trace))
        a._learn(request, r)
        return a, r

    def test_an_answer_expires_after_seven_days(self):
        a, _ = self.say("what is a haiku", "A short poem of 17 syllables.")
        n = "what is a haiku"
        assert a.memory.get_answer(n) == "A short poem of 17 syllables."
        a.memory.db.execute("UPDATE answers SET ts = ts - ?", (8 * 86400,))
        assert a.memory.get_answer(n) is None
        a.memory.put_answer(n, "fresh")
        a.memory.db.execute("UPDATE answers SET ts = ts - ?", (6 * 86400,))
        assert a.memory.get_answer(n) == "fresh"

    def test_answers_with_dates_or_that_depended_on_tools_are_not_kept(self):
        a, r = self.say("what day is the workshop", "The workshop is on December 12 at 14:00.")
        assert a.memory.get_answer("what day is the workshop") is None and "remembered" not in " ".join(r.notes)
        a, r = self.say("what is the date today", "Nothing.")
        assert a.memory.get_answer("what is the date today") is None
        a, r = self.say("what does that page say", "It says hello.", trace=[{"tool": "web_read", "args": {"url": "https://example.com"}}])
        assert a.memory.get_answer("what does that page say") is None
        a, r = self.say("what is a haiku", "A short poem.")
        assert a.memory.get_answer("what is a haiku") == "A short poem."


class GoOnTest(unittest.TestCase):
    """Code cut off by the limit (not looping) is continued once; a loop or a finished answer is left alone."""

    def _atlas(self, reply):
        from atlas.engine import Completion
        from atlas.ladder import Atlas
        a = Atlas.__new__(Atlas)
        calls = []

        class B:
            def complete(self, prompt, n):
                calls.append(prompt)
                return Completion(reply, 5, 50, 1.0, {}, "eos", False, 0, n)
        a.brain = B()
        return a, calls

    def test_continues_cut_code(self):
        from atlas.engine import Completion
        from types import SimpleNamespace
        a, calls = self._atlas("    return x\n")
        c = Completion("def f(x):\n", 10, 900, 2.0, {}, "limit", False, 0, 900)
        res = SimpleNamespace(notes=[])
        out = a._go_on("P", c, 900, res, "f.py")
        self.assertEqual(out.text, "def f(x):\n    return x\n")
        self.assertEqual(calls, ["Pdef f(x):\n"])
        self.assertFalse(out.hit(900))
        self.assertTrue(res.notes)

    def test_leaves_loop_and_finished(self):
        from atlas.engine import Completion
        from types import SimpleNamespace
        a, calls = self._atlas("x")
        loop = Completion("s = s.replace('a', '')\n" * 20, 0, 900, 1.0, {}, "limit", False, 0, 900)
        done = Completion("def f(): pass\n", 0, 40, 1.0, {}, "eos", False, 0, 900)
        for c in (loop, done):
            self.assertIs(a._go_on("P", c, 900, SimpleNamespace(notes=[]), "f.py"), c)
        self.assertEqual(calls, [])


class LedgerInputFileTest(unittest.TestCase):
    def test_spec_file_read_as_material_is_not_required_in_code(self):
        from atlas import ledger
        req = "Read durations_spec.md and write code/durations.py with parse_duration(text). Log to errors.log.txt."
        led = ledger.from_request(req, "code/durations.py", None, ["[file: durations_spec.md]\nspec text"])
        labels = [it.label for it in led.items]
        self.assertNotIn("durations_spec.md", labels)
        self.assertIn("parse_duration", labels)
        self.assertIn("errors.log.txt", labels)


if __name__ == "__main__":
    unittest.main()
