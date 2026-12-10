"""Step 3 switches: lessons, agree, select. Fake engines only; nothing here starts a model."""
import json
import tempfile
import unittest
from pathlib import Path

from atlas import agree, codet, config, lessons
from atlas.engine import Completion
from tests.test_atlas import FakeEngine, Step2Base

BASE = ("fast", "limits", "ledger")


class ManyEngine(FakeEngine):
    """A fake with candidate slots: complete_many(prompt, n) hands out the next n scripted replies."""
    def complete_many(self, prompt, n, n_predict=700, **k):
        self.many = getattr(self, "many", 0) + 1
        return [Completion(self.replies.pop(0), 50, 20) for _ in range(n)]


class LessonUnitTests(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.f = Path(self._d.name) / "data" / "lessons.json"

    def tearDown(self):
        self._d.cleanup()

    def test_lesson_is_generic_short_and_deduplicated(self):
        fail = "missing: Hanako Yamada (faq.md)"
        assert lessons.add(self.f, "Write a note for Hanako Yamada about the 30-day trial", "out/note.md", [fail]) == 1
        assert lessons.add(self.f, "Another note about trials", "out/b.md", [fail, "missing: Other Name"]) == 0
        got = lessons.load(self.f)
        assert len(got) == 1 and got[0]["seen"] == 3 and sorted(got[0]["exts"]) == ["md"]
        assert len(got[0]["text"].split()) <= lessons.MAX_WORDS
        assert "Hanako" not in got[0]["text"] and "30" not in got[0]["text"]
        assert lessons.add(self.f, "x", "o.md", ["something nobody knows"]) == 0         # no generic lesson: nothing saved

    def test_file_is_capped(self):
        f = self.f
        fake = [{"text": f"Rule number {chr(97 + i % 26)}{chr(97 + i // 26)} be careful always.", "why": "x", "exts": ["md"],
                 "kinds": ["text"], "words": [], "seen": 1, "ts": i} for i in range(lessons.MAX_LESSONS + 40)]
        lessons.save(f, fake)
        assert len(lessons.load(f)) == lessons.MAX_LESSONS
        lessons.add(f, "r", "o.md", ["missing: z"])
        assert len(lessons.load(f)) == lessons.MAX_LESSONS and any("required name" in x["text"] for x in lessons.load(f))

    def test_top_three_ranked_by_file_type_and_capped_in_words(self):
        for fails, path in ((["missing: a"], "o.md"), (["count: asked"], "o.md"), (["numbers not found in the sources: 3"], "o.md"),
                            (["form: x is not a real date"], "o.csv"), (["too similar to b.md"], "o.md")):
            lessons.add(self.f, "write the weekly report", path, fails)
        got = lessons.top(self.f, "write the weekly report", "z.csv")
        assert got[0].startswith("The file's format") and len(got) == 3
        assert sum(len(t.split()) for t in got) <= lessons.SHOW_WORDS
        assert lessons.top(self.f, "report", "z.md", n=5, cap=30) and sum(len(t.split()) for t in lessons.top(self.f, "report", "z.md", n=5, cap=30)) <= 30
        assert lessons.hint(Path(self._d.name) / "none.json", "r", "o.md") == ""


class LessonFlowTests(Step2Base):
    FILES = {"faq.md": "# FAQ\nEvery new client gets a 30-day free trial. Support hours: 9 to 5."}
    ASK = "Using faq.md, write a short note about the offer and save it to out/note.md. Sign off as Hanako."
    REPLIES = [{"facts": ["30-day free trial"]}, "Welcome aboard! Try our service. Hanako",
               "Welcome aboard! Enjoy a 30-day free trial. Hanako"]

    def test_repaired_failure_becomes_a_lesson_and_is_shown_next_time(self):
        a = self.atlas(self.REPLIES, self.FILES, BASE + ("lessons",))
        a.lessons_path = self.root / "data" / "lessons.json"
        r = a.handle(self.ASK)
        assert r.verified is True and "Lessons from earlier" not in a.brain.prompts[1]
        assert lessons.load(a.lessons_path) == []              # round 1: a repair that only added missing facts teaches nothing
        lessons.add(a.lessons_path, self.ASK, "out/note.md", ["count: asked for exactly 2 points, the text has 3"])
        saved = lessons.load(a.lessons_path)
        assert len(saved) == 1 and saved[0]["why"] == "count"
        b = self.atlas([{"facts": ["30-day free trial"]}, "Welcome! 30-day free trial. Hanako"], self.FILES, BASE + ("lessons",))
        b.lessons_path = a.lessons_path
        b.handle(self.ASK)
        assert "Lessons from earlier mistakes: (1) The number of items" in b.brain.prompts[1]
        assert len(lessons.load(a.lessons_path)) == 1                       # a clean run adds nothing

    def test_switch_off_writes_no_file_and_shows_nothing(self):
        a = self.atlas(self.REPLIES, self.FILES, BASE)
        a.lessons_path = self.root / "data" / "lessons.json"
        r = a.handle(self.ASK)
        assert r.verified is True and not a.lessons_path.exists() and "Lessons" not in a.brain.prompts[1]


class AgreeTests(Step2Base):
    SRC = {"workshop.md": "Workshop: December 12 at 14:00, Room 3. Price: $40. Early price $30 until December 1."}
    REQ = "Using workshop.md, write a short note about the workshop and save it to out/note.md."
    ANSWER = "Join us on December 12 at 14:00 in Room 3. The price is $40."

    def test_unit_consistent_versions_give_no_message(self):
        src = [self.SRC["workshop.md"]]
        for ind in (["December 12", "14:00", "$40"], ["2026-12-12", "2pm", "40 dollars"], ["Dec 12", "$40", "$30"], ["$40"], []):
            assert agree.compare(self.ANSWER, self.REQ, src, ind) == [], ind
        assert agree.compare("1. Join us. 2. Come early.", self.REQ, src, ["$40"]) == []        # list markers are no figures
        assert agree.compare("Fees: $40 in 2026.", "Quote 2026 and $40.", src, ["$45"]) == []    # the request's own figures
        assert agree.compare("It costs $99.", self.REQ, src, ["$45"]) == []                       # not in the material: other checks own that

    def test_unit_disagreement_names_both_figures(self):
        got = agree.compare(self.ANSWER, self.REQ, [self.SRC["workshop.md"]], ["December 12", "14:00", "$30"])
        assert len(got) == 1 and got[0].startswith("unsure: ") and "$40" in got[0] and "$30" in got[0], got
        got = agree.compare(self.ANSWER, self.REQ, [self.SRC["workshop.md"]], ["December 1", "14:00", "$40"])
        assert len(got) == 1 and "December 12" in got[0] and "December 1" in got[0], got

    def test_no_message_when_versions_agree_and_one_extra_call(self):
        a = self.atlas([{"facts": []}, self.ANSWER, {"facts": ["December 12", "14:00", "$40"]}], self.SRC, BASE + ("agree",))
        r = a.handle(self.REQ)
        assert r.verified is True and r.answer.startswith("Verified.") and [c["kind"] for c in r.calls] == ["ledger", "write", "agree"]
        assert "do not write the text yet" in a.brain.prompts[2] and self.ANSWER not in a.brain.prompts[2]

    def test_disagreement_is_reported_not_repaired(self):
        a = self.atlas([{"facts": []}, self.ANSWER, {"facts": ["December 12", "14:00", "$30"]}], self.SRC, BASE + ("agree",))
        r = a.handle(self.REQ)
        assert a.brain.calls == 3 and r.verified is False and not r.ok
        assert r.not_verified and r.not_verified[0].startswith("unsure: ") and r.answer.startswith("Not verified: unsure: ")
        assert self.ANSWER in self.out(a, "out/note.md")                  # the answer is kept as written

    def test_agree_skipped_when_a_check_already_failed_or_call_breaks(self):
        a = self.atlas([{"facts": []}, self.ANSWER, self.ANSWER], self.SRC, BASE + ("agree",))
        r = a.handle(self.REQ + " Sign off as Hanako.")
        assert r.verified is False
        assert "agree" not in [c["kind"] for c in r.calls]
        a = self.atlas([{"facts": []}, self.ANSWER, "not json"], self.SRC, BASE + ("agree",))
        assert a.handle(self.REQ).verified is True                         # unreadable second read: nothing to compare
        a = self.atlas([{"facts": []}, self.ANSWER], self.SRC, BASE)
        assert a.handle(self.REQ).verified is True and a.brain.calls == 2   # switch off: no extra call


SPEC = {"rules.md": "# Rules\n- `shout(\"a\")` -> `\"A\"`\nTry it on `\"hello world\"` too.\n"}
REQ = "Write a Python function shout(s) in util.py that follows rules.md."
ODD = 'def shout(s):\n    if s == "a":\n        return "A"\n    return s.title()  # a different idea\n'
UP1 = "def shout(s):\n    return s.upper()\n"
UP2 = "def shout(s):\n    out = s.upper()\n    return out\n"
CODE = ("fast", "limits", "codecheck")


class SelectTests(Step2Base):
    def test_codet_agreement_counts_equal_outputs(self):
        ag = codet.agreement([UP1, UP2, ODD], "shout", ["a", "hello world", ""])
        assert ag == [5, 5, 4], ag          # UP1 and UP2 agree on 3; each agrees with ODD on 'a' and ''
        assert codet.agreement(["def shout(s:\n"], "shout", ["a"]) == [0] and codet.agreement([UP1, UP2], "shout", []) == [0, 0]
        assert codet.outputs("def f(x):\n    return 1/0\n", "f", ["a"]) == ["!ZeroDivisionError"]

    def test_second_candidate_chosen_by_the_tasks_examples(self):
        bad = "def shout(s):\n    return s\n"
        a = self.atlas([bad, UP1, "assert shout('a') == 'A'"], SPEC, CODE + ("select",))
        r = a.handle(REQ)
        assert [c["kind"] for c in r.calls] == ["write", "select", "tester"], [c["kind"] for c in r.calls]
        assert "upper" in self.out(a, "util.py") and r.cert["util.py"] == []
        st = [s for s in r.steps if s.get("action") == "write(tournament)"][0]
        assert st["candidates"] == 2 and st["select"]["kept"] == 1 and st["select"]["checks"][0][0] == 1

    def test_two_candidates_that_pass_keep_the_original_order(self):
        a = self.atlas([ODD, UP1, "assert shout('a') == 'A'"], SPEC, CODE + ("select",))
        r = a.handle(REQ)                                   # both pass the example; the 2 candidates cannot be told apart by it
        assert [c["kind"] for c in r.calls][:2] == ["write", "select"]
        st = [s for s in r.steps if s.get("action") == "write(tournament)"][0]
        assert st["select"]["agree"] is None and st["select"]["kept"] == 0      # round 1: agreement of exactly 2 is symmetric, not used

    def test_slots_give_exactly_two_candidates_not_k(self):
        old = config.TOURNAMENT_K
        config.TOURNAMENT_K = 4
        try:
            a = self.atlas([], SPEC, CODE + ("select",))
            a.brain = ManyEngine([ODD, UP1, "assert shout('a') == 'A'"])
            r = a.handle(REQ)
        finally:
            config.TOURNAMENT_K = old
        assert a.brain.many == 1 and [c["kind"] for c in r.calls] == ["write", "select", "tester"]

    def test_agree_tie_break_with_k_candidates_prefers_the_majority(self):
        old = config.TOURNAMENT_K
        config.TOURNAMENT_K = 3
        try:
            a = self.atlas([], SPEC, CODE + ("agree",))
            a.brain = ManyEngine([ODD, UP1, UP2, "assert shout('a') == 'A'"])
            a.handle(REQ)
            assert "return out" in self.out(a, "util.py")            # without "agree" the longest (ODD) would win
            b = self.atlas([], SPEC, CODE)
            b.brain = ManyEngine([ODD, UP1, UP2, "assert shout('a') == 'A'"])
            config.TOURNAMENT_K = 3
            b.handle(REQ)
            assert "title()" in self.out(b, "util.py")
        finally:
            config.TOURNAMENT_K = old

    def test_switch_off_and_owner_no(self):
        a = self.atlas([UP1, "assert shout('a') == 'A'"], SPEC, CODE)
        r = a.handle(REQ)
        assert [c["kind"] for c in r.calls] == ["write", "tester"]
        b = self.atlas([ODD, UP1, "assert shout('a') == 'A'"], SPEC, CODE + ("select",))
        b.tools.ask = lambda q: False
        r = b.handle(REQ)
        st = [s for s in r.steps if s.get("action") == "write(tournament)"][0]
        assert "select" not in st and "title()" in self.out(b, "util.py")      # no permission: the usual order (longest) stands


if __name__ == "__main__":
    unittest.main()
