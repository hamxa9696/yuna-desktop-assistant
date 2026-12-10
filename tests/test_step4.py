"""Step 4: Intelligence Compiler v1 (switch "compile"). Fake engines only; nothing here starts a model."""
import json
import unittest
from pathlib import Path

from atlas import compiler as comp
from atlas import ledger
from atlas.contracts import Contract
from atlas.engine import Completion
from tests.test_atlas import FakeEngine, Step2Base

BASE = ("fast", "limits", "ledger")
FILES = {"clients.md": "# Clients\nHanako Yamada runs a bakery.\nShe asked about the workshop.\n",
         "workshop.md": "# Workshop\nThe workshop is on December 12 at 14:00 in Room 3.\nThe price is $40 per seat.\n"
                        "Register at https://example.com/join before December 5.\nSeats are limited to 12.\n"}
ASK = ("Using workshop.md, write a short note to Hanako Yamada about the workshop and save it to out/message.md. "
       "Sign off as Ken.")
BODY = "Our workshop takes place on December 12 at 14:00 in Room 3, and a seat costs $40. We would love to welcome you there."
NEXT = "Please sign up online before December 5 so that we can keep a place for you."


class ParallelEngine(FakeEngine):
    """A fake with complete_parallel: the compiler must use it when it is there and more than one slot exists."""
    def complete_parallel(self, prompts, n_predicts, stop=None):
        self.parallel = getattr(self, "parallel", []) + [len(prompts)]
        return [self.complete(p, n) for p, n in zip(prompts, n_predicts)]


class RecipeTests(unittest.TestCase):
    def test_kind_by_file_name_and_request(self):
        k = comp.detect_kind
        assert k("Write a short email to Dana", "out/message.md") == "email"
        assert k("Answer the customer", "out/message.md") == "email"
        assert k("Make a LinkedIn post about the launch", "posts/linkedin.md") == "post"
        assert k("Write three tweets", "out/x_posts.md") == "post"
        assert k("Prepare a quote for the bakery", "out/quote.md") == "proposal"
        assert k("Summarize the meeting", "out/notes.md") == "summary"
        assert k("Turn this into a table", "out/stuff.md") == "generic"
        assert k("Quote me a price and email it", "out/proposal.md") == "proposal"        # the file name outweighs the request

    def test_recipes_have_at_most_four_sections_and_labels(self):
        for kind in comp.KINDS:
            for who in ("Hanako Yamada", None):
                secs = comp.plan_for(kind, "Write a reply with a quote", who, True, "Ken", ["A", "B"], 0)
                assert 1 <= len(secs) <= comp.MAX_SECTIONS, (kind, [s.key for s in secs])
                assert {s.label for s in secs} <= {"CODE", "FILL", "THINK"} and any(s.label != "CODE" for s in secs)
                assert len({s.key for s in secs}) == len(secs)
        secs = comp.plan_for("email", "Write an email", None, False, "", [], 0)
        assert [s.key for s in secs] == ["body", "next"]                  # no recipient, no sign-off: no greeting, no sign-off
        secs = comp.plan_for("post", "Write 3 posts", None, False, "", [], 3)
        assert [s.key for s in secs] == ["post1", "post2", "post3"] and secs[0].main
        assert [s.key for s in comp.plan_for("generic", "x", "Dana", False, "", [], 0)] == ["greeting", "body", "signoff"]
        assert [s.key for s in comp.plan_for("generic", "x", None, False, "", [], 0)] == ["body"]

    def test_named_headings_become_code_sections(self):
        got = comp.named_headings("Summarize it with a 'Next steps' heading and a heading called \"Risks\".")
        assert sorted(got) == ["Next steps", "Risks"], got
        secs = comp.plan_for("summary", "x", None, False, "", ["Risks", "Next steps"], 0)
        assert [s.label for s in secs] == ["CODE", "THINK", "CODE", "THINK"]
        assert comp.fixed_text(secs[0], None, "", [], [], "o.md") == "## Risks"


class FactTests(unittest.TestCase):
    def setUp(self):
        self.sources = ["[file: workshop.md]\n" + FILES["workshop.md"]]
        led = ledger.from_request(ASK, "out/message.md", ["out/message.md"], self.sources)
        ledger.add_facts(led, ASK, self.sources, ["December 12", "14:00", "$40", "https://example.com/join", "December 5"])
        self.items = led.items

    def test_every_fact_belongs_to_exactly_one_section(self):
        secs = comp.plan_for("email", ASK, "Hanako Yamada", False, "Ken", [], 0)
        owner = comp.assign_facts(secs, self.items, self.sources, "Hanako Yamada", "Ken", "out/message.md")
        assert sorted(owner) == list(range(len(self.items)))                # each index once
        assert sum(len(s.facts) for s in secs) == len(self.items)
        keys = {s.key: [self.items[i].label for i in s.facts] for s in secs}
        assert any("Hanako" in x for x in keys["greeting"]) and any("Ken" in x for x in keys["signoff"])   # code owns its own facts
        assert keys["body"], keys

    def test_keywords_send_a_fact_to_the_fitting_section(self):
        secs = comp.plan_for("email", ASK, "Hanako Yamada", False, "Ken", [], 0)
        comp.assign_facts(secs, self.items, self.sources, "Hanako Yamada", "Ken", "out/message.md")
        nxt = [self.items[i].label for s in secs if s.key == "next" for i in s.facts]
        assert any("December 5" in x or "example.com" in x for x in nxt), nxt

    def test_code_sections_contain_recipient_and_signoff(self):
        secs = comp.plan_for("email", ASK, "Hanako Yamada", False, "Ken", [], 0)
        comp.assign_facts(secs, self.items, self.sources, "Hanako Yamada", "Ken", "out/message.md")
        text = {s.key: s.text for s in secs if s.label == "CODE"}
        assert text["greeting"] == "Dear Hanako Yamada," and text["signoff"] == "Best regards,\nKen"

    def test_proposal_table_is_built_from_facts(self):
        secs = comp.plan_for("proposal", ASK, "Hanako Yamada", False, "Ken", [], 0)
        comp.assign_facts(secs, self.items, self.sources, "Hanako Yamada", "Ken", "out/q.md")
        table = next(s for s in secs if s.key == "table")
        assert "| Detail | Value |" in table.text and "$40" in table.text and "December 12" in table.text
        assert all(self.items[i].kind in ("money", "date", "time") for i in table.facts)

    def test_slice_has_fact_and_nearby_lines_only(self):
        secs = comp.plan_for("email", ASK, "Hanako Yamada", False, "Ken", [], 0)
        comp.assign_facts(secs, self.items, self.sources, "Hanako Yamada", "Ken", "out/message.md")
        body = next(s for s in secs if s.key == "body")
        got = comp.slice_for(body, self.items, self.sources, ASK)
        assert "(from workshop.md)" in got and "Lines around it" in got and "# Clients" not in got and "Hanako" not in got

    def test_plan_cache_roundtrip_and_cap(self):
        import tempfile
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            cache = comp.PlanCache(Path(d) / "data" / "plans.json")
            assert cache.get("email|x") is None
            for i in range(comp.PLAN_CAP + 5):
                cache.put(f"email|{i}", [{"key": "body", "label": "THINK", "purpose": "p", "share": 1.0}])
            assert len(cache.load()) == comp.PLAN_CAP and cache.get("email|0") is None and cache.get(f"email|{comp.PLAN_CAP + 4}")
        assert comp.shape_key("email", "Write a short friendly email to Dana about 5 seats") == comp.shape_key("email", "Please email a friendly short note to Kim")


class CompileFlowTests(Step2Base):
    def run_email(self, replies, features=BASE + ("compile",), engine=None, files=None):
        a = self.atlas(replies, files or FILES, features)
        if engine:
            a.brain = engine(replies)
        a.plans_path = self.root / "data" / "plans.json"
        return a, a.handle(ASK)

    FACTS = {"facts": ["December 12", "14:00", "$40", "December 5"]}

    def test_email_is_assembled_from_code_and_two_ai_sections(self):
        a, r = self.run_email([self.FACTS, BODY, NEXT])
        kinds = [c["kind"] for c in r.calls]
        assert kinds == ["ledger", "compile:THINK", "compile:FILL"], kinds
        text = self.out(a, "out/message.md")
        assert text.startswith("Dear Hanako Yamada,\n\n") and text.rstrip().endswith("Best regards,\nKen"), text
        assert BODY in text and NEXT in text
        step = next(s for s in r.steps if s.get("action") == "compile")
        assert step["recipe"] == "email" and not step["cache_hit"] and not step.get("fallback")
        assert [x["label"] for x in step["sections"]] == ["CODE", "THINK", "FILL", "CODE"]
        assert r.verified is True and r.ok, (r.answer, r.not_verified)

    def test_section_prompts_share_one_prefix_and_see_only_their_slice(self):
        a, r = self.run_email([self.FACTS, BODY, NEXT])
        p1, p2 = a.brain.prompts[1], a.brain.prompts[2]
        head = "Task: " + ASK
        assert head in p1 and head in p2
        import os
        assert len(os.path.commonprefix([p1, p2])) > len(head)
        assert "Lines around it" in p1 and "full" not in p2.lower()
        assert "Dear Hanako" not in p1 and "ONE part of a larger text" in p1

    def test_parallel_when_engine_has_it(self):
        a, r = self.run_email([self.FACTS, BODY, NEXT], engine=ParallelEngine)
        assert a.brain.parallel == [2] and r.verified is True
        assert [c["kind"] for c in r.calls] == ["ledger", "compile:THINK", "compile:FILL"]

    def test_missing_fact_rewrites_only_that_section(self):
        a, r = self.run_email([self.FACTS, "We would love to welcome you to the workshop in Room 3. It is a lot of fun.", NEXT,
                               BODY])
        kinds = [c["kind"] for c in r.calls]
        assert kinds == ["ledger", "compile:THINK", "compile:FILL", "compile:THINK"], kinds      # the FILL was not asked again
        step = next(s for s in r.steps if s.get("action") == "compile")
        assert step["regenerated"] == ["body"] and step["fails"] == [] and step["fails_first"] >= 1
        assert "written exactly like this: December 12" in a.brain.prompts[3] or "December 12" in a.brain.prompts[3]
        assert r.verified is True

    def test_bad_compiled_draft_falls_back_to_the_normal_write(self):
        junk = "Come along."
        normal = "Dear Hanako Yamada,\n\n" + BODY + " Seats are limited to 12. " + NEXT + "\n\nBest regards,\nKen"
        a, r = self.run_email([self.FACTS, junk, junk, junk, junk, normal])
        step = next(s for s in r.steps if s.get("action") == "compile")
        assert step["fallback"].startswith("4 checks still failing") or "checks still failing" in step["fallback"], step
        assert [c["kind"] for c in r.calls][-1] == "write" and r.verified is True
        assert "Dear Hanako Yamada" in self.out(a, "out/message.md")

    def test_cjk_request_never_compiles(self):
        a = self.atlas([{"facts": []}, "ok"], {"a.md": "メモ"}, BASE + ("compile",))
        a.plans_path = self.root / "p.json"
        r = a.handle("Using a.md, write a short note about it to Dana Lee and save it to out/note.md. 日本語で。")
        assert not any(c["kind"].startswith("compile") for c in r.calls)

    def test_plan_cache_hit_on_second_similar_request(self):
        a, r = self.run_email([self.FACTS, BODY, NEXT])
        saved = json.loads(a.plans_path.read_text(encoding="utf-8"))
        assert len(saved) == 1 and [s["key"] for s in next(iter(saved.values()))["sections"]] == ["greeting", "body", "next", "signoff"]
        b = self.atlas([self.FACTS, BODY, NEXT, self.FACTS, BODY, NEXT], FILES, BASE + ("compile",))
        b.plans_path = a.plans_path
        r2 = b.handle(ASK.replace("short note", "friendly short note"))      # same shape words except one: a different key
        r3 = b.handle(ASK.replace("out/message.md", "other/message.md"))              # same shape
        step = [s for s in r3.steps if s.get("action") == "compile"]
        assert step and step[0]["cache_hit"] is True, (step, [s for s in r2.steps if s.get("action") == "compile"])
        assert list(json.loads(a.plans_path.read_text(encoding="utf-8")).values())[0]["uses"] >= 2

    def test_email_with_subject_line_gets_a_fill_subject(self):
        a = self.atlas([self.FACTS, "Workshop invitation", BODY + " " + NEXT], FILES, BASE + ("compile",))
        a.plans_path = self.root / "p.json"
        r = a.handle(ASK.replace("short note", "short email"))
        assert [c["kind"] for c in r.calls] == ["ledger", "compile:FILL", "compile:THINK"], r.calls
        text = self.out(a, "out/message.md")
        assert text.startswith("Subject: Workshop invitation\n\nDear Hanako Yamada,") and r.verified is True, (text, r.not_verified)

    def test_flag_off_is_unchanged(self):
        a, r = self.run_email([self.FACTS, "Dear Hanako Yamada,\n\n" + BODY + " " + NEXT + "\n\nBest regards,\nKen"],
                              features=BASE)
        assert [c["kind"] for c in r.calls] == ["ledger", "write"] and not a.plans_path.exists()
        assert not any(s.get("action") == "compile" for s in r.steps) and r.verified is True
        assert "compile" not in __import__("atlas.config", fromlist=["x"]).FEATURES      # off by default

    def test_needs_limits_switch(self):
        a, r = self.run_email([self.FACTS, "x"], features=("fast", "ledger", "compile"))
        assert not any(c["kind"].startswith("compile") for c in r.calls)


if __name__ == "__main__":
    unittest.main()
