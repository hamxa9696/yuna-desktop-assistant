import ast
import datetime as dt
import json
import re
import tempfile
import unittest
from pathlib import Path

from atlas.contracts import Contract, tidy, tidy_csv, x_length
from atlas.crystals import CrystalStore, make_crystal
from atlas.engine import Completion
from atlas import codecheck, config, figures, formcheck, ledger, plan, rows
from atlas.ladder import Atlas
from atlas.memory import Memory
from atlas.tools import ToolError, Tools


class FakeEngine:
    """Returns scripted JSON replies instead of running a model."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.restore_note = ""

    def complete(self, prompt, n_predict=512, schema=None):
        self.calls += 1
        self.last_prompt = prompt
        self.budgets = getattr(self, "budgets", []) + [n_predict]
        self.prompts = getattr(self, "prompts", []) + [prompt]
        self.schemas = getattr(self, "schemas", []) + [schema]
        r = self.replies.pop(0)
        return Completion(r if isinstance(r, str) else json.dumps(r), prompt_tokens=50, gen_tokens=20)

    def warm_prefix(self, prefix): return "fake"
    def stop(self): pass


def make(tmp_path, brain=(), reflex=(), yes=True, features=()):
    tools = Tools(tmp_path / "ws", ask=lambda q: yes, open_browser=False)
    return Atlas(tools=tools, confirm=lambda q: yes, brain=FakeEngine(brain), reflex=FakeEngine(reflex),
                 store=CrystalStore(tmp_path / "crystals"), memory=Memory(tmp_path / "db.sqlite"),
                 features=(set(config.FEATURES) - {"ledger"}) if features is None else features)


NOT_SIMPLE = {"simple": False, "action": "final", "args": {}, "answer": ""}


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    # ---------------- crystals ----------------
    def test_crystal_learns_blanks_and_replays(self):
        trace = [{"tool": "write_file", "args": {"path": "hello.txt", "content": "Hello Atlas"}}]
        c, why = make_crystal("create a file hello.txt containing Hello Atlas", trace)
        assert c, why
        p = c.match("Create a file notes.txt containing Buy milk")
        assert c.render(p) == [{"tool": "write_file", "args": {"path": "notes.txt", "content": "Buy milk"}}]


    def test_crystal_with_constant_prefix(self):
        c, _ = make_crystal("open github.com", [{"tool": "open_url", "args": {"url": "https://github.com"}}])
        assert c.render(c.match("open python.org")) == [{"tool": "open_url", "args": {"url": "https://python.org"}}]


    def test_crystal_does_not_match_other_requests(self):
        c, _ = make_crystal("open github.com", [{"tool": "open_url", "args": {"url": "https://github.com"}}])
        assert c.match("delete everything in my documents") is None
        assert c.match("open my email settings") is None      # one-word blank stays one word


    def test_crystal_never_keeps_request_file_name_fixed(self):
        req = "draft a proposal for Acme Corp and save it as proposals/acme.md"
        # bad first result: content just echoes the request (the baseline v0 failure)
        bad = [{"tool": "write_file", "args": {"path": "proposals/acme.md", "content": req}}]
        c, why = make_crystal(req, bad)
        assert c is None, "an echo of the request must not become a skill"
        good = [{"tool": "fill_template", "args": {"template": "proposal_template.md",
                 "output": "proposals/acme.md", "values": "client=Acme Corp"}}]
        c, why = make_crystal(req, good)
        assert c, why
        steps = c.render(c.match("draft a proposal for Sakura Trading and save it as proposals/sakura.md"))
        assert steps[0]["args"]["output"] == "proposals/sakura.md"
        assert steps[0]["args"]["values"] == "client=Sakura Trading"

    def test_crystal_refuses_values_not_from_request(self):
        long_text = "x" * 200  # e.g. content the AI produced after reading something
        c, why = make_crystal("summarise notes.txt into summary.txt",
                              [{"tool": "write_file", "args": {"path": "summary.txt", "content": long_text}}])
        assert c is None and "not from the request" in why


    # ---------------- tools / safety ----------------
    def test_workspace_escape_blocked(self):
        tmp_path = self.tmp
        t = Tools(tmp_path / "ws", ask=lambda q: True, open_browser=False)
        with self.assertRaises(ToolError):
            t.write_file("../outside.txt", "nope")


    def test_shell_always_asks_and_respects_no(self):
        tmp_path = self.tmp
        asked = []
        t = Tools(tmp_path / "ws", ask=lambda q: asked.append(q) or False, open_browser=False)
        with self.assertRaises(ToolError):
            t.shell("echo hi")
        assert asked, "shell must ask permission"


    def test_overwrite_asks(self):
        tmp_path = self.tmp
        t = Tools(tmp_path / "ws", ask=lambda q: False, open_browser=False)
        t.write_file("a.txt", "1")
        with self.assertRaises(ToolError):
            t.write_file("a.txt", "2")


    def test_only_http_links(self):
        tmp_path = self.tmp
        t = Tools(tmp_path / "ws", ask=lambda q: True, open_browser=False)
        with self.assertRaises(ToolError):
            t.open_url("file:///C:/Windows")


    # ---------------- ladder ----------------
    def test_brain_task_becomes_crystal_then_replays_without_ai(self):
        tmp_path = self.tmp
        brain = [{"action": "write_file", "args": {"path": "hello.txt", "content": "Hello Atlas"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "Created hello.txt"}]
        a = make(tmp_path, brain=brain, reflex=[NOT_SIMPLE])
        r1 = a.handle("create a file hello.txt containing Hello Atlas")
        assert r1.gate == "brain" and r1.ok and r1.crystal
        r2 = a.handle("create a file notes.txt containing Buy milk")
        assert r2.gate == "crystal" and r2.gen_tokens == 0
        assert (tmp_path / "ws" / "notes.txt").read_text() == "Buy milk"
        assert a.brain.calls == 2 and a.reflex.calls == 1   # no AI used for the repeat


    def test_reflex_handles_simple_and_chat_answer_is_remembered(self):
        tmp_path = self.tmp
        a = make(tmp_path, reflex=[{"simple": True, "action": "final", "args": {}, "answer": "Hello!"}])
        r1 = a.handle("say hello")
        assert r1.gate == "reflex" and r1.answer == "Hello!"
        r2 = a.handle("Say hello.")
        assert r2.gate == "seen-before" and r2.answer == "Hello!"


    def test_rejected_result_escalates_to_brain(self):
        tmp_path = self.tmp
        answers = iter([False, True])          # owner rejects reflex, accepts brain
        tools = Tools(tmp_path / "ws", ask=lambda q: True, open_browser=False)
        a = Atlas(tools=tools, confirm=lambda q: next(answers),
                  reflex=FakeEngine([{"simple": True, "action": "final", "args": {}, "answer": "meh"}]),
                  brain=FakeEngine([{"action": "final", "args": {}, "answer": "better"}]),
                  store=CrystalStore(tmp_path / "c"), memory=Memory(tmp_path / "db"), features=())
        r = a.handle("explain recursion")
        assert r.gate == "brain" and r.answer == "better"


    def test_broken_crystal_falls_back_to_ai(self):
        tmp_path = self.tmp
        brain = [{"action": "read_file", "args": {"path": "a.txt"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "read it"},
                 {"action": "final", "args": {}, "answer": "file is missing"}]
        a = make(tmp_path, brain=brain, reflex=[NOT_SIMPLE, NOT_SIMPLE])
        (tmp_path / "ws").mkdir(exist_ok=True)
        (tmp_path / "ws" / "a.txt").write_text("hi")
        assert a.handle("show me a.txt").crystal
        r = a.handle("show me b.txt")          # crystal matches, but b.txt doesn't exist
        assert r.gate == "brain" and any("failed" in n for n in r.notes)


    def test_stats_no_ai_share(self):
        tmp_path = self.tmp
        a = make(tmp_path, reflex=[{"simple": True, "action": "final", "args": {}, "answer": "hi"}])
        a.handle("hi there")
        a.handle("hi there")
        s = a.memory.stats()
        assert s["tasks_ok"] == 2 and s["no_ai_share"] == 50.0

    # ---------- two-channel writing + contracts (after Fable's quality audit) ----------
    def test_code_is_written_as_plain_text_not_json(self):
        code = "import re\ndef slugify(t):\n    t = re.sub(r'[^\\x00-\\x7f]+', '', t.lower())\n    return t\n"
        brain = [{"action": "write_file", "args": {"path": "code/t.py", "instructions": "slugify"}, "answer": ""},
                 code,
                 "assert slugify('ABC') == 'abc'\nassert slugify('') == ''",   # self-tests written by the model
                 {"action": "final", "args": {}, "answer": "done"}]
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE])
        r = a.handle("write a Python function slugify in code/t.py")
        raw = (self.tmp / "ws" / "code" / "t.py").read_bytes()
        assert b"\x00" not in raw and r.ok
        compile(raw.decode(), "t.py", "exec")
        assert any(s.get("self_test") == "pass" for s in r.steps)

    def test_failing_self_test_triggers_code_repair(self):
        bad = "def slugify(t):\n    return t.lower().replace('-', '')\n"
        good = "def slugify(t):\n    return t.lower()\n"
        brain = [{"action": "write_file", "args": {"path": "code/s.py", "instructions": "slugify"}, "answer": ""},
                 bad,
                 "assert slugify('already-slug') == 'already-slug'",
                 good,
                 {"action": "final", "args": {}, "answer": "done"}]
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE])
        from unittest import mock
        from atlas import config
        with mock.patch.object(config, "SELFTEST_REPAIRS", 2):        # blind repairs are off by default (run 1a: never kept)
            r = a.handle("write slugify in code/s.py")
        assert (self.tmp / "ws" / "code" / "s.py").read_text() == good
        assert any(s.get("self_test") == "pass" for s in r.steps)

    def test_other_channel_must_be_fuller_than_x(self):
        x = "Atlas learns your routines and then runs them instantly, offline, on a normal laptop."
        c = Contract("write posts for X and Facebook", "posts/facebook.md", [], {"posts/x.md": x})
        assert any("more room than X" in f for f in c.check("Atlas learns routines and runs them offline fast."))
        long_fb = ("Ever wished your computer remembered how you work? Atlas watches a task succeed once, saves it "
                   "as a small skill, and the next time it simply runs it, offline, on the laptop you already own.")
        assert c.check(long_fb) == []

    def test_unsupported_status_claim_is_caught(self):
        c = Contract("draft a reply to my boss", "replies/boss.md", ["What is the campaign status?"], {})
        assert any("status" in f for f in c.check("Hi, the campaign is on track and there are no major risks."))
        c2 = Contract("draft a reply", "replies/boss.md", ["Notes: campaign is on track."], {})
        assert c2.check("Hi, the campaign is on track.") == []

    def test_template_result_names_the_fields(self):
        t = Tools(self.tmp / "ws", ask=lambda q: True, open_browser=False)
        t.write_file("tpl.md", "{{client}} / {{price}}")
        r = t.fill_template("tpl.md", "o.md", "company=Acme; price=1")
        assert "client=..." in r and "price=..." in r

    def test_shell_refuses_websites_without_asking(self):
        asked = []
        t = Tools(self.tmp / "ws", ask=lambda q: asked.append(q) or True, open_browser=False)
        with self.assertRaises(ToolError) as e:
            t.shell("start chrome https://mail.google.com")
        assert "open_url" in str(e.exception) and not asked

    def test_thread_posts_each_fit_in_one_x_post(self):
        c = Contract("turn blog.md into an X thread of 3 posts", "pack/x_thread.md", [], {})
        assert any("thread post" in f for f in c.check("short one\n\n" + "long words here " * 25 + "\n\nshort three"))
        assert c.check("First post about speed.\n\nSecond post about privacy.\n\nThird post about energy.") == []

    def test_reply_reminds_once_about_unread_files(self):
        brain = [{"action": "read_file", "args": {"path": "msg.txt"}, "answer": ""},
                 {"action": "write_file", "args": {"path": "r.md", "content": "Hi"}, "answer": ""},
                 {"action": "read_file", "args": {"path": "notes.md"}, "answer": ""},
                 {"action": "write_file", "args": {"path": "r.md", "content": "Hi, status is 70%"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "done"}]
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE])
        a.tools.write_file("msg.txt", "what is the status? it was in the meeting notes")
        a.tools.write_file("notes.md", "status 70%")
        a.tools.write_file("holiday_photos.md", "unrelated")
        r = a.handle("read msg.txt and draft a reply, save it to r.md")
        assert "NOT read: notes.md" in r.steps[1]["result"]
        assert "holiday_photos" not in r.steps[1]["result"]      # only files whose name fits the task
        assert (self.tmp / "ws" / "r.md").read_text() == "Hi, status is 70%"

    # ---------- Fresh-12 wiring fixes ----------
    def test_reflex_never_composes_a_requested_file(self):
        brain = [{"action": "write_file", "args": {"path": "out/n.md", "content": "Newsletter text"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "done"}]
        reflex = [{"simple": True, "action": "write_file", "args": {"path": "out/n.md", "content": "Hi all"}, "answer": ""}]
        a = make(self.tmp, brain=brain, reflex=reflex)
        r = a.handle("write my newsletter from notes.md and save it to out/n.md")
        assert r.gate == "brain" and (self.tmp / "ws" / "out" / "n.md").read_text() == "Newsletter text"

    def test_repeated_read_is_blocked_and_final_waits_for_the_file(self):
        brain = [{"action": "read_file", "args": {"path": "a.txt"}, "answer": ""},
                 {"action": "read_file", "args": {"path": "a.txt"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "done"},
                 {"action": "write_file", "args": {"path": "out/b.md", "content": "B"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "done"}]
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE])
        a.tools.write_file("a.txt", "facts")
        r = a.handle("turn a.txt into a summary and save it to out/b.md")
        assert "already did exactly this" in r.steps[1]["result"]
        assert "Not done yet" in r.steps[2]["result"]
        assert r.ok and (self.tmp / "ws" / "out" / "b.md").read_text() == "B"

    # ---------- Daily-10 v0.5 regression fixes ----------
    def test_broken_brain_reply_is_asked_again(self):
        brain = ['Sure, I will write the file now.',                           # not JSON at all: nothing to salvage
                 {"action": "write_file", "args": {"path": "a.md", "content": "Hello"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "done"}]
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE])
        r = a.handle("make a.md that says Hello to the team")
        assert r.ok and (self.tmp / "ws" / "a.md").read_text() == "Hello"
        assert "cut off or was not valid JSON" in a.brain.prompts[1]
        assert "cut off or was not valid JSON" not in a.brain.last_prompt     # the note is removed once it worked

    def test_three_broken_replies_still_stop(self):
        a = make(self.tmp, brain=["{bad", "{bad", "{bad"], reflex=[NOT_SIMPLE])
        r = a.handle("make a.md that says Hello to the team")
        assert not r.ok and r.answer.startswith("brain error")

    def test_template_amounts_keep_the_owners_format(self):
        from atlas.ladder import keep_number_format
        req = "make a proposal for Acme, AI automation at $4,000, using proposal_template.md"
        assert keep_number_format("client=Acme;price=4000;date=2026-12-05", req) == \
            "client=Acme;price=$4,000;date=2026-12-05"
        assert keep_number_format("price=$4,000; hours=40", req) == "price=$4,000; hours=40"
        assert keep_number_format("fee=150000", "monthly budget 150,000 JPY") == "fee=150,000 JPY"

    def test_too_similar_repair_shows_the_other_text(self):
        fb = "Atlas learns your routines once and then runs them instantly, offline, on your own laptop today."
        a = make(self.tmp, brain=[fb, "Your laptop can now remember work: one success becomes a reusable skill."],      # round 1: a tie is not kept, so the first repair must fix it
                 reflex=[])
        res = type("R", (), {"prompt_tokens": 0, "gen_tokens": 0, "steps": []})()
        step = {"tool": "write_file", "args": {"path": "posts/linkedin.md", "instructions": "a post"}}
        obs, new = a._write("write posts for LinkedIn and Facebook", step, ["req"], {"posts/facebook.md": fb}, res)
        assert "must NOT resemble" in a.brain.last_prompt and fb in a.brain.last_prompt
        assert new["args"]["content"].startswith("Your laptop")

    def test_repair_for_a_number_the_material_does_not_have_says_what_to_do(self):
        # first real run (Qwen3-4B, Fresh-12 F7): "2:00" for the material's 14:00; told only "numbers not found in the
        # sources: 2:00" the model wrote the same text again
        a = make(self.tmp, brain=["Join the workshop at 2:00 PM on 19 December, 3,000 yen.",
                                  "Join the workshop at 14:00 on 19 December, 3,000 yen."], reflex=[])
        res = type("R", (), {"prompt_tokens": 0, "gen_tokens": 0, "steps": []})()
        step = {"tool": "write_file", "args": {"path": "out/invite.md", "instructions": "an invitation"}}
        src = ["write an invitation to the workshop", "[file: info.md]\nWorkshop on 19 December, 14:00 to 16:00, 3,000 yen."]
        obs, new = a._write(src[0], step, src, {}, res)
        assert "numbers not found in the sources: 2:00" in a.brain.last_prompt
        assert "exactly the way the material writes it" in a.brain.last_prompt
        assert "14:00" in new["args"]["content"] and "all checks passed" in obs

    def test_a_repair_that_changed_nothing_is_not_asked_for_again(self):
        # the 8B answers the same question with the same words (Daily-10 v0.6 T5b): a second identical request only costs time
        fb = "Atlas learns your routines once and then runs them instantly, offline, on your own laptop today."
        a = make(self.tmp, brain=[fb, fb, "never asked for"], reflex=[])
        res = type("R", (), {"prompt_tokens": 0, "gen_tokens": 0, "steps": []})()
        step = {"tool": "write_file", "args": {"path": "posts/linkedin.md", "instructions": "a post"}}
        obs, new = a._write("write posts for LinkedIn and Facebook", step, ["req"], {"posts/facebook.md": fb}, res)
        assert a.brain.calls == 2 and "still failing: too similar" in obs

    def test_reflex_may_only_write_dictated_text(self):
        from atlas.ladder import dictated
        assert dictated("create a file hello.txt containing Hello Atlas", "Hello Atlas")
        assert dictated('make note.txt with "call Ken at 3"', "call Ken at 3")
        req = "Read msg_from_sato.txt and write a reply that answers her questions. Save it to out/f11_reply.md."
        assert not dictated(req, "Read msg_from_sato.txt and write a reply that answers her questions.")
        assert not dictated(req, "") and not dictated(req, None)

    def test_output_paths_and_must_include(self):
        from atlas.ladder import must_include, output_paths
        ex = {"durations_spec.md", "invoice_tools.py"}.__contains__
        assert output_paths("Write f in code/d.py that follows the rules in durations_spec.md.", ex) == ["code/d.py"]
        assert output_paths("save them to posts/x.md and posts/fb.md", ex) == ["posts/x.md", "posts/fb.md"]
        assert output_paths("invoice_tools.py is wrong. Please fix it in place.", ex) == ["invoice_tools.py"]
        got = must_include("write a LinkedIn post. Mention the launch price and when it ends. Save it to a.md")
        assert got == ["the launch price and when it ends"], got

    def test_data_extraction_may_copy_values(self):
        src = "Hana Ishikawa, Ishikawa Ceramics, hana@ishikawa.example, met at the fair in November"
        c = Contract("make a CSV of everyone with an email", "out/leads.csv", [src], {})
        assert c.check("name,company,email\nHana Ishikawa,Ishikawa Ceramics,hana@ishikawa.example") == []

    def test_brain_is_shown_which_files_exist(self):
        brain = [{"action": "final", "args": {}, "answer": "ok"}]
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE])
        a.tools.write_file("meeting_notes.md", "campaign 70% done")
        a.handle("reply to my boss")
        assert "meeting_notes.md" in a.brain.last_prompt

    def test_contract_catches_copy_length_and_invented_numbers(self):
        src = "Our agent turns a successful task into a saved skill. Next time it runs instantly, with no AI at all."
        c = Contract("write a post for X (under 280 characters)", "posts/x.md", [src], {})
        assert any("copies" in f for f in c.check(src))
        assert any("too long" in f for f in c.check("word " * 80))
        assert any("numbers" in f for f in c.check("We cut costs by 73% in 2019."))
        assert c.check("A local assistant that learns your routines and then does them without thinking twice.") == []
        assert x_length("日本") == 4

    def test_fill_template_accepts_commas_between_pairs(self):
        t = Tools(self.tmp / "ws", ask=lambda q: True, open_browser=False)
        t.write_file("tpl.md", "{{client}} pays {{price}} for {{service}} on {{date}}")
        r = t.fill_template("tpl.md", "out.md", "client=Acme Corp, price=$4,000, service=design, copy and ads, date=2026-12-05")
        assert "unfilled" not in r, r
        assert t.read_file("out.md") == "Acme Corp pays $4,000 for design, copy and ads on 2026-12-05"

    def test_template_tool_hidden_unless_asked(self):
        brain = [{"action": "final", "args": {}, "answer": "ok"}]
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE])
        a.handle("summarise the meeting")
        assert "fill_template" not in a.brain.schemas[0]["properties"]["action"]["enum"]


class RunawayStepTests(unittest.TestCase):
    """Daily-10 v0.6 T5b: the "values" text of fill_template ran away three times in a row (1,382 s, task lost).
    A brain step is short JSON; what a cut-off reply already said is used; every new attempt differs from the last."""
    TPL = "# Proposal for {{client}}\nDate: {{date}}\n{{service}} for {{client}}.\nTotal: {{price}}."
    REQ = ("draft a proposal for Sakura Trading from proposal_template.md for content marketing at $2,500 "
           "and save it as proposals/sakura.md")
    HEAD = '{"action": "fill_template", "args": {"template": "proposal_template.md", "output": "proposals/sakura.md", "values": "'
    FINAL = {"action": "final", "args": {}, "answer": "done"}
    FILLED = "# Proposal for Sakura Trading\nDate: 2026-12-05\ncontent marketing for Sakura Trading.\nTotal: $2,500."

    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def atlas(self, brain, features=None):
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE], features=features)       # None = the v0.7 defaults
        a.tools.write_file("proposal_template.md", self.TPL)
        return a

    def test_salvage_reads_what_a_cut_reply_already_said(self):
        from atlas.ladder import salvage, to_sentence_end, whole_pairs
        got, field = salvage(self.HEAD + "client=Sakura, da")
        assert field == ("args", "values") and got["action"] == "fill_template"
        assert got["args"] == {"template": "proposal_template.md", "output": "proposals/sakura.md", "values": "client=Sakura, da"}
        assert salvage('{"action": "final", "args": {}, "answer": "It is do') == ({"action": "final", "args": {}, "answer": "It is do"}, ("answer",))
        assert salvage('{"action": "read_file", "args": {"path": "a.md"}, "ans') == ({"action": "read_file", "args": {"path": "a.md"}}, ())
        assert salvage('{"action": "read_file", "args":') == ({"action": "read_file", "args": None}, ())
        assert salvage('{"action": "final", "args": {}, "answer": "a \\') == ({"action": "final", "args": {}, "answer": "a "}, ("answer",))
        assert salvage("Sure, here you go") == (None, None) and salvage("{bad") == (None, None) and salvage("") == (None, None)
        assert whole_pairs("client=A B, price=$2,500, service=x; note=cut of") == {"client": "A B", "price": "$2,500", "service": "x"}
        assert whole_pairs("client=A, client=B, client=") == {"client": "A"}                      # the first value wins
        assert to_sentence_end("Done. It covers the main poi") == "Done." and to_sentence_end("no end here") == "no end here"

    def test_runaway_values_holding_every_field_are_used_at_once(self):
        runaway = self.HEAD + "client=Sakura Trading, date=2026-12-05, price=2500, service=content marketing, notes=" + "content marketing " * 60
        a = self.atlas([runaway, self.FINAL])
        r = a.handle(self.REQ)
        assert r.ok and (self.tmp / "ws" / "proposals" / "sakura.md").read_text() == self.FILLED
        assert a.brain.calls == 2 and a.brain.budgets == [240, 240]            # a step is short: a runaway costs 240 tokens, not 1,200
        assert r.steps[0]["salvaged"].startswith("values kept")
        assert "content marketing content marketing" not in a.brain.last_prompt   # the runaway text never enters the conversation

    def test_runaway_values_with_wrong_names_get_the_templates_names(self):
        runaway = self.HEAD + "project=content marketing, description=" + "content marketing " * 60
        good = {"action": "fill_template", "args": {"template": "proposal_template.md", "output": "proposals/sakura.md",
                "values": "client=Sakura Trading; date=2026-12-05; service=content marketing; price=$2,500"}, "answer": ""}
        a = self.atlas([runaway, good, self.FINAL])
        r = a.handle(self.REQ)
        assert r.ok and (self.tmp / "ws" / "proposals" / "sakura.md").read_text() == self.FILLED
        assert 'cut off inside "values"' in a.brain.prompts[1]
        assert "exactly these fields: client, date, service, price" in a.brain.prompts[1]
        assert "client=...; date=...; service=...; price=..." in a.brain.prompts[1]
        assert "cut off inside" not in a.brain.last_prompt                      # the note is removed once it worked

    def test_the_same_runaway_twice_makes_the_third_attempt_different(self):
        runaway = self.HEAD + "project=" + "content marketing " * 60
        read = {"action": "read_file", "args": {"path": "proposal_template.md"}, "answer": ""}
        other = {"action": "write_file", "args": {"path": "proposals/sakura.md", "content": "Proposal for Sakura Trading"}, "answer": ""}
        a = self.atlas([runaway, runaway, read, other, self.FINAL])
        r = a.handle(self.REQ)
        enum = lambda i: a.brain.schemas[i]["properties"]["action"]["enum"]
        assert "fill_template" in enum(0) and "fill_template" in enum(1)
        assert "fill_template" not in enum(2) and "Do not use fill_template now" in a.brain.prompts[2]
        assert "fill_template" in enum(3)                                       # only that one attempt
        assert "Do not use fill_template" not in a.brain.prompts[3]
        assert r.ok and a.brain.budgets == [240] * 5
        assert (self.tmp / "ws" / "proposals" / "sakura.md").read_text() == "Proposal for Sakura Trading"
        b = make(self.tmp / "b", brain=[runaway] * 5, reflex=[NOT_SIMPLE])
        b.tools.write_file("proposal_template.md", self.TPL)
        r = b.handle(self.REQ)
        assert not r.ok and r.answer.startswith("brain error") and b.brain.calls == 3   # 3 x 240 tokens, then an honest stop

    def test_cut_off_long_text_is_handed_to_the_writer(self):
        cut = '{"action": "write_file", "args": {"path": "a.md", "content": "Dear team, ' + "welcome " * 50
        a = make(self.tmp, brain=[cut, "Dear team, welcome aboard and thank you.", self.FINAL], reflex=[NOT_SIMPLE])
        r = a.handle("make a.md that welcomes the team")
        assert r.ok and (self.tmp / "ws" / "a.md").read_text() == "Dear team, welcome aboard and thank you.\n"
        assert r.steps[0]["salvaged"] == "long text handed to the writer" and a.brain.calls == 3

    def test_cut_off_final_answer_gets_room_only_when_the_answer_is_the_product(self):
        cut = '{"action": "final", "args": {}, "answer": "Recursion is when a function calls itself. It needs a base'
        full = {"action": "final", "args": {}, "answer": "Recursion is when a function calls itself. It needs a base case."}
        a = make(self.tmp, brain=[cut, full], reflex=[NOT_SIMPLE])
        r = a.handle("explain recursion")
        assert r.ok and r.answer.endswith("base case.") and a.brain.budgets == [240, 1200]
        b = make(self.tmp / "b", brain=[{"action": "write_file", "args": {"path": "out/b.md", "content": "B"}, "answer": ""},
                                        '{"action": "final", "args": {}, "answer": "I wrote the summary. It covers the main poi'],
                 reflex=[NOT_SIMPLE])
        r = b.handle("write a summary of our plan and save it to out/b.md")
        assert r.ok and r.answer == "I wrote the summary." and b.brain.budgets == [240, 240]

    def test_cut_off_tool_step_with_whole_args_is_run(self):
        cut = '{"action": "read_file", "args": {"path": "a.txt"}, "answer": "Now I will read the file and then ' + "think " * 40
        a = make(self.tmp, brain=[cut, self.FINAL], reflex=[NOT_SIMPLE])
        a.tools.write_file("a.txt", "facts")
        r = a.handle("show me a.txt")
        assert r.ok and r.trace == [{"tool": "read_file", "args": {"path": "a.txt"}}] and a.brain.calls == 2


class FastPathTests(unittest.TestCase):
    """v0.7 C1: Atlas plans "read these, write those" itself; the brain replies are plain texts, no JSON steps."""
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def atlas(self, brain, files, features=("fast",)):
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE], features=features)
        for name, text in files.items():
            a.tools.write_file(name, text)
        return a

    def test_two_outputs_are_planned_x_first_without_json_steps(self):
        x = "Your routines, remembered: Atlas saves what worked and replays it offline."
        fb = ("Ever wished your computer remembered how you work? Atlas watches a task succeed once, saves it as "
              "a small skill, and next time simply runs it, offline, on the laptop you already own.")
        a = self.atlas([x, fb], {"notes.md": "Atlas is a local assistant. It learns routines and runs them offline."})
        r = a.handle("using notes.md, write a different post for X (under 280 characters) and for Facebook, "
                     "save them to posts/facebook.md and posts/x.md")
        assert r.ok and r.gate == "brain" and a.brain.calls == 2
        assert [(s["tool"], s["args"]["path"]) for s in r.trace] == [
            ("read_file", "notes.md"), ("write_file", "posts/x.md"), ("write_file", "posts/facebook.md")]
        assert [c["kind"] for c in r.calls] == ["write", "write"]
        assert (self.tmp / "ws" / "posts" / "x.md").read_text().strip() == x

    def test_resolve_newest_current_files_and_references(self):
        files = {"price_list_2025.md": "# Prices 2025\nweb 50,000",
                 "price_list_2026.md": "# Prices 2026\nweb 60,000. Discounts: see clients.csv",
                 "clients.csv": "name,tier\nA,gold", "release_notes.md": "# OLD release notes\nsuperseded by v2",
                 "invoices.csv": "id,client\nINV-2026-031,Yamamoto", "other.md": "# nothing"}
        got, why = plan.resolve("quote me from my current price list", files)
        assert got == ["price_list_2026.md", "clients.csv"], got
        assert why["clients.csv"] == "named inside another chosen file"
        assert plan.resolve("summarise the release notes", files)[0] == []                    # old, not named
        assert plan.resolve("summarise release_notes.md", files)[0] == ["release_notes.md"]  # named: used as is
        got, why = plan.resolve("follow up on invoice INV-2026-031", files)
        assert got == ["invoices.csv"] and why["invoices.csv"] == "contains INV-2026-031"

    def test_reply_task_picks_files_and_follows_names_inside_them(self):
        files = {"msg.txt": "Hi, what are your opening hours?", "faq.md": "# FAQ\nHours are in hours.md.",
                 "hours.md": "# Hours\nMonday to Friday, 9 to 5.", "old_faq.md": "# OLD faq\nsuperseded",
                 "helper.py": "x = 1", "photos.md": "# Holiday photos"}
        a = self.atlas([{"files": ["faq.md", "out/reply.md", "helper.py"]},
                        "Thanks for asking! We are open on weekdays, from nine until five."], files)
        r = a.handle("Read msg.txt and write a reply that answers her questions. Save it to out/reply.md.")
        enum = a.brain.schemas[0]["properties"]["files"]["items"]["enum"]
        assert "out/reply.md" not in enum and "helper.py" not in enum and "old_faq.md" not in enum
        assert "faq.md" in enum and "hours.md" in enum
        assert [s["args"]["path"] for s in r.trace if s["tool"] == "read_file"] == ["msg.txt", "faq.md", "hours.md"]
        assert "Monday to Friday" in a.brain.last_prompt                       # the file named inside faq.md was read
        assert [c["kind"] for c in r.calls] == ["pick", "write"] and r.ok
        assert r.steps[1]["picked"] == ["faq.md"]                               # only names that were offered, helper.py is code

    def test_pick_question_names_what_this_task_needs_and_gives_no_example_words(self):
        # First real run (Qwen3-4B, Fresh-12 F4): the question listed "prices, dates, numbers, sign-ups, availability,
        # rules" as examples and allowed 3 files; the model chose price_list, availability and signups (the example
        # words), not the launch plan, and wrote the posts from the wrong files.
        files = {"release_notes_v2.md": "# Sorter 2.0 - release notes\nFaster sorting.", "launch_plan.md": "# Sorter 2.0 - launch plan\nLaunch price 4,800 until 20 December.",
                 "price_list.md": "# Price list\nWeb page 60,000", "availability.md": "# My availability\nBooked until January.",
                 "signups.csv": "name,status\nA,confirmed"}
        a = self.atlas([{"files": ["launch_plan.md", "price_list.md", "availability.md"]}, "Sorter 2.0 is out: 4,800 until 20 December."], files)
        r = a.handle("Using release_notes_v2.md, write an announcement. Mention the launch price and when it ends. Save it to out/post.md.")
        ask = a.brain.prompts[0].split("(Atlas planning step")[-1]
        assert "The text must contain: the launch price and when it ends." in ask
        for word in ("prices, dates", "sign-ups", "availability, rules"):
            assert word not in ask, word                                         # no example words that double as file names
        assert a.brain.schemas[0]["properties"]["files"]["maxItems"] == 2
        assert [s for s in r.steps if s["action"] == "pick"][0]["picked"] == ["launch_plan.md", "price_list.md"]      # never a third
        # a reply task is asked for the answers, a task without a source file for its facts
        b = self.atlas([{"files": []}, "Dear Ms Sato, thank you."], {"msg.txt": "Hi, what are your hours?", "hours.md": "# Hours\n9 to 5"})
        b.handle("Read msg.txt and write a reply that answers her questions. Save it to out/reply.md.")
        assert "The text must answer the questions asked in the material above." in b.brain.prompts[0]

    def test_a_file_with_a_line_that_answers_is_read_without_asking_the_model(self):
        """First real 8B run of v0.7: asked which other files hold the facts, the model listed none (Daily-10 T9a,
        Fresh-12 F4), and both texts were then written with invented figures."""
        files = {"msg_boss.txt": "Hi Alex,\n1. What is the current status of the Q1 campaign, and is anything at risk?\n"
                                 "2. Can we stay within the 150,000 JPY monthly ad budget, or do you need more?\nThanks,\nDirector",
                 "meeting_notes.md": "Weekly sync, 3 Dec. Attendees: Alex, Mina.\nMina: Q1 campaign drafts are 70% done; YouTube script missing.\n"
                                     "Budget for paid ads stays at 150,000 JPY per month until results are in.",
                 "msg_friend.txt": "hey!! long time :) are you free for dinner this saturday?",
                 "blog.md": "Why your AI assistant should get faster every day", "notes.md": "Idea notes: local AI that gets faster the more you use it"}
        a = self.atlas(["Hi Director, the drafts for the Q1 campaign are 70% done and only the YouTube script is missing. "
                        "Yes: we stay within the 150,000 JPY budget."], files)
        r = a.handle("read msg_boss.txt and draft a reply that answers each of the questions, save it to replies/boss.md")
        assert r.ok and [c["kind"] for c in r.calls] == ["write"]                 # no pick call: code found the file
        assert [s["args"]["path"] for s in r.trace if s["tool"] == "read_file"] == ["msg_boss.txt", "meeting_notes.md"]
        assert r.steps[1]["why"].startswith("has the line: Budget for paid ads stays at 150,000 JPY")
        assert "70% done" in a.brain.last_prompt
        # nothing in the folder says anything about the friend's questions: the model is asked, and has to say "none"
        # in so many words (an empty list was the shortest reply the old format allowed)
        b = self.atlas([{"files": ["none"]}, "Yes, Saturday works for me. See you there!"], {})
        r = b.handle("read msg_friend.txt and draft a friendly reply that answers the questions, save it to replies/friend.md")
        sch = b.brain.schemas[0]["properties"]["files"]
        assert [c["kind"] for c in r.calls] == ["pick", "write"] and sch["minItems"] == 1 and "none" in sch["items"]["enum"]
        assert [s for s in r.steps if s["action"] == "pick"][0]["picked"] == []
        assert 'Answer "none" only if no file here could hold it.' in b.brain.prompts[0]
        assert "most tasks need one file or none" not in b.brain.prompts[0].lower()

    def test_a_reply_that_ran_in_a_loop_is_not_shown_back_in_full(self):
        """First 8B run (Fresh-12 F3): the code was `.replace('　', '')` about 180 times, up to the token cap; the repair
        showed all of it back and got the same loop again (661 s for a file that does not compile)."""
        from atlas.ladder import runaway
        loop = "def clean_phone(text):\n    text = text" + ".replace('　', '')" * 150 + ".replace('　',"
        start, piece, times = runaway(loop)
        assert times == 150 and piece * 2 in loop and loop[:start].startswith("def clean_phone(text):\n    text = text")
        assert runaway("def f(x):\n    return x\n") is None and runaway("Ha ha ha ha ha ha.") is None
        good = "import unicodedata\n\n\ndef clean_phone(text):\n    return unicodedata.normalize('NFKC', text)\n"
        a = self.atlas([loop, good, "assert clean_phone('a') == 'a'"], {"rules.md": "Convert full-width characters to normal ones."})
        r = a.handle("Write clean_phone(text) in code/phones.py following rules.md.")
        fix = a.brain.prompts[1]
        assert "150 times in a row until it was cut off" in fix and "Write every step once" in fix
        assert fix.count(".replace(") <= 4 and len(fix) < 3000                   # the piece is shown, not 150 copies of it
        assert r.ok and (self.tmp / "ws" / "code" / "phones.py").read_text().strip() == good.strip()

    def test_a_time_is_written_the_way_the_material_writes_it(self):
        """First 4B run (Fresh-12 F7): the material said "14:00 to 16:00", the post said "at 2:00 PM"."""
        from atlas.contracts import clock
        src = ["When: Saturday 19 December 2026, 14:00 to 16:00\nDoors open at 13:30.\nWhere: Hachi Space"]
        assert clock("Join us on December 19 at 2:00 PM at Hachi Space.", src) == "Join us on December 19 at 14:00 at Hachi Space."
        assert clock("From 2:00 PM to 4:00 PM, doors at 1:30pm.", src) == "From 14:00 to 16:00, doors at 13:30."
        assert clock("It starts at 2 p.m. on Saturday.", src) == "It starts at 14:00 on Saturday."
        assert clock("It starts at 2 p.m. Bring a laptop.", src) == "It starts at 14:00. Bring a laptop."
        # left as written: a pair with one PM, a time the material does not have, a material that writes PM itself
        dash = chr(0x2013)
        for same in ("Saturday, 2:00 " + dash + " 4:00 PM.", "From 2 to 4 PM.", "Lunch is at 12:30 PM.", "In 2026 I am there."):
            assert clock(same, src) == same, same
        assert clock("See you at 2:00 PM.", ["Starts 2:00 PM (14:00 JST)"]) == "See you at 2:00 PM."
        a = self.atlas(["Join our workshop on 19 December 2026 at 2:00 PM at Hachi Space. See you there!"], {"workshop.md": src[0]},
                       features=("fast", "limits"))
        r = a.handle("Using workshop.md, write a short invitation and save it to out/invite.md.")
        got = (self.tmp / "ws" / "out" / "invite.md").read_text()
        assert r.ok and "at 14:00 at Hachi Space" in got and "PM" not in got, got
        assert [c["kind"] for c in r.calls] == ["write"]         # and no repair is asked for "2:00 is not in the sources"

    def test_evidence_is_a_line_that_shares_the_subject_not_a_word(self):
        files = {"launch_plan.md": "# Sorter 2.0 - launch plan\n- The launch price ends on Sunday 20 December 2026.\n- Launch price: 4,800 yen.",
                 "price_list.md": "# Price list\nWeb page 60,000 yen", "todo.md": "- renew the bike pass before 20 December",
                 "blog.md": "Last month I rewrote my scripts."}
        names = sorted(files)
        ask = plan.wanted("Using notes.md, write a post. Mention the launch price and when it ends.", ["the launch price and when it ends"], ["notes"])
        assert ask == ["the launch price and when it ends"]                       # not a reply: no questions are collected
        assert plan.evidence(ask, files, names) == [("launch_plan.md", "- The launch price ends on Sunday 20 December 2026.")]
        assert plan.covered(ask, [files["launch_plan.md"]]) and not plan.covered(["Could you start this December?"], [files["launch_plan.md"]])
        assert plan.evidence(["last month's numbers"], files, names) == []        # two shared words are not a subject
        assert plan.evidence(["how many seats are still left"], files, names) == []
        q = plan.wanted("write a reply that answers her questions", [], ["Hello,\nHow long would it take to build? I run a bakery.\nThanks"])
        assert q == ["How long would it take to build?"]
        # a file that another file points to in words is read too; a plain mention is not a pointer
        more = {"newsletter_notes.md": "Include last month's numbers (they are in my stats file).", "stats_2026.csv": "month,projects\n2026-11,14",
                "contacts.txt": "Hana: send her the price list", "price_list_2026.md": "# Price list\nWeb page 60,000"}
        got, why = plan.resolve("write my newsletter from newsletter_notes.md", more)
        assert got == ["newsletter_notes.md", "stats_2026.csv"] and why["stats_2026.csv"] == "described inside another chosen file"
        assert plan.resolve("make a list of people from contacts.txt", more)[0] == ["contacts.txt"]

    def test_turn_a_named_file_makes_no_pick_call(self):
        a = self.atlas(["A short post about the blog."], {"blog.md": "Long blog text about Atlas.", "notes.md": "x"})
        r = a.handle("turn blog.md into a post and save it to out/x.md")
        assert a.brain.calls == 1 and [c["kind"] for c in r.calls] == ["write"]

    def test_requests_for_the_loop_are_not_taken(self):
        a = self.atlas([], {"tpl.md": "Hello {{name}}", "n.md": "notes"})
        assert a._fast("read https://example.com/page and save 5 points to out/a.md") is None
        assert a._fast("fill the template into out/a.md") is None
        assert a._fast("write out/a.md from tpl.md") is None                      # named file holds {{ }}
        assert a._fast("summarise missing_file.md into out/a.md") is None          # input not there: the loop reports it
        assert a._fast("explain recursion") is None                               # no output file

    def test_exception_in_the_fast_path_falls_back_to_the_loop(self):
        brain = [{"action": "write_file", "args": {"path": "a.md", "content": "Hello"}, "answer": ""},
                 {"action": "final", "args": {}, "answer": "done"}]
        a = self.atlas(brain, {})
        a._fast = lambda request: 1 / 0
        r = a.handle("make a.md that says Hello to the team")
        assert r.ok and (self.tmp / "ws" / "a.md").read_text() == "Hello"
        assert any("fast path failed" in n for n in r.notes)

    def test_once_a_file_is_written_the_loop_does_not_take_over(self):
        class Dying(FakeEngine):
            def complete(self, prompt, n_predict=512, schema=None):
                if self.replies and isinstance(self.replies[0], Exception):
                    self.calls += 1
                    raise self.replies.pop(0)
                return super().complete(prompt, n_predict, schema)
        x = "Your routines, remembered: Atlas saves what worked and replays it offline."
        a = self.atlas([], {"notes.md": "Atlas is a local assistant. It learns routines and runs them offline."})
        a.brain = Dying([x, RuntimeError("HTTP 400: the request exceeds the available context size"),
                         {"action": "final", "args": {}, "answer": "the loop must not be asked"}])
        r = a.handle("using notes.md, write a different post for X (under 280 characters) and for Facebook, "
                     "save them to posts/facebook.md and posts/x.md")
        assert a.brain.calls == 2 and not r.ok                               # no step loop after x.md was written
        assert (self.tmp / "ws" / "posts" / "x.md").read_text().strip() == x and not (self.tmp / "ws" / "posts" / "facebook.md").exists()
        assert r.answer.startswith("Wrote posts/x.md. NOT written: posts/facebook.md (RuntimeError: HTTP 400"), r.answer
        assert not any("fast path failed" in n for n in r.notes) and r.crystal is None

    def test_before_anything_is_written_an_engine_error_is_a_failed_result_not_a_restart(self):
        # round 1: the loop must not be asked to redo the same write (it used to restart the whole task)
        class Dying(FakeEngine):
            def complete(self, prompt, n_predict=512, schema=None):
                if self.replies and isinstance(self.replies[0], Exception):
                    self.calls += 1
                    raise self.replies.pop(0)
                return super().complete(prompt, n_predict, schema)
        a = self.atlas([], {"notes.md": "Atlas is a local assistant."})
        a.brain = Dying([RuntimeError("engine hiccup"), {"action": "final", "args": {}, "answer": "the loop must not be asked"}])
        r = a.handle("turn notes.md into a post and save it to out/p.md")
        assert not r.ok and a.brain.calls == 1 and not (self.tmp / "ws" / "out" / "p.md").exists()
        assert "engine hiccup" in r.answer and r.answer.startswith("Nothing was written. NOT written: out/p.md (RuntimeError")
        assert not any("fast path failed" in n for n in r.notes)

    def test_an_owner_no_to_overwriting_is_final(self):
        asked = []
        a = self.atlas(["def total(items):\n    return sum(items)\n", "assert total([1, 2]) == 3",
                        {"action": "final", "args": {}, "answer": "the loop must not be asked"}],
                       {"mod.py": "def total(items):\n    return 0\n"})
        a.tools.ask = lambda q: asked.append(q) or not q.startswith("Overwrite")
        r = a.handle("mod.py gives wrong totals. Please fix it in place.")
        # the code and its tester call, then the question, once: no second writing of the text by the step loop
        assert a.brain.calls == 2 and len([q for q in asked if q.startswith("Overwrite")]) == 1
        assert not r.ok and r.answer == "Nothing was written. NOT written: mod.py (owner declined overwriting mod.py)."
        assert (self.tmp / "ws" / "mod.py").read_text() == "def total(items):\n    return 0\n"

    def test_fit_keeps_four_long_sources_inside_the_window(self):
        out = plan.fit(["a" * 5000, "b" * 5000, "c" * 5000, "d" * 5000])
        assert sum(len(s) for s in out) <= 7500 and all(s.endswith("[... cut ...]") for s in out)
        assert plan.fit(["short", "text"]) == ["short", "text"]
        assert sum(plan._cost(s) for s in plan.fit(["あ" * 4000, "い" * 4000])) <= 7500
        # a Japanese character is about one token (four Latin characters' worth): one long Japanese file keeps 1,500
        # characters, two keep under 1,875 together; English text is cut exactly where it was before
        one = plan.fit(["あ" * 4000])[0]
        assert 1400 < sum(ch == "あ" for ch in one) <= 1500 and one.endswith("[... cut ...]")
        assert sum(ch in "あい" for s in plan.fit(["あ" * 4000, "い" * 4000]) for ch in s) <= 1875
        assert [len(s) for s in plan.fit(["a" * 5000, "b" * 200])] == [3000, 200]
        block = Atlas._task_block("req", ["req", "[file: ja.md]\n" + "あ" * 4000, "[file: en.md]\n" + "word " * 500])
        assert sum(ch == "あ" for ch in block) <= 1500 and block.count("word ") == 500      # the step loop's writer too

    def test_scan_skips_hidden_deep_and_binary_files(self):
        root = self.tmp / "scan"
        for rel, txt in (("a.md", "1"), ("sub/b.csv", "2"), ("sub/deep/c.md", "3"), (".git/d.md", "4"), ("__x/e.md", "5"), ("p.png", "6")):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(txt)
        assert sorted(plan.scan(root)) == ["a.md", "sub/b.csv"]


class FigureTests(unittest.TestCase):
    """v0.7 C3: rows are counted and sums done by code; the model only says what to add up."""
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def test_digest_counts_rows_and_values(self):
        d = figures.table_digest("s.csv", "name,status\nAki,confirmed\nBo,confirmed\nCy,cancelled\n")
        assert "s.csv: 3 rows (not counting the header)." in d
        assert "s.csv, column status: confirmed = 2, cancelled = 1." in d
        assert "column name" not in d                                    # a column of unique names is skipped

    def test_digest_sums_numeric_columns(self):
        d = figures.table_digest("m.csv", "month,amount\nOct,1200\nNov,\"3,400\"\nDec,500.5\n")
        assert "m.csv, column amount: sum 5,100.50, smallest 500.50, largest 3,400." in d
        assert figures.table_digest("e.csv", "only,a,header\n") == ""
        assert len(figures.table_digest("w.csv", "a,b,c,d,e,f,g,h\n" + "1,1,1,1,1,1,1,1\n" * 3).splitlines()) <= 6

    def test_calc_follows_the_f8_chain(self):
        lines = ("ITEMS\n- script | 1 | 60000\nCALC:\nscript = ¥60,000 × 1\ntraining = 20000 * 1\n"
                 "maintenance = 8,000 x 3 = 24,000\nproject items = script + training\n"
                 "discount = 10% * project_items\nsubtotal = project_items - discount + maintenance\n"
                 "tax = subtotal * 0.10\ntotal = subtotal + tax\n")
        got = figures.calc(lines, dt.date(2026, 12, 5))
        assert {k: v for k, (_, v) in got.items()} == {"script": 60000, "training": 20000, "maintenance": 24000,
                                                       "project_items": 80000, "discount": 8000, "subtotal": 96000,
                                                       "tax": 9600, "total": 105600}

    def test_calc_drops_anything_unsafe_or_broken(self):
        got = figures.calc("a = __import__('os').system('x')\nb = 9**9**9\nc = 1/0\nd = unknown + 1\ne = open('f')\n"
                           "f = [1, 2]\ng = 2 + 3", dt.date(2026, 12, 5))
        assert list(got) == ["g"] and got["g"][1] == 5

    def test_calc_dates_and_weekdays(self):
        got = figures.calc("seats_left = 12 - 5\nvalid_until = 2026-12-05 + 30\ndays_late = today - 2026-11-30",
                           dt.date(2026, 12, 5))
        assert got["seats_left"][1] == 7 and got["days_late"][1] == 5
        assert got["valid_until"][1] == dt.date(2027, 1, 4)
        assert "Monday, 4 January 2027" in figures.show(got["valid_until"][1])

    def test_has_number_and_required_figures(self):
        assert figures.has_number("Only 7 seats left", 7) and figures.has_number("残り７席です", 7)
        assert figures.has_number("Total ¥105,600", 105600)
        assert not figures.has_number("17 seats", 7) and not figures.has_number("7.5", 7)
        figs = {"seats_left": ("12 - 5", 7), "valid_until": ("x", dt.date(2027, 1, 4)), "script": ("1", 60000)}
        assert figures.required_for(["how many seats are still left"], figs) == [("seats_left", 7)]
        f8 = {k: ("x", 1) for k in ("subtotal", "discount", "tax", "total", "script")}
        got = [k for k, _ in figures.required_for(["a subtotal, any discount they qualify for, 10% consumption tax and the total"], f8)]
        assert got == ["subtotal", "discount", "tax", "total"]

    def test_contract_fails_when_a_computed_figure_is_missing(self):
        c = Contract("tell people how many seats are left", "out/p.md", [], {})
        c.required = [("seats_left", 7)]
        assert any("computed figure seats_left = 7 is missing" in f for f in c.check("Join us in December!"))
        assert c.check("Join us in December: only 7 seats are left.") == []

    def _atlas(self, brain, features):
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE], features=features)
        a.tools.write_file("workshop_info.md", "# December workshop\nCapacity: 12 seats.\nDate: 20 December.")
        a.tools.write_file("workshop_signups.csv", "name,status\nAki,confirmed\nBo,confirmed\nCy,confirmed\n"
                           "Di,confirmed\nEl,confirmed\nFu,cancelled\n")
        return a

    def test_ladder_figures_sheet_missing_number_then_repair(self):
        brain = ["ITEMS: seats | 5 signed up\nCALC:\nseats_left = 12 - 5",
                 "Our December workshop is coming. Seats are limited, so book your place soon.",
                 "Our December workshop is coming and only 7 seats are left: book your place soon."]
        a = self._atlas(brain, {"fast", "figures"})
        r = a.handle("Using workshop_info.md and workshop_signups.csv write a post inviting people to the workshop. "
                     "Tell people how many seats are still left. Save it to out/post.md.")
        assert r.ok and a.brain.calls == 3 and [c["kind"] for c in r.calls] == ["figures", "write", "repair"]
        assert "7 seats are left" in (self.tmp / "ws" / "out" / "post.md").read_text()
        assert "computed figure seats_left = 7 is missing" in a.brain.last_prompt            # the repair asked for it
        assert "State these computed figures: seats_left = 7" in a.brain.last_prompt
        assert "workshop_signups.csv, column status: confirmed = 5, cancelled = 1." in a.brain.last_prompt
        assert any("seats_left = 12 - 5 = 7" in n for n in r.notes)                           # the owner can check the formula
        assert "Where a figure is a sum" not in a.brain.last_prompt                           # 12 - 5 has no items to list
        assert "Output only the data itself" not in a.brain.last_prompt       # reading a CSV does not make the post a table

    def test_only_a_table_to_write_is_a_data_file(self):
        """The word csv in the name of a file to READ made the text a data file: the writer of an e-mail was told
        'Output only the data itself (for CSV: the exact header asked for ...)' and the prose checks were off."""
        data = lambda req, path: Contract(req, path, [], {}, [path]).is_data
        assert not data("Using clients.csv and price_list.md write an email to Tanaka Foods, save it to out/mail.md", "out/mail.md")
        assert not data("write a post from the signups spreadsheet, save it to out/p.md", "out/p.md")
        assert not data("answer her with the numbers in the table of prices.md, save it to out/r.md", "out/r.md")
        assert data("make a CSV of everyone with an email, save it to out/leads.csv", "out/leads.csv")
        assert data("go through contacts.txt, save the people to out/people.json", "out/people.json")
        assert data("make a table of all open invoices from invoices.csv and save it to out/open.md", "out/open.md")
        assert data("turn notes.md into a comparison table, save it to out/t.md", "out/t.md")
        assert data("list the prices in a table and save it to out/prices.md", "out/prices.md")
        assert data("export the contacts as CSV to out/contacts.txt", "out/contacts.txt")

    def test_a_plain_number_is_not_a_computed_figure(self):
        """First 8B run (Fresh-12 F7): the reply was "boxes_left = 12" (the name of the prompt's own example),
        "seats_left = 12" (the capacity), "coffee_included = 1"; as 'exact figures' they went into the post:
        "There are 12 seats left and 12 boxes left"."""
        seen = []
        assert figures.calc("boxes_left = 12\nseats_left = 12\nprice_per_person = 3000", seen=seen) == {}
        assert seen == ["seats_left", "price_per_person"]                         # read, but nothing was computed
        assert figures.calc("capacity = 12\nsigned_up = 5\nseats_left = capacity - signed_up") == {"seats_left": ("capacity - signed_up", 7)}
        got = figures.calc("- Subtotal: 60,000 + 20,000 + 3 x 8,000 = 104,000\n- Tax: 10% of subtotal\n"
                           "Script: 1 | a small script | 60,000\nSubtotal is 60000 plus 20000 = 80000")
        assert {k: v for k, (_, v) in got.items()} == {"subtotal": 104000, "tax": 10400}       # a colon is fine, a sentence is not
        assert "2026-12-31" not in figures.FIGURES_TEXT                           # no date in the prompt that a text could repeat
        a = self._atlas(["boxes_left = 12\nseats_left = 12\ncoffee_included = 1",
                         "Our December workshop is coming: book your place soon."], {"fast", "figures"})
        r = a.handle("Using workshop_info.md and workshop_signups.csv write a post inviting people to the workshop. "
                     "Tell people how many seats are still left. Save it to out/post.md.")
        assert [c["kind"] for c in r.calls][:2] == ["figures", "write"]           # the plain lines were read: no second figures call
        assert "seats_left" not in a.brain.prompts[1] and "boxes_left" not in a.brain.prompts[1]

    def test_figures_that_cannot_be_read_are_asked_for_again_in_the_strict_form(self):
        # first 8B run (Fresh-12 F8): 276 tokens of reply, no line a program could calculate, and the quote was then
        # written with totals worked out by heart (168,000 where 96,000 was right)
        brain = ["ITEMS: seats | 5 signed up\nCALC:\nSeats that are left over is 12 minus 5 = 7",
                 "seats_left = 12 - 5",
                 "Our December workshop is coming and only 7 seats are left: book your place soon."]
        a = self._atlas(brain, {"fast", "figures"})
        r = a.handle("Using workshop_info.md and workshop_signups.csv write a post inviting people to the workshop. "
                     "Tell people how many seats are still left. Save it to out/post.md.")
        assert r.ok and [c["kind"] for c in r.calls] == ["figures", "figures", "write"]
        step = [s for s in r.steps if s["action"] == "figures"][0]
        assert step["lines"] == 1 and step["again"] and step["unread"].startswith("ITEMS: seats")      # kept in the run's record
        assert "found no line it can calculate" in a.brain.prompts[1] and "is 12 minus 5 = 7" in a.brain.prompts[1]
        assert "7 seats are left" in (self.tmp / "ws" / "out" / "post.md").read_text()

    def test_a_total_made_of_items_is_shown_with_its_items(self):
        # first real run (Qwen3-4B, Fresh-12 F8): subtotal, tax and total were right, the item prices were not in the quote
        a = make(self.tmp, brain=["CALC:\nsubtotal = 60000 + 20000 + 3*8000\ntax = 0.1*subtotal\ntotal = subtotal + tax",
                                  "Dear Tanaka Foods,\n- Script 60,000\n- Training 20,000\n- Maintenance 3 x 8,000\n"
                                  "Subtotal 104,000, tax 10,400, total 114,400.\nKenta"],
                 reflex=[NOT_SIMPLE], features={"fast", "figures"})
        a.tools.write_file("prices.md", "# Prices\nScript 60,000. Training 20,000. Maintenance 8,000 a month.")
        r = a.handle("Using prices.md write a quote for Tanaka Foods with a subtotal, tax and the total. Save it to out/quote.md.")
        assert r.ok and "State these computed figures: subtotal = 104,000; tax = 10,400; total = 114,400." in a.brain.last_prompt
        assert "Where a figure is a sum, first list the items it is made of with their amounts" in a.brain.last_prompt

    def test_bullets_are_asked_for_only_when_the_request_asks_for_a_list(self):
        """Fresh-12 F8, 4B and 8B: "a quote from my current price list" was told to write one Markdown bullet per point
        (the word "list"), and the quote came out as five bullets without the items and their prices."""
        from atlas.ladder import BULLETS
        for req in ("save 5 key points to research/llm.md", "write a list of action items to docs/a.md", "list the decisions in docs/d.md",
                    "make a to-do list from notes.md", "write the next steps as bullets"):
            assert BULLETS.search(req), req
        for req in ("Write them a quote from my current price list with a subtotal", "tell the mailing list about it", "answer the listing question"):
            assert not BULLETS.search(req), req
        a = make(self.tmp, brain=["CALC:\nsubtotal = 60000 + 20000", "Dear Tanaka Foods,\nScript 60,000, training 20,000: subtotal 80,000.\nKenta"],
                 reflex=[NOT_SIMPLE], features={"fast", "figures"})
        a.tools.write_file("price_list_2026.md", "# Price list\nScript 60,000. Training 20,000.")
        a.handle("Write Tanaka Foods a quote from my current price list with a subtotal. Save it to out/quote.md.")
        assert "price_list_2026.md" in a.brain.last_prompt and "Markdown bullet line" not in a.brain.last_prompt

    def test_no_figures_call_when_the_request_has_no_figure_word(self):
        a = self._atlas(["A friendly invitation to the December workshop, come along and learn something new."], {"fast", "figures"})
        r = a.handle("Using workshop_info.md and workshop_signups.csv write a short invitation. Save it to out/post.md.")
        assert a.brain.calls == 1 and [c["kind"] for c in r.calls] == ["write"]
        # no figure asked for: no sheet either. Its column sums, marked "exact, use them as they are", invite wrong numbers
        assert not any("figures computed by Atlas" in n for n in r.notes)
        assert "figures computed by Atlas" not in a.brain.last_prompt and "confirmed = 5" not in a.brain.last_prompt

    def test_table_sums_are_not_offered_when_the_task_asks_for_one_rows_numbers(self):
        # Fresh F6 passed before v0.7; the always-on sheet would have told the writer "sum 34" for "last month's numbers" (14)
        a = make(self.tmp, brain=["Subject: Thank you\n\nIn November we delivered 14 projects. Kenta"], reflex=[NOT_SIMPLE],
                 features={"fast", "figures"})
        a.tools.write_file("newsletter_notes.md", "Thank everyone, with last month's numbers (they are in stats_2026.csv).")
        a.tools.write_file("stats_2026.csv", "month,projects_delivered\n2026-09,9\n2026-10,11\n2026-11,14\n")
        r = a.handle("Write my newsletter from newsletter_notes.md and save it to out/n.md. Include last month's numbers.")
        assert r.ok and "sum 34" not in a.brain.last_prompt and "2026-11,14" in a.brain.last_prompt

    def test_calc_survives_what_an_8b_writes_around_the_arithmetic(self):
        reply = ("1. ITEMS:\n- script | 1 (\"a small script\") | 60,000\n2. RULES: \"Maintenance is never discounted.\"\n"
                 "3. CALC: script = ¥60,000 × 1\n- training = 20,000 x 1 session\n- **maintenance** = 8,000 x 3 months = 20,000\n"
                 "* project_items = script + training\ndiscount = 10% of project_items\n"
                 "subtotal = project_items - discount + maintenance (maintenance is not discounted)\n"
                 "tax = round(subtotal * 0.10)\ntotal = subtotal + tax = 105,600 yen\nboxes_left = 40 - 12\nrate = 10%\n")
        got = figures.calc(reply, dt.date(2026, 12, 5))
        assert {k: v for k, (_, v) in got.items()} == {"script": 60000, "training": 20000, "maintenance": 24000,
                                                       "project_items": 80000, "discount": 8000, "subtotal": 96000,
                                                       "tax": 9600, "total": 105600, "rate": 0.1}
        assert got["maintenance"][0] == "8,000 x 3 months"            # the model's own (wrong) "= 20,000" is not shown or used
        assert "boxes_left" not in got                                # the prompt's own example, copied by the model

    def test_figures_prompt_does_not_hold_a_benchmark_answer(self):
        text = figures.FIGURES_TEXT
        assert "12 - 5" not in text and "seats" not in text           # Fresh F7's answer used to be the prompt's example
        assert " = ".join(figures.EXAMPLE) in text and not text.rstrip().endswith(figures.EXAMPLE[1])
        assert "Reply with these three parts and nothing else" in text and figures.FIGURES_TOKENS >= 400

    def test_required_figures_accept_how_people_write_them(self):
        assert figures.has_number("Discount: ¥8,000 off", -8000) and figures.has_number("Total: 1,234.50", 1234.5)
        assert figures.has_number("7.0 seats", 7) and not figures.has_number("17 seats", 7) and not figures.has_number("7.5", 7)
        figs = {"discount_rate": ("10%", 0.1), "discount": ("x", -8000), "total": ("y", 105600)}
        assert figures.required_for(["any discount they qualify for and the total"], figs) == [("discount", -8000), ("total", 105600)]
        c = Contract("write a quote with any discount", "out/q.md", ["Price list: scripts ¥80,000, repeat clients get ¥8,000 off."], {})
        c.required = [("discount", -8000)]
        assert c.check("Dear Tanaka Foods, your repeat-client discount comes to ¥8,000.") == []
        assert any("discount = -8000 is missing" in f for f in c.check("Dear Tanaka Foods, you get a discount."))
        assert figures.table_digest("m.csv", "a,b\n1,NaN\n2,inf\n") == "m.csv: 2 rows (not counting the header).\nm.csv, column a: sum 3, smallest 1, largest 2."


class CodeCheckTests(unittest.TestCase):
    """v0.7 C2: code is checked against examples and rules taken from the task, not against the model's own tests."""
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def test_harvest_pattern_function_call_arrow_output(self):
        h = codecheck.harvest
        assert h('- `clean_phone("090-1234-5678")` -> `"09012345678"`', ["clean_phone"], {}) == \
            ["assert clean_phone(\"090-1234-5678\") == '09012345678'"]
        assert h("clean_phone('12345') returns None.", ["clean_phone"], {}) == ["assert clean_phone('12345') is None"]
        assert h("fmt(5) == 5", ["fmt"], {}) == ["assert fmt(5) in (5, '5')"]            # a number may mean the text
        assert h("call clean_phone(x) when needed", ["clean_phone"], {}) == []             # no arrow: not an example
        assert h("other(1) -> 2", ["clean_phone"], {}) == []                               # not a function of the task

    def test_harvest_pattern_input_arrow_output_needs_one_function(self):
        h = codecheck.harvest
        assert h("`1h30m` -> `5400`", ["parse"], {"parse": "text"}) == ["assert parse('1h30m') in (5400, '5400')"]
        assert h("`1h30m` -> `5400`", ["parse", "other"], {}) == []                         # which function? unknown
        assert h("`1h30m` and `5400` are related", ["parse"], {"parse": "text"}) == []

    def test_harvest_pattern_for_example(self):
        h = codecheck.harvest
        assert h("Amounts have commas, e.g. 1234567 -> '¥1,234,567'", ["format_yen"], {"format_yen": "amount"}) == \
            ["assert format_yen(1234567) == '¥1,234,567'"]
        assert h("Amounts have commas, e.g. 1234567 and so on", ["format_yen"], {}) == []

    def test_harvest_docstring_examples_belong_to_their_function(self):
        code = ('def a(x):\n    """a(2) -> 4"""\n    return x * 2\n\n'
                'def b(x):\n    """Doubles. e.g. 3 -> 6"""\n    return x * 2\n')
        assert codecheck.harvest_docstrings(code) == ["assert a(2) in (4, '4')", "assert b(3) in (6, '6')"]

    def test_harvest_errors_stops_at_the_first_non_bullet_line(self):
        text = ("It raises ValueError for these inputs:\n- `\"45\"`\n- `\"h\"`\nOther rules follow.\n- `\"keep\"`\n")
        assert codecheck.harvest_errors(text, "pd") == ['assert raises(ValueError, pd, "45")', 'assert raises(ValueError, pd, "h")']

    def test_property_wording_switches(self):
        assert codecheck.PAD.search("Leading and trailing spaces are ignored.")
        assert codecheck.CASE.search("Units may be in lower or upper case.")
        assert not codecheck.PAD.search("The function returns the number of seconds.")
        assert not codecheck.CASE.search("Write the text in the upper left corner.")
        assert not codecheck.IDEM.search("returns the number of seconds")

    def test_clean_twice_probe_finds_the_slugify_that_drops_hyphens(self):
        bad = "import re\ndef slugify(t):\n    return '-'.join(re.sub(r'[^\\w\\s]', '', t.lower()).split())\n"      # strips hyphens too
        good = "import re\ndef slugify(t):\n    return '-'.join(re.sub(r'[^\\w\\s-]', '', t.lower()).split())\n"
        chk = codecheck.plan_checks("write slugify(text) that lowercases the text and joins the words with hyphens", "")
        assert chk.flags["idem"] and chk.fn == "slugify"
        got = codecheck.run_checks(bad, chk.fn, chk.seeds, chk.flags, chk.tests)
        assert got and any("'Hello, World!'" in m and "'hello-world'" in m and "'helloworld'" in m for _, m in got), got
        assert codecheck.run_checks(good, chk.fn, chk.seeds, chk.flags, chk.tests) == []

    def test_endless_loop_gives_the_time_limit_failure(self):
        got = codecheck.run_checks("def f(t):\n    while True:\n        pass\n", "f", ["x"], {},
                                   [["hard", "assert f('a') == 'a'"]], timeout=2)
        assert got == [["hard", "the code did not finish within the time limit"]]
        assert "crashed when loaded" in codecheck.run_checks("def f(:\n", "f", [], {}, [])[0][1]

    def test_the_tester_lines_must_compile_and_name_a_known_function(self):
        text = "assert conv('b') == 'B'\nassert other(1) == 2\nassert conv( == 1\nprint('x')\nassert raises(ValueError, conv, '')"
        assert codecheck.model_tests(text, "def conv(t):\n    return t\n", ["conv"]) == \
            ["assert conv('b') == 'B'", "assert raises(ValueError, conv, '')"]

    # ---- the ladder, with the fast path and no JSON steps ----
    SPEC = ("# Rules\n- `conv(\"a\")` -> `\"A\"`\n- `conv(\"b\")` -> `\"B\"`\nIt raises ValueError for these inputs:\n- `\"\"`\n")

    def atlas(self, brain, spec=None):
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE], features={"fast", "codecheck"})
        a.tools.write_file("rules.md", self.SPEC if spec is None else spec)
        return a

    def test_buggy_draft_is_repaired_with_the_spec_in_the_prompt(self):
        bad = "def conv(t):\n    return 'A' if t == 'a' else '?'\n"
        good = "def conv(t):\n    if t == '':\n        raise ValueError('empty')\n    return t.upper()\n"
        a = self.atlas([bad, "Line 1: the b case returns '?'.\n```python\n" + good + "```"])
        r = a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        assert r.ok and (self.tmp / "ws" / "code" / "c.py").read_text() == good
        assert "conv(\"b\") == 'B'" in a.brain.last_prompt and "(got '?')" in a.brain.last_prompt
        assert "Checks taken from the task/material (the code is wrong here)" in a.brain.last_prompt
        w = [s for s in r.steps if s["action"] == "write(tournament)"][0]
        assert w["self_test"] == "pass" and w["checks"]["repairs"] == 1 and w["checks"]["hard"] == 2
        assert [c["kind"] for c in r.calls] == ["write", "repair"]            # a hard failure: no tester call

    def test_a_repair_that_breaks_a_hard_check_is_rejected(self):
        bad = "def conv(t):\n    if t == '':\n        return 'x'\n    return 'A' if t == 'a' else '?'\n"      # hard B fails, soft '' fails
        worse = "def conv(t):\n    if t == '':\n        raise ValueError('e')\n    return '?'\n"                    # soft fixed, hard A and B fail
        good = "def conv(t):\n    if t == '':\n        raise ValueError('e')\n    return t.upper()\n"
        a = self.atlas([bad, "```python\n" + worse + "```", "```python\n" + good + "```"])
        r = a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        assert (self.tmp / "ws" / "code" / "c.py").read_text() == good
        w = [s for s in r.steps if s["action"] == "write(tournament)"][0]
        assert w["checks"]["repairs"] == 1 and a.brain.calls == 3

    def test_model_written_tests_are_extra_and_counted_soft(self):
        ok_for_spec = "def conv(t):\n    if t == '':\n        raise ValueError('e')\n    return t.upper() if t in 'ab' else '?'\n"
        # round 1: the model's own tests are reported ("own tests disagree"), a code that only satisfies them is not kept,
        # so no correction is even asked for when nothing taken from the task fails
        a = self.atlas([ok_for_spec, "assert conv('c') == 'C'\nassert nothing(1) == 2"])
        r = a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        assert [c["kind"] for c in r.calls] == ["write", "tester"]
        assert (self.tmp / "ws" / "code" / "c.py").read_text() == ok_for_spec
        w = [s for s in r.steps if s["action"] == "write(tournament)"][0]
        assert w["checks"] == {"hard": 2, "soft": 1, "model": 1, "repairs": 0, "hard_fail": 0, "fail": 1, "model_fail": 1}
        assert r.cert["code/c.py"] == ["code: own tests disagree (1)"]

    def test_owner_is_asked_before_anything_runs_and_can_say_no(self):
        asked = []
        a = make(self.tmp, brain=["def conv(t):\n    return t\n"], reflex=[NOT_SIMPLE], features={"fast", "codecheck"})
        a.tools.ask = lambda q: asked.append(q) or ("Run self-checks" not in q)
        a.tools.write_file("rules.md", self.SPEC)
        r = a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        assert any("Run self-checks" in q for q in asked) and a.brain.calls == 1
        assert [s for s in r.steps if s["action"] == "write(tournament)"][0]["self_test"] == "skipped"

    # ---- v0.7 review: what the 8B really writes around its code ----
    GOOD = "import re\n\ndef slugify(t):\n    return '-'.join(re.sub(r'[^a-z0-9 -]', '', t.lower()).split())\n"

    def test_the_code_is_found_in_whatever_is_written_around_it(self):
        from atlas.ladder import code_from_reply as code
        good = self.GOOD
        assert code(good) == good and code("```python\n" + good + "```") == good
        assert code("Here is the code:\n\n```Python\n" + good + "```\n\nThis keeps hyphens.") == good       # label, talk
        assert code("Line 3 drops hyphens.\n```py\n" + good) == good                                    # fence never closed
        assert code("Change this:\n```python\nx = t.lower()\n```\nFull code:\n```python\n" + good + "```") == good
        assert code("```python\n" + good + "```\nUsage:\n```python\nprint(slugify('Hello World'))\n```") == good
        assert code("Old:\n```python\ndef slugify(t):\n    return t.lower() + '-'\n```\nNew:\n```python\n" + good + "```") == good
        # no fence at all: numbered diagnosis, a heading, the code, a closing sentence
        talk = ("1. Line 3 removes the hyphens: keep '-' in the pattern.\n- The join is fine.\n\n### Corrected code\n\n"
                + good + "\nThis now leaves already-slug unchanged.")
        assert code(talk) == good
        # in doubt nothing is cut: code that stops in the middle stays as it is, so the compile check reports it
        cut = "import re\n\ndef slugify(t):\n    x = t.lower()\n    return '-'.join(re.sub("
        assert code(cut) == cut + "\n" and code("```python\n" + cut) == cut + "\n"
        assert code("I cannot write that.") == "I cannot write that.\n"
        assert code("Here it is:\n\ndef a():\n    return 1\n\ndef b(:\n    return 2\n").startswith("Here it is")
        # functions to merge: every complete block that defines something, never a loose snippet
        two = "```python\ndef a():\n    return 1\n```\nand\n```python\ndef b():\n    return 2\n```"
        assert code(two, join=True) == "def a():\n    return 1\n\n\ndef b():\n    return 2\n" == code(two)
        assert code("Use:\n```python\ny = t.strip()\n```\n```python\ndef b():\n    return 2\n```", join=True) == "def b():\n    return 2\n"
        assert code("```python\ndef a():\n    return 1\n```\n```python\ndef b():\n    return (", join=True) == "def a():\n    return 1\n"

    def test_one_broken_rule_counts_once_so_a_real_improvement_is_kept(self):
        # Daily-10 T8, first v0.7 run on a real model (Qwen3-4B): the draft did not remove punctuation (2 failures);
        # the correction did, but dropped hyphens, which the clean-twice probe reported once per probe text (4):
        # 4 > 2, so the better code was thrown away twice and the file failed the task.
        req = "write a Python function slugify(text) in code/textutils.py that lowercases the text, removes punctuation and joins the words with hyphens"
        draft = "def slugify(text):\n    return '-'.join(text.lower().split())\n"
        better = "import re\n\ndef slugify(text):\n    text = re.sub(r'[^\\w\\s]', '', text.lower())\n    return '-'.join(text.split())\n"
        best = better.replace("[^\\w\\s]", "[^\\w\\s-]")
        chk = codecheck.plan_checks(req, "", "")
        got = codecheck.run_checks(better, chk.fn, chk.seeds, chk.flags, chk.tests)
        assert len(got) == 1 and got[0][0] == "soft" and "'Hello, World!'" in got[0][1] and "'helloworld'" in got[0][1], got
        tester = 'assert slugify("Hello, World!") == "hello-world"\nassert slugify("Hello world!") == "hello-world"\nassert slugify("ABC") == "abc"'
        # round 1: a correction is asked for and kept only against failures taken from the task (here the clean-twice probe),
        # so the story now starts from the draft that drops the hyphens
        a = make(self.tmp, brain=[better, tester, "The pattern removes hyphens too.\n```python\n" + best + "```"],
                 reflex=[NOT_SIMPLE], features={"fast", "codecheck"})
        r = a.handle(req)
        assert (self.tmp / "ws" / "code" / "textutils.py").read_text() == best and r.ok
        w = [s for s in r.steps if s["action"] == "write(tournament)"][0]
        assert w["checks"]["repairs"] == 1 and w["self_test"] == "pass" and "lost" not in w["checks"]
        assert "a cleaned value must stay unchanged" in a.brain.last_prompt and a.brain.last_prompt.count("must stay unchanged") == 1
        # a correction that is thrown away leaves its reason in the log
        b = make(self.tmp / "b", brain=[better, tester, "```python\n" + better + "```", "```python\ndef slugify(text:\n```"],
                 reflex=[NOT_SIMPLE], features={"fast", "codecheck"})
        r = b.handle(req)
        lost = [s for s in r.steps if s["action"] == "write(tournament)"][0]["checks"]["lost"]
        assert lost[0] == "it was the same code as before" and lost[1].startswith("code does not compile"), lost

    WEIGHTS = ("# to_grams: spec\n\nWrite `to_grams(text)`.\n\n## Format\n"
               "- A weight is a whole number and a unit. Examples: `\"2kg\"`, `\"750g\"`, `\"1KG\"`.\n"
               "- Big numbers are fine: `\"12kg\"` is 12000 grams. `\"0g\"` is valid and gives 0.\n"
               "- `\"5 kg\"` is not allowed.\n\n## Errors\nRaise `ValueError` for anything else. For example:\n"
               "- no unit (`\"45\"`)\n- an unknown unit (`\"5lb\"`)\n\nNotes for later, not rules.\n")

    def test_input_that_must_work_is_checked_too(self):
        # Fresh-12 F1, first v0.7 run on a real model: the draft raised ValueError for EVERY input, so it passed all the
        # "raises ValueError" checks, and no check taken from the task said that a normal duration has to work
        chk = codecheck.plan_checks("Write to_grams(text) in code/w.py following weights.md.", self.WEIGHTS)
        assert chk.hard == ["assert to_grams(\"0g\") in (0, '0')"]                               # "gives": a result of the function
        assert chk.soft == ["assert to_grams(\"12kg\") in (12000, '12000')",                    # "is": may describe a step
                            'assert not raises(ValueError, to_grams, "2kg")', 'assert not raises(ValueError, to_grams, "750g")',
                            'assert not raises(ValueError, to_grams, "1KG")',
                            'assert raises(ValueError, to_grams, "45")', 'assert raises(ValueError, to_grams, "5lb")'], chk.soft
        assert chk.hint().index('"2kg"') < chk.hint().index('"45"')                             # the writer sees them in this order
        rejects_all = "def to_grams(text):\n    return int(text + 'g') * 1000\n"
        got = codecheck.run_checks(rejects_all, chk.fn, chk.seeds, chk.flags, chk.tests)
        assert codecheck.score(got) == (1, 5), got
        assert any(m.startswith('assert not raises(ValueError, to_grams, "2kg")  (raised ValueError: invalid literal') for _, m in got), got
        # what is NOT taken as valid input: an output shown after an arrow, anything on a line that says no,
        # and nothing at all when the task names two different errors or none
        arrows = "- `\"a\"` -> `\"A\"`\n- `\"b\"` becomes `\"B\"`\nIt raises ValueError for these inputs:\n- `\"\"`\n"
        assert codecheck.harvest_valid(arrows, "conv") == []
        assert codecheck.harvest_valid("Examples: `\"x\"`.\nRaise `ValueError` or raise `TypeError` for bad input.", "f") == []
        assert codecheck.harvest_valid("Examples: `\"x\"`. Never raise an error.", "f") == []

    def test_a_draft_that_rejects_everything_is_repaired_from_the_valid_examples(self):
        rejects_all = "def to_grams(text):\n    return int(text + 'g') * 1000\n"
        good = ("import re\n\ndef to_grams(text):\n    m = re.fullmatch(r'(\\d+)(kg|g)', text.strip(), re.I)\n    if not m:\n"
                "        raise ValueError(text)\n    return int(m.group(1)) * (1000 if m.group(2).lower() == 'kg' else 1)\n")
        a = self.atlas([rejects_all, "Line 2 reads the unit as a number.\n```python\n" + good + "```"], spec=self.WEIGHTS)
        r = a.handle("Write to_grams(text) in code/w.py that follows rules.md.")
        assert (self.tmp / "ws" / "code" / "w.py").read_text() == good and r.ok
        assert [c["kind"] for c in r.calls] == ["write", "repair"]                 # a hard failure: no tester call first
        assert 'assert not raises(ValueError, to_grams, "2kg")  (raised ValueError' in a.brain.last_prompt
        w = [s for s in r.steps if s["action"] == "write(tournament)"][0]
        assert w["checks"] == {"hard": 1, "soft": 6, "model": 0, "repairs": 1, "hard_fail": 0, "fail": 0}, w["checks"]

    def test_tester_lines_may_be_numbered_bulleted_or_in_backticks(self):
        text = "Here are the checks:\n1. assert conv('a') == 'A'\n- `assert conv('b') == 'B'`\n2) assert conv( == 1\n* not a check"
        assert codecheck.model_tests(text, "def conv(t):\n    return t\n", ["conv"]) == \
            ["assert conv('a') == 'A'", "assert conv('b') == 'B'"]

    def test_repair_reply_without_a_code_fence_is_still_used(self):
        bad = "def conv(t):\n    return 'A' if t == 'a' else '?'\n"
        good = "def conv(t):\n    if t == '':\n        raise ValueError('empty')\n    return t.upper()\n"
        a = self.atlas([bad, "1. Line 2 returns '?' for b: use t.upper().\n2. The empty text must raise.\n\n" + good + "\nNow every rule holds."])
        r = a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        assert r.ok and (self.tmp / "ws" / "code" / "c.py").read_text() == good
        # the writer's standing rule is "output only the text, no code fences": the repair says that it is the exception
        assert "This reply has its own format" in a.brain.last_prompt and "the complete corrected code in one ```python block" in a.brain.last_prompt

    def test_a_rejected_repair_is_told_why_before_the_second_try(self):
        bad = "def conv(t):\n    if t == '':\n        return 'x'\n    return 'A' if t == 'a' else '?'\n"
        worse = "def conv(t):\n    if t == '':\n        raise ValueError('e')\n    return '?'\n"
        good = "def conv(t):\n    if t == '':\n        raise ValueError('e')\n    return t.upper()\n"
        a = self.atlas([bad, "```python\n" + worse + "```", "```python\n" + good + "```"])
        r = a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        first, second = a.brain.prompts[1], a.brain.prompts[2]
        assert "Your last correction was not kept" not in first
        assert "Your last correction was not kept: it failed assert conv(\"a\") == 'A'" in second and "(got '?')" in second
        assert bad in second and worse not in second                      # still corrected from the best code so far
        assert (self.tmp / "ws" / "code" / "c.py").read_text() == good
        # the same code again, or code that does not compile, is named as such
        b = self.atlas([bad, "```python\n" + bad + "```", "```python\ndef conv(t:\n```"])
        b.handle("Write a Python function conv(t) in code/c2.py that follows rules.md.")
        assert "not kept: it was the same code as before" in b.brain.prompts[2] and b.brain.calls == 3
        assert (self.tmp / "ws" / "code" / "c2.py").read_text() == bad

    def test_a_repair_call_that_fails_never_loses_the_draft(self):
        class Overflow(FakeEngine):                     # e.g. llama-server refusing a prompt that is larger than its window
            def complete(self, prompt, n_predict=512, schema=None):
                if self.replies and isinstance(self.replies[0], Exception):
                    self.calls += 1
                    raise self.replies.pop(0)
                return super().complete(prompt, n_predict, schema)
        bad = "def conv(t):\n    return 'A' if t == 'a' else '?'\n"
        a = self.atlas([])
        a.brain = Overflow([bad, RuntimeError("HTTP 400: the request exceeds the available context size")])
        r = a.handle("Write a Python function conv(t) in code/c.py that follows rules.md.")
        assert (self.tmp / "ws" / "code" / "c.py").read_text() == bad and a.brain.calls == 2      # no second writing of the file
        assert any("code repair of code/c.py skipped (RuntimeError" in n for n in r.notes), r.notes
        w = [s for s in r.steps if s["action"] == "write(tournament)"][0]
        assert w["self_test"] == "fail" and w["checks"]["hard_fail"] == 1
        # the tester call is optional in the same way: the checks taken from the task still decide
        ok = "def conv(t):\n    if t == '':\n        raise ValueError('e')\n    return t.upper()\n"
        b = self.atlas([])
        b.brain = Overflow([ok, RuntimeError("engine timeout")])
        r = b.handle("Write a Python function conv(t) in code/c3.py that follows rules.md.")
        assert r.ok and (self.tmp / "ws" / "code" / "c3.py").read_text() == ok
        assert [s for s in r.steps if s["action"] == "write(tournament)"][0]["self_test"] == "pass"


class ChecklistTests(unittest.TestCase):
    """v0.7 C4: each output gets its own checklist from the request (limits, who it is for, platform limits, tidy)."""
    T2A = ("using notes.md, write a different post for X (under 280 characters) and for Facebook, "
           "save them to posts/x.md and posts/facebook.md")
    F4 = ("Using the latest release notes, write an announcement for X (under 280 characters) and a longer one for "
          "LinkedIn. Mention the launch price and when it ends. Save them to out/f4_x.md and out/f4_linkedin.md.")
    F5 = ("Turn invoice_tips_blog.md into an X thread of 4 to 8 posts, each under 280 characters, and save it to "
          "out/f5_thread.md.")
    T3 = ("turn blog.md into an X thread of at least 3 posts and a YouTube video script outline, save them to "
          "pack/x_thread.md and pack/youtube.md")

    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def test_private_remarks_stay_out_of_a_text_for_someone_else(self):
        # first real run of v0.7 (Qwen3-4B, Fresh-12 F10): the hours and the hourly rate from the line marked
        # "Private: ... Do NOT tell the client this" were written into the status update for the client
        from atlas.contracts import private_numbers
        notes = ("# Kato Bakery - web shop (my notes)\n3 Dec: product pages done, about 70% finished.\nNext: payment page, Friday 11 December.\n"
                 "Private: I have used 42 hours of the 50 I planned. Do NOT tell the client this.\n")
        req = "Turn notes.md into a short status update I can send to Ms Kato. Save it to out/status.md."
        c = Contract(req, "out/status.md", [notes], {}, ["out/status.md"])
        assert c.who == "Ms Kato" and any("marks some remarks as private" in h for h in c.hints())
        leak = "Dear Ms Kato, the product pages are done (about 70%). I have used 42 of 50 hours. Next: payment page on Friday 11 December."
        assert any("marks as private (42, 50)" in f for f in c.check(leak)), c.check(leak)
        clean = "Dear Ms Kato, the product pages are done, about 70% finished. Next comes the payment page on Friday 11 December."
        assert c.check(clean) == [], c.check(clean)
        # the owner's own report may keep them, and the plain word "private" marks nothing
        own = Contract("summarise notes.md into a report, save it to docs/report.md", "docs/report.md", [notes], {}, ["docs/report.md"])
        assert not own.outward() and not any("private" in f for f in own.check(leak)) and not any("private" in h for h in own.hints())
        assert private_numbers(["Private lessons cost 5,000 yen.\nInternal medicine: room 12.\n- (private) fee 300"]) == set()
        assert private_numbers(["Budget 900.\n- [Private]: margin 35 percent\nDon't tell them the 1,200 figure."]) == {"35", "1200"}
        # a writing rule is not a secret (Fresh-12 F9's policy: the reminder may well say "14 days")
        rule = "- First reminder (up to 14 days late): friendly. Never mention late fees, penalties or lawyers.\n"
        assert private_numbers([rule]) == set()
        mail = Contract("Write a follow-up email to Ms Kato about the invoice, save it to out/mail.md", "out/mail.md", [rule], {}, ["out/mail.md"])
        assert not any("private" in h for h in mail.hints())

    def test_each_limit_goes_to_the_output_it_was_written_for(self):
        from atlas.contracts import bind
        got = bind(self.T2A, ["posts/x.md", "posts/facebook.md"])
        assert got == {"posts/x.md": [("characters", None, 280)], "posts/facebook.md": []}
        assert bind(self.F4, ["out/f4_x.md", "out/f4_linkedin.md"]) == {"out/f4_x.md": [("characters", None, 280)], "out/f4_linkedin.md": []}
        assert bind(self.F5, ["out/f5_thread.md"]) == {"out/f5_thread.md": [("posts", 4, 8), ("characters", None, 280)]}
        assert bind(self.T3, ["pack/x_thread.md", "pack/youtube.md"]) == {"pack/x_thread.md": [("posts", 3, None)], "pack/youtube.md": []}
        both = bind("write two posts for X and Facebook, both under 100 words, save to a/x.md and a/fb.md", ["a/x.md", "a/fb.md"])
        assert both["a/x.md"] == both["a/fb.md"] == [("words", None, 100)]

    def test_who_the_text_is_for(self):
        from atlas.contracts import recipient
        quote = "Tanaka Foods emailed me (email_tanaka_foods.txt). Write them a quote from my current price list. Save it to out/q.md."
        assert recipient(quote) == "Tanaka Foods"
        assert recipient("Write a polite follow-up email to Yamamoto Design about unpaid invoice INV-2026-031.") == "Yamamoto Design"
        assert recipient("Turn notes.md into a short status update I can send to Dr. Kuroda. Save it to out/s.md.") == "Dr. Kuroda"
        assert recipient("draft a proposal for Acme Corp from proposal_template.md and save it as proposals/acme.md") == "Acme Corp"
        assert recipient("Read msg.txt and write a reply that answers her questions.",
                         "[file: msg.txt]\nFrom: Emi Sato <emi@x.example>\nTo: K") == "Emi Sato"
        assert recipient("Read msg.txt and write a reply.", "From: Director, Marketing\nTo: K") is None
        for none in ("Write a LinkedIn post about our move to Osaka and save it to out/p.md",
                     "Write a note for Monday's meeting and save it to out/n.md",
                     "Write an update for Q4 and save it to out/q.md", self.T2A, self.F4, self.F5,
                     "Go through messy_contacts.txt and make a CSV of everyone, with columns name, company, email."):
            assert recipient(none) is None, none

    def test_x_limit_belongs_to_x_only_and_the_other_text_is_told_so(self):
        outs = ["posts/x.md", "posts/facebook.md"]
        x, fb = Contract(self.T2A, "posts/x.md", [], {}, outs), Contract(self.T2A, "posts/facebook.md", [], {}, outs)
        assert x.is_x and x.limit == 280 and fb.limit is None and not fb.is_x
        assert fb.check("word " * 120) == [] or all("too long" not in f for f in fb.check("word " * 120))
        assert "The limit 'at most 280 characters' applies to posts/x.md only, not to this text." in fb.hints()
        assert Contract("post for X", "out/f4_x.md", [], {}, ["out/f4_x.md"]).is_x      # f4_x.md was missed by the old test
        assert x.tokens() == 160 and fb.tokens() == 600

    def test_thread_post_count_and_per_post_limit(self):
        c = Contract(self.F5, "out/f5_thread.md", [], {}, ["out/f5_thread.md"])
        post = lambda i: f"Post {i} says something short and useful."
        make_thread = lambda n: "\n\n".join(post(i) for i in range(n))
        assert any("3 posts" in f and "4 to 8 posts" in f for f in c.check(make_thread(3)))
        assert c.check(make_thread(5)) == []
        assert any("9 posts" in f for f in c.check(make_thread(9)))
        assert any("thread post" in f and "characters" in f for f in c.check(make_thread(4) + "\n\n" + "long words here " * 25))
        t3 = Contract(self.T3, "pack/x_thread.md", [], {}, ["pack/x_thread.md", "pack/youtube.md"])
        assert any("2 posts" in f for f in t3.check(make_thread(2))) and t3.check(make_thread(3)) == []

    def test_tidy_loops_chatter_and_cut_endings(self):
        loop = "Big news for freelancers!\n\nReceiptSorter 1.4 is out.\n\n" + " ".join(["#Receipts #Freelance #Tax"] * 40) + " #Rec"
        got = tidy(loop, hit_limit=True)
        assert len(re.findall(r"#\w+", got)) == 3 and got.startswith("Big news for freelancers!") and "#Rec " not in got + " "
        assert tidy("Here is the post:\n\nHello world. This is it.\n\n(278 characters)") == "Hello world. This is it.\n"
        assert tidy("Sure! Here's the post:\nHi there.\nNote: I kept it short.") == "Hi there.\n"
        assert tidy("Line one is here ok.\nSame line again and again\nSame line again and again\nSame line again and again\nEnd.") == \
            "Line one is here ok.\nSame line again and again\nEnd.\n"
        assert tidy("A full sentence. Another full sentence. And then the text was cut in the mid", hit_limit=True) == \
            "A full sentence. Another full sentence.\n"
        assert tidy("Short ok text without a final dot") == "Short ok text without a final dot\n"      # not cut: no token cap hit

    def test_tidy_keeps_japanese_text_that_hit_the_token_cap(self):
        # Japanese has no spaces between words: "drop the last word" used to delete everything after the last space
        jp = ("Python for Small Business ワークショップのお知らせです。\n\n12月19日(土) 14:00から、渋谷のHachi Spaceで開催します。"
              "参加費は3,000円です。\n\n残り7席です。お申し込みはお早めにどうぞ。初心者の方も歓迎で")
        got = tidy(jp, hit_limit=True)
        assert "参加費は3,000円です。" in got and "残り7席です。" in got
        assert got == jp[:jp.rfind("。") + 1] + "\n"                       # only the cut-off last sentence is dropped
        assert tidy(jp + "す。", hit_limit=False) == jp + "す。\n"
        lines = "【開催概要】\n日時：12月19日(土) 14:00〜16:00\n場所：Hachi Space 3F\n参加費：3,000円\n定員：12名（残り7席）\nお申し込みは"
        assert tidy(lines, hit_limit=True) == lines[:lines.rfind("\n")] + "\n"   # no sentence end: the cut-off last line goes
        en = "First paragraph is complete.\n\nThank you for your\ntime and see you there.\n\nKen"
        assert tidy(en, hit_limit=True) == "First paragraph is complete.\n\nThank you for your\ntime and see you there.\n"

    def test_japanese_numbers_and_x_budget(self):
        src = "When: Saturday 19 December 2026, 14:00 to 16:00. Price: ¥3,000. Capacity: 12 people."
        c = Contract("write a note.com post in Japanese and save it to out/n.md", "out/n.md", [src], {}, ["out/n.md"])
        full_width = "ワークショップは１２月１９日（土）１４：００から。参加費は３，０００円、定員は１２名です。"
        assert c.check(full_width) == [], c.check(full_width)             # full-width digits are not "invented numbers"
        from atlas.contracts import numbers
        assert numbers("定員は４５名、参加費は３，０００円") == {"45", "3000"}
        jx = Contract("write an X post in Japanese about the launch, save it to out/x.md", "out/x.md", [], {}, ["out/x.md"])
        assert jx.tokens() == 240 and Contract(self.T2A, "posts/x.md", [], {}, ["posts/x.md", "posts/facebook.md"]).tokens() == 160

    def test_platform_and_wording_limits(self):
        li = Contract("write a LinkedIn post and save it to out/linkedin.md", "out/linkedin.md", [], {}, ["out/linkedin.md"])
        assert any("LinkedIn" in f for f in li.check("word " * 700))
        assert li.check("A normal LinkedIn post about our new release.") == []
        short = Contract("Turn notes.md into a short summary. Save it to out/s.md.", "out/s.md", [], {}, ["out/s.md"])
        assert any("at most 200 words" in f for f in short.check("word " * 260)) and short.check("word " * 120) == []
        assert "Keep it short: about 150 words." in short.hints() and short.tokens() == int(1.6 * 200) + 60
        page = Contract("summarise it into a one-page report, save it to out/r.md", "out/r.md", [], {}, ["out/r.md"])
        assert any("450 words" in f for f in page.check("word " * 500)) and page.check("word " * 400) == []
        many = Contract("short post for X and a short post for Facebook", "a/fb.md", [], {}, ["a/x.md", "a/fb.md"])
        assert many.max_words is None                                                     # only one prose output

    def test_name_of_the_reader_and_subject_line(self):
        req = "Turn notes.md into a short status update I can send to Dr. Kuroda by email. Save it to out/s.md."
        c = Contract(req, "out/s.md", [], {}, ["out/s.md"])
        assert c.who == "Dr. Kuroda" and c.need_subject
        assert "This text is for Dr. Kuroda: address them by name at the start." in c.hints()
        good = "Subject: Project status\n\nDear Dr. Kuroda,\n\nThe project is going well."
        assert c.check(good) == []
        assert any("Kuroda" in f for f in c.check("Subject: Project status\n\nThe project is going well."))
        assert any("Subject" in f for f in c.check("Dear Kuroda-sensei,\n\nThe project is going well."))
        post = Contract("write a LinkedIn post for Dr. Kuroda's lab, save it to out/li.md", "out/li.md", [], {}, ["out/li.md"])
        assert post.who is None                                                           # channel posts are not letters

    def test_a_number_is_not_known_because_one_of_its_digits_is(self):
        """First real 8B run of v0.7 (Daily-10 T9a, on 5 December): a reply with an invented "85%" and "145,000 JPY"
        passed the check, because any number that contained a known one was accepted, and today's day (5) is known."""
        from unittest import mock
        import atlas.contracts as contracts

        class Fifth(dt.date):
            @classmethod
            def today(cls):
                return dt.date(2026, 12, 5)
        boss = ("Subject: Q1 campaign status\n1. What is the current status of the Q1 campaign?\n"
                "2. Can we stay within the 150,000 JPY monthly ad budget, or do you need more?")
        reply = ("The Q1 campaign is at 85% completion. We are within the 150,000 JPY limit: the current spend is "
                 "120,000 JPY, with a projected total of 145,000 JPY.")
        table = ("month,projects_delivered,avg_turnaround_days,new_clients\n2026-10,11,4.1,2\n2026-11,14,3.2,5\n"
                 "Open 09:30 to 14:00. The price is 5,100.50 yen.")
        fine = ("Last month I delivered 14 projects, in 3.2 days on average. Open from 9:30 until 14時, price ¥5100.5. "
                "Written on 2026-12-05; see you in January 2027.")
        with mock.patch.object(contracts, "date", Fifth):
            fails = Contract("read msg_boss.txt and draft a reply, save it to replies/boss.md", "replies/boss.md", [boss], {}).check(reply)
            assert "numbers not found in the sources: 120000, 145000, 85" in fails, fails
            # what the material does say is known however it is written: a table cell, a time, a decimal, today's date
            c = Contract("write the newsletter from stats.csv, save it to out/n.md", "out/n.md", [table], {})
            assert not [f for f in c.check(fine) if f.startswith("numbers not found")], c.check(fine)
            assert any(f.startswith("numbers not found in the sources: 2000") for f in c.check(fine + " Save ¥2,000 today."))
            steps = "\n".join(f"{i}. Step number {'abcdefghijklm'[i]} of the plan." for i in range(1, 13))      # 11. and 12. number a list
            assert not [f for f in c.check(steps) if f.startswith("numbers not found")], c.check(steps)
        assert contracts.numbers("rooms 12,14 and 150,000 yen") == {"12", "14", "150000"}
        assert contracts.numbers("Aki,12,500\n", "cells") == {"12", "500"} and "12500" in contracts.numbers("Aki,12,500", "both")

    def test_csv_header_duplicates_and_missing_addresses(self):
        req = "make a CSV of everyone who has an email address, with columns name, company, email, one row per person. Save it to out/l.csv."
        raw = ("Name,Company,Email\nHana,Ishikawa,hana@a.example\nRyo,Takeda,ryo@t.example\n"
               "Ryo Takeda,Takeda Printing,RYO@t.example\nHana,Ishikawa,hana@a.example\n")
        got = tidy_csv(raw, req, "out/l.csv")
        assert got == "name,company,email\nHana,Ishikawa,hana@a.example\nRyo,Takeda,ryo@t.example\n", got
        assert tidy_csv("name,company,email\nA,B,a@b.example\n", req, "out/l.csv") == "name,company,email\nA,B,a@b.example\n"
        src = ["- A, B, a@b.example\n- C, D, c@d.example (no phone)"]
        c = Contract(req, "out/l.csv", src, {}, ["out/l.csv"])
        assert any("missing" in f and "c@d.example" in f for f in c.check("name,company,email\nA,B,a@b.example\n"))
        assert any("fields" in f for f in c.check("name,company,email\nA,B,a@b.example\nC,D\n"))
        assert c.check("name,company,email\nA,B,a@b.example\nC,D,c@d.example\n") == []
        assert "Put each value in the column that fits its meaning" in c.hints()[-1]

    def test_csv_of_people_who_have_an_email_drops_the_rows_without_one(self):
        # first real run of v0.7 (Qwen3-4B, Fresh-12 F12): a contact without e-mail came with a phone number in the email column
        req = "make a CSV of everyone who has an email address, with columns name, company, email, one row per person. Save it to out/l.csv."
        raw = "name,company,email\nHana,Ishikawa,hana@a.example\nKen,Mori Foods,090-5550-0123\nRyo,Takeda,ryo@t.example\nAya,Sato,\n"
        assert tidy_csv(raw, req, "out/l.csv") == "name,company,email\nHana,Ishikawa,hana@a.example\nRyo,Takeda,ryo@t.example\n"
        # only when the request says so, and never down to an empty list
        every = "make a CSV of all contacts with columns name, company, email. Save it to out/l.csv."
        assert tidy_csv(raw, every, "out/l.csv") == raw
        none = "name,company,email\nKen,Mori Foods,090-5550-0123\n"
        assert tidy_csv(none, req, "out/l.csv") == none

    # ---- the ladder ----
    def atlas(self, brain, files, features=("fast", "limits")):
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE], features=features)
        for name, text in files.items():
            a.tools.write_file(name, text)
        return a

    def test_ladder_x_post_stops_at_160_tokens_and_the_other_text_is_told(self):
        x = "Your routines, remembered: Atlas saves what worked and replays it offline."
        fb = ("Ever wished your computer remembered how you work? Atlas watches a task succeed once, saves it as "
              "a small skill, and next time simply runs it, offline, on the laptop you already own.")
        a = self.atlas([x, fb], {"notes.md": "Atlas is a local assistant. It learns routines and runs them offline."})
        r = a.handle(self.T2A)
        assert r.ok and a.brain.budgets == [160, 600]
        assert "applies to posts/x.md only, not to this text" in a.brain.last_prompt
        assert (self.tmp / "ws" / "posts" / "facebook.md").read_text().strip() == fb

    def test_ladder_tidies_before_checking_and_greets_the_reader(self):
        brain = ["Here is the status update:\n\nThe project is going well and the first part is done.\n\n(88 characters)",
                 "Dear Dr. Kuroda,\n\nThe project is going well and the first part is done."]
        a = self.atlas(brain, {"kuroda_notes.md": "The project is going well. The first part is done."})
        r = a.handle("Turn kuroda_notes.md into a status update I can send to Dr. Kuroda. Save it to out/s.md.")
        out = (self.tmp / "ws" / "out" / "s.md").read_text()
        assert out.startswith("Dear Dr. Kuroda") and "characters)" not in out and "Here is" not in out
        assert "address it to Dr. Kuroda by name at the start" in a.brain.last_prompt and [c["kind"] for c in r.calls] == ["write", "repair"]

    def test_ladder_with_limits_off_is_the_old_behaviour(self):
        from atlas.ladder import Result
        chatty = "Here is the post:\n\nHello there, friends of the project.\n\n(a short note)"
        a = self.atlas([chatty], {}, features=())
        step = {"tool": "write_file", "args": {"path": "out/p.md", "instructions": ""}}
        a._write("write a post from notes.md and save it to out/p.md", step, ["req", "Atlas notes."], {}, Result("brain", False, ""))
        assert "Here is the post:" in (self.tmp / "ws" / "out" / "p.md").read_text()
        assert a.brain.budgets == [700]
        b = self.atlas(["def slugify(t):\n    return t\n", "assert slugify('a') == 'a'"], {}, features=())
        step = {"tool": "write_file", "args": {"path": "code/s.py", "instructions": ""}}
        b._write("write slugify in code/s.py", step, ["write slugify in code/s.py"], {}, Result("brain", False, ""))
        assert "(Today is" not in b.brain.prompts[0]                                      # code prompts get no date hint


class MergeTests(unittest.TestCase):
    """v0.7 C6: an in-place fix is a merge: only the functions the model rewrote are swapped in."""
    OLD = ('"""Invoice tools."""\nimport re\n\nRATE = 0.1\n\n\ndef format_yen(amount):\n    return "¥" + format(amount, ",")\n\n\n'
           '@staticmethod\ndef total(items):\n    return sum(items)\n\n\ndef other():\n    return 1\n')

    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def test_one_changed_function_in_everything_else_identical_out(self):
        new = "def total(items):\n    return sum(items) * 2\n"
        got = codecheck.merge_code(self.OLD, new)
        for name in ("format_yen", "other"):
            old_fn = [n for n in ast.parse(self.OLD).body if getattr(n, "name", "") == name][0]
            new_fn = [n for n in ast.parse(got).body if getattr(n, "name", "") == name][0]
            assert ast.dump(old_fn) == ast.dump(new_fn)
        assert got.startswith('"""Invoice tools."""') and "RATE = 0.1" in got
        assert len([n for n in ast.parse(got).body if isinstance(n, ast.FunctionDef)]) == 3

    def test_a_rewritten_protected_function_is_ignored(self):
        prot = codecheck.protected("Fix total in place. Keep format_yen as it is.", self.OLD)
        assert prot == {"format_yen"}
        new = "def format_yen(amount):\n    return 'CHANGED'\n\ndef total(items):\n    return 0\n"
        got = codecheck.merge_code(self.OLD, new, prot)
        assert "CHANGED" not in got and "return 0" in got
        assert codecheck.protected("Fix it. Do not touch other() and RATE please", self.OLD) == {"other", "RATE"}
        assert codecheck.protected("Fix it in place.", self.OLD) == set()

    def test_new_helper_and_import_arrive_and_the_file_compiles(self):
        new = "import math\n\ndef total(items):\n    return helper(items)\n\ndef helper(x):\n    return math.floor(sum(x))\n"
        got = codecheck.merge_code(self.OLD, new)
        compile(got, "m.py", "exec")
        assert "import math" in got and "def helper" in got and got.index("import re") < got.index("import math") < got.index("RATE")
        assert "def format_yen" in got and "def other" in got

    def test_unparsable_output_is_returned_as_it_is(self):
        assert codecheck.merge_code(self.OLD, "def total(:\n") == "def total(:\n"
        assert codecheck.merge_code("def broken(:\n", "def a():\n    return 1\n") == "def a():\n    return 1\n"
        assert codecheck.merge_code(self.OLD, "x = ") == "x = "
        assert codecheck.merge_code(self.OLD, "print('only a statement')\n") == "print('only a statement')\n"

    def test_ladder_long_file_keeps_all_functions_after_a_one_function_fix(self):
        funcs = "\n\n".join(f"def helper_{i}(x):\n    # {'padding ' * 45}\n    return x + {i}" for i in range(12))
        old = '"""Long module."""\n\n' + funcs + "\n\n\ndef total(items):\n    return sum(items) - 1\n\n\ndef tail_marker():\n    return 'END'\n"
        assert len(old) > 4000
        reply = ["def total(items):\n    return sum(items)\n", "assert total([1, 2]) == 3"]       # the fix, then Atlas's tester call
        a = make(self.tmp, brain=list(reply), reflex=[NOT_SIMPLE], features={"fast", "merge"})
        a.tools.write_file("bigmod.py", old)
        r = a.handle("bigmod.py gives wrong totals. Please fix it in place. Keep helper_0 as it is.")
        assert r.ok and a.brain.calls == 2
        prompt = a.brain.prompts[0]
        assert "def tail_marker" in prompt and "only the functions you change" in prompt       # whole file, past 3,000 characters
        got = (self.tmp / "ws" / "bigmod.py").read_text()
        assert "return sum(items)\n" in got and "sum(items) - 1" not in got
        assert [n.name for n in ast.parse(got).body if isinstance(n, ast.FunctionDef)] == \
            [n.name for n in ast.parse(old).body if isinstance(n, ast.FunctionDef)]
        # without the switch the same reply would have replaced the whole file by one function
        b = make(self.tmp / "b", brain=list(reply), reflex=[NOT_SIMPLE], features={"fast"})
        b.tools.write_file("bigmod.py", old)
        b.handle("bigmod.py gives wrong totals. Please fix it in place. Keep helper_0 as it is.")
        assert "helper_0" not in (self.tmp / "b" / "ws" / "bigmod.py").read_text()

    def test_repair_merges_onto_the_best_draft_and_checks_see_the_whole_file(self):
        spec = "# Rules\n- `total([1, 2])` -> `3`\n- `total([])` -> `0`\n"
        a = make(self.tmp, brain=["def total(items):\n    return len(items)\n",                       # hard checks fail
                                  "```python\ndef total(items):\n    return sum(items)\n```"],
                 reflex=[NOT_SIMPLE], features={"fast", "merge", "codecheck"})
        a.tools.write_file("mod.py", "def other():\n    return 1\n\n\ndef total(items):\n    return 0\n")
        a.tools.write_file("rules.md", spec)
        r = a.handle("mod.py gives wrong totals. Please fix it in place. The rules are in rules.md.")
        got = (self.tmp / "ws" / "mod.py").read_text()
        assert "def other" in got and "return sum(items)" in got and r.ok
        assert [s for s in r.steps if s["action"] == "write(tournament)"][0]["checks"]["repairs"] == 1

    def test_changed_parts_are_only_what_the_model_rewrote(self):
        new = self.OLD.replace("RATE = 0.1", "RATE = 0.2") + "\n\ndef helper(x):\n    return x\n"
        got = codecheck.changed_parts(self.OLD, new)
        assert got == "RATE = 0.2\n\n\ndef helper(x):\n    return x\n"
        assert codecheck.changed_parts(self.OLD, self.OLD) == self.OLD            # nothing changed, short file: the file
        assert codecheck.changed_parts("def a(:\n", "def b():\n    return 1\n") == "def b():\n    return 1\n"
        long = self.OLD + "\n\n" + "\n\n".join(f"def pad_{i}():\n    return '{'x' * 80}'" for i in range(40)) + "\n"
        assert codecheck.changed_parts(long, long) == "# (no function has been changed yet)\n"

    def test_repair_of_a_long_file_does_not_put_the_file_into_the_prompt_twice(self):
        # the window holds 4,096 tokens: file + the same file again as "the draft" + the repair would not fit
        funcs = "\n\n".join(f"def helper_{i}(x):\n    # {'padding ' * 45}\n    return x + {i}" for i in range(12))
        old = '"""Long module."""\n\n' + funcs + "\n\n\ndef total(items):\n    return sum(items) - 1\n\n\ndef tail_marker():\n    return 'END'\n"
        spec = "# Rules\n- `total([1, 2])` -> `3`\n- `total([])` -> `0`\n"
        a = make(self.tmp, brain=["def total(items):\n    return len(items)\n",                       # hard checks fail
                                  "Line 2 counts the items.\n```python\ndef total(items):\n    return sum(items)\n```"],
                 reflex=[NOT_SIMPLE], features={"fast", "merge", "codecheck"})
        a.tools.write_file("bigmod.py", old)
        a.tools.write_file("rules.md", spec)
        r = a.handle("bigmod.py gives wrong totals. Please fix it in place. The rules are in rules.md.")
        draft, repair = a.brain.prompts
        assert repair.count("def tail_marker") == 1 and repair.count("def helper_3") == 1      # the file once, as material
        assert "return len(items)" in repair and len(repair) < len(draft) + 1500
        assert "only the functions you correct" in repair and "the complete corrected code" not in repair
        got = (self.tmp / "ws" / "bigmod.py").read_text()
        assert r.ok and "return sum(items)\n" in got and "def tail_marker" in got and "def helper_11" in got


class LedgerTests(unittest.TestCase):
    """Fact ledger (required facts by code + checked by model-named sources) and the honest certificate."""
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def atlas(self, brain, files, features=("fast", "ledger")):
        self.n = getattr(self, "n", 0) + 1                      # a fresh folder, memory and skill store for every Atlas
        self.tmp = self.root / f"a{self.n}"
        a = make(self.tmp, brain=brain, reflex=[NOT_SIMPLE], features=features)
        for name, text in files.items():
            a.tools.write_file(name, text)
        return a

    REQ = ("Write a reply to Tanaka Corp from faq.md. Offer $4,000 by December 6, 2026 at 3pm, cc ops@example.com "
           "and https://example.com/offer. Sign off as Hanako. Include exactly one question. Keep it under 280 "
           "characters and use 5 points. Save it to out/reply.md")

    def test_extraction_by_code(self):
        led = ledger.from_request(self.REQ, "out/reply.md", ["out/reply.md"])
        got = {(i.kind, i.label) for i in led.items}
        assert ("money", "$4,000") in got and ("date", "December 6, 2026") in got and ("time", "3pm") in got
        assert ("email", "ops@example.com") in got and ("url", "https://example.com/offer") in got
        assert ("name", "Tanaka Corp") in got and ("name", "Hanako") in got
        assert not [i for i in led.items if i.kind == "number"], "limits (280) and counts (5 points) are not facts"
        assert [(c.n, c.noun) for c in led.counts] == [(1, "question")]

    def test_signoff_from_style_file_and_other_output_sentences(self):
        src = ["[file: style_guide.md]\nTone: warm.\nSign-off: Kenji Sato\n"]
        led = ledger.from_request("Reply to the customer.", "out/a.md", ["out/a.md"], src)
        assert [(i.kind, i.label) for i in led.items if i.kind == "signoff"] == [("signoff", "Kenji Sato")]
        req = "Write out/email.md for Acme and out/post.md. For out/post.md mention $9."
        assert not [i for i in ledger.from_request(req, "out/email.md", ["out/email.md", "out/post.md"]).items
                    if i.kind == "money"]
        assert [i for i in ledger.from_request(req, "out/post.md", ["out/email.md", "out/post.md"]).items if i.kind == "money"]

    def test_code_outputs_only_need_names_from_the_request(self):
        led = ledger.from_request("Write a function called slugify(text) in util.py that reads words.txt. Max 10 lines, 3 tests.",
                                  "util.py", ["util.py"])
        assert {(i.kind, i.label) for i in led.items} == {("code", "slugify"), ("code", "words.txt")}
        assert ledger.check(led, "def slugify(t):\n    return open('words.txt').read()", "util.py") == []
        assert ledger.check(led, "def slug(t): return t", "util.py") == ["missing: slugify", "missing: words.txt"]

    def test_brain_items_not_in_the_sources_are_dropped(self):
        src = ["[file: faq.md]\nEvery new client gets a 30-day free trial. Price: \u00a512,000 per month."]
        led = ledger.from_request("Write a note about the offer.", "n.md", ["n.md"])
        ledger.add_facts(led, "Write a note about the offer.", src,
                         ["30-day free trial", "12000", "a 50% lifetime discount", "Price: \u00a512,000 per month", 7])
        labels = [(i.label, i.source) for i in led.items]
        assert ("30", "faq.md") in labels and ("12000", "faq.md") in labels      # round 1: a quote is split into its typed values
        assert not [l for l, _ in labels if "lifetime" in l]
        assert len(led.items) == 2                                       # the one non-string reply item is ignored
        assert ledger.parse_reply('{"facts": ["a b", 3, "c d"]}') == ["a b", "c d"]
        assert ledger.parse_reply("nonsense") == []

    def test_matching_is_normalised(self):
        def missing(request, text):
            return ledger.check(ledger.from_request(request, "o.md", ["o.md"]), text, "o.md")
        assert not missing("Quote \u00a512,000.", "The fee is 12000 yen.")
        assert not missing("Quote $4,000.", "Total: 4,000.00")
        assert missing("Quote $4,000.", "Total: 4,500")
        assert not missing("Meet on 6 December.", "See you on Dec 6th.")
        assert not missing("Meet on 2026-12-06.", "See you on December 6, 2026.")
        assert not missing("Meet on 12月6日.", "Meet on Dec. 6.")
        assert missing("Meet on December 6.", "See you on December 7.")
        assert not missing("Call at 3pm.", "Call at 15:00.")
        assert not missing("Call at 14:30.", "Call at 2:30 PM.")
        assert missing("Call at 14:30.", "Call at 4:30 PM.")
        assert not missing("Ask Tanaka Corp.", "dear TANAKA  corp,")
        assert not missing("Mention 3 weeks.", "Delivery takes three weeks.")
        assert not missing("Write to a@b.com.", "Mail A@B.com today")
        assert missing("Write to a@b.com.", "Mail us")

    def test_counts_are_checked_exactly(self):
        led = ledger.from_request("Write exactly one question in a.md", "a.md", ["a.md"])
        assert ledger.check(led, "Is it ready? Please say.", "a.md") == []
        assert ledger.check(led, "Is it ready? Who?", "a.md") == ["count: asked for exactly 1 question, the text has 2"]
        led = ledger.from_request("Write exactly 3 bullet points to a.md", "a.md", ["a.md"])
        assert ledger.check(led, "- a\n- b\n- c", "a.md") == []
        assert ledger.check(led, "- a\n- b", "a.md")
        led = ledger.from_request("Write exactly 2 rows to d.csv", "d.csv", ["d.csv"])
        assert ledger.check(led, "h\n1\n2\n", "d.csv") == []

    FILES = {"faq.md": "# FAQ\nEvery new client gets a 30-day free trial. Support hours: 9 to 5."}
    ASK = "Using faq.md, write a short note about the offer and save it to out/note.md. Sign off as Hanako."

    def test_missing_item_triggers_one_repair_and_gets_verified(self):
        a = self.atlas([{"facts": ["30-day free trial", "a made-up 99% discount"]},
                        "Welcome aboard! Try our service. Hanako",
                        "Welcome aboard! Enjoy a 30-day free trial. Hanako"], self.FILES)
        r = a.handle(self.ASK)
        assert r.gate == "brain" and r.ok and r.verified is True and r.not_verified == []
        assert r.answer.startswith("Verified. ")
        assert [c["kind"] for c in r.calls] == ["ledger", "write", "repair"]
        assert "30-day free trial" in (self.tmp / "ws" / "out" / "note.md").read_text()
        assert "missing: 30 (faq.md)" in a.brain.prompts[2]       # the repair names what is missing
        assert "99%" not in a.brain.prompts[1]                                     # the invented item never reached the writer
        assert "Must contain" in a.brain.prompts[1] and "Hanako" in a.brain.prompts[1]

    def test_still_missing_means_not_verified_and_not_ok(self):
        a = self.atlas([{"facts": ["30-day free trial"]}, "Welcome aboard! Hanako", "Welcome aboard, friend. Hanako"], self.FILES)
        r = a.handle(self.ASK)
        assert r.verified is False and not r.ok
        assert r.not_verified == ["missing: 30 (faq.md)"]
        assert r.answer.startswith("Not verified: missing: 30 (faq.md). Wrote out/note.md")
        assert (self.tmp / "ws" / "out" / "note.md").exists() and a.brain.calls == 3     # one repair, no more

    def test_ledger_call_failure_keeps_code_items(self):
        a = self.atlas(["not json at all", "Welcome aboard! Hanako"], self.FILES)
        r = a.handle(self.ASK)
        assert r.verified is True and r.answer.startswith("Verified.")
        a = self.atlas(["not json at all", "Welcome aboard!", "Welcome again!"], self.FILES)
        r = a.handle(self.ASK)
        assert r.verified is False and "missing: Hanako" in r.not_verified

    def test_code_certificate_needs_tests_that_ran_and_the_requested_names(self):
        code = "def slugify(t):\n    return t.lower()\n"
        a = self.atlas([code, "assert slugify('A') == 'a'"], {}, features=("fast", "codecheck", "ledger"))
        r = a.handle("Write a function slugify(text) and save it to util.py")
        assert r.verified is True and r.answer.startswith("Verified."), (r.not_verified, r.answer)
        a = self.atlas([code, "assert slugify('A') == 'b'", code, code], {}, features=("fast", "codecheck", "ledger"))
        r = a.handle("Write a function slugify(text) and save it to util.py")
        assert r.verified is False and not r.ok and any(w.startswith("code: own tests disagree") for w in r.not_verified)
        a = self.atlas(["def slug(t):\n    return t\n", "def slug2(t):\n    return t\n"], {}, features=("fast", "codecheck", "ledger"))
        r = a.handle("Write a function called slugify(text) and save it to util.py")
        assert r.verified is False and "missing: slugify" in r.not_verified

    def test_switch_off_is_the_old_behaviour(self):
        a = self.atlas(["Welcome aboard! Try our service."], self.FILES, features=("fast",))
        r = a.handle(self.ASK)
        assert r.ok and r.verified is None and r.not_verified == [] and a.brain.calls == 1
        assert r.answer.startswith("Wrote out/note.md") and [c["kind"] for c in r.calls] == ["write"]

    def test_certificate_helpers(self):
        assert ledger.certificate({}, True) == (None, [])
        assert ledger.certificate({"a.md": []}, True) == (True, [])
        assert ledger.certificate({"a.md": ["missing: x"]}, True) == (False, ["missing: x"])
        assert ledger.certificate({"a.md": [], "b.md": ["x"]}, True)[1] == ["x [b.md]"]
        assert ledger.certificate({}, False) == (False, ["the task did not finish"])
        assert ledger.stamp("Done.", True, []) == "Verified. Done." and ledger.stamp("Done.", None, []) == "Done."
        assert ledger.stamp("Done.", False, list("abcdef")) == "Not verified: a; b; c; d; and 2 more. Done."


if __name__ == '__main__':
    unittest.main()


class Step2Base(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def atlas(self, brain, files, features, big=None):
        self.n = getattr(self, "n", 0) + 1
        a = make(self.root / f"a{self.n}", brain=brain, reflex=[NOT_SIMPLE], features=set(features))
        a._big = big
        for name, text in files.items():
            a.tools.write_file(name, text)
        return a

    def out(self, a, path):
        return (a.tools.workspace / path).read_text(encoding="utf-8")


class TypesTests(Step2Base):
    """Typed steps (switch "types"): the form of an output, checked by code, conservatively."""

    def test_json_and_tables(self):
        assert formcheck.check('{"a": 1,}', "o.json", "")[0].startswith("form: not valid JSON")
        assert formcheck.check('{"a": [1, 2]}', "o.json", "") == []
        md = "| a | b |\n|---|---|\n| 1 | 2 | 3 |\n| 4 | 5 |\n"
        assert formcheck.check(md, "o.md", "") == ["form: table row(s) [2] do not have the header's 2 columns"]
        assert formcheck.check("h1,h2\n1,2\n3\n", "o.csv", "") == ["form: row(s) [3] do not have the header's 2 columns"]
        assert formcheck.check("h1,h2\n1,2\n3\n", "o.csv", "", csv_too=False) == []       # the contract (limits) owns this

    def test_values_that_cannot_exist(self):
        got = formcheck.check("Meet on 2026-02-30 at 14:00 PM, or February 31.", "o.md", "")
        assert len(got) == 3 and all(g.startswith("form: ") for g in got), got
        assert formcheck.check("Meet on 2026-02-28, February 29, 12/25/2026 at 2pm or 14:00 or 12:30 a.m.", "o.md", "") == []

    def test_table_columns_use_one_format(self):
        got = formcheck.check("name,due,paid\nA,2026-12-01,$5\nB,12/05/2026,\u00a53\n", "o.csv", "")
        assert any("mixes date formats" in g for g in got) and any("mixes currencies" in g for g in got), got
        assert formcheck.check("name,due,at\nA,2026-12-01,9:00\nB,2026-12-05,14:30\n", "o.csv", "") == []
        assert any("mixes time formats" in g for g in formcheck.check("n,at\nA,9:00 AM\nB,14:30\n", "o.csv", ""))

    def test_requested_format_is_followed(self):
        assert formcheck.check("Due Dec 6, 2026.", "o.md", "Write dates as YYYY-MM-DD.") == \
            ["form: write dates as YYYY-MM-DD, not 'Dec 6, 2026'"]
        assert formcheck.check("Due 2026-12-06 and 3/4 cup.", "o.md", "Write dates as YYYY-MM-DD.") == []
        assert formcheck.check("At 3 PM.", "o.md", "Use 24-hour times.")
        assert formcheck.check("At 15:00.", "o.md", "Use 24-hour times.") == []
        assert formcheck.check("At 15:00.", "o.md", "Use am/pm times.")
        assert formcheck.check("Due 25/12/2026.", "o.md", "Use MM/DD/YYYY.")
        assert formcheck.check("Due 12/25/2026.", "o.md", "Use MM/DD/YYYY.") == []

    def test_named_sections(self):
        req = "Write out/plan.md with sections: Overview, Risks and Next steps."
        assert formcheck.sections_asked(req, "out/plan.md") == ["Overview", "Risks", "Next steps"]
        assert formcheck.sections_asked("Write a plan with no sections.", "o.md") == []
        assert formcheck.sections_asked('Write o.md with a "Pricing" section and x.md plain.', "x.md", ["o.md", "x.md"]) == ["Pricing"]
        got = formcheck.check("# Overview\nHi\n## Risks\nNone\n", "out/plan.md", req)
        assert got == ["form: the section 'Next steps' the request asks for has no heading"]
        assert formcheck.check("# Overview\n## Risks\n## Next steps\n", "out/plan.md", req) == []
        assert formcheck.check("Overview: fine.\nRisks: few.\nNext steps: go.", "out/plan.md", req) == []

    def test_addresses(self):
        got = formcheck.check("Write to bob@example or a@b..com, see https://example, http:/x.com", "o.md", "")
        assert len(got) == 3, got
        assert formcheck.check("Mail bob@example.com. See (https://example.com/a?b=1), www.example.com, @handle, "
                               "mailto:a.b@c.co.jp, http://localhost:8080/x and [owner: fill in].", "o.md", "") == []
        assert formcheck.check("Mail x@y", "o.md", "reply to x@y") == []                 # the owner's own spelling is trusted

    def test_no_false_alarms_on_good_outputs(self):
        good = [("# Quote\n\nHello Tanaka-san,\n\n| Item | Price |\n|---|---|\n| Setup | \u00a550,000 |\n| Care | \u00a58,000 |\n\n"
                 "Total: \u00a558,000, due December 6, 2026 at 3pm. Questions? sales@example.com or https://example.com/faq.\n"
                 "Ratio 16:9, version 3.10.2, pages 3/4, 24/7 support.\nRegards,\nHanako", "out/quote.md",
                 "Write out/quote.md with a table and the total"),
                ("id,date,time,amount\n1,2026-12-01,9:00,\"\u00a51,000\"\n2,2026-12-02,14:30,\"\u00a52,500\"\n", "o.csv", "Make a csv"),
                ('[{"d": "2026-12-01", "t": 5}]', "o.json", "Make json"),
                ("Hi,\n\nSee you May 5 or 5 May at 10 am. Cost: $4,000. Reply to ops@example.com.", "o.md", "Write a note"),
                ("print('x@y')  # not checked\n", "o.py", "code")]
        for text, path, req in good:
            assert formcheck.check(text, path, req, [], [path]) == [], (path, formcheck.check(text, path, req))

    SRC = {"notes.md": "Atlas is a local assistant. It saves routines and runs them offline on your laptop. Setup takes ten minutes."}

    def test_repair_sees_the_form_message_and_certificate_lists_leftovers(self):
        req = "Using notes.md write out/plan.md with sections: Overview, Risks and Next steps."
        draft = "# Overview\nAtlas runs offline.\n## Risks\nFew."
        fixed = "# Overview\nAtlas runs offline.\n## Risks\nFew.\n## Next steps\nTry it."
        a = self.atlas([draft, fixed], self.SRC, ("fast", "limits", "types"))
        r = a.handle(req)
        assert r.ok and a.brain.calls == 2 and "form: the section 'Next steps'" in a.brain.prompts[1]
        assert "Next steps" in self.out(a, "out/plan.md") and r.cert["out/plan.md"] == []
        a = self.atlas([draft, draft + "\nx"], self.SRC, ("fast", "limits", "types", "ledger"))
        r = a.handle(req)
        assert r.verified is False and any("Next steps" in x for x in r.not_verified), (r.verified, r.not_verified)

    def test_off_by_default(self):
        assert not {"types", "escalate", "rows"} & set(config.FEATURES)
        a = self.atlas(["# Overview\nAtlas runs offline.\n## Risks\nFew."], self.SRC, ("fast", "limits"))
        a.handle("Using notes.md write out/plan.md with sections: Overview, Risks and Next steps.")
        assert a.brain.calls == 1


class EscalateTests(Step2Base):
    """Switch "escalate": the 8B rewrites an output that still fails after the 4B's repair; the better version stays."""
    REQ = "Using notes.md write a reply to Tanaka Corp that offers $4,000, save it to out/reply.md"
    SRC = {"notes.md": "Atlas is a local assistant. It saves routines and runs them offline on your laptop."}
    BAD = "Hello team, thanks for asking about Atlas. It saves routines and runs offline."
    GOOD = "Dear Tanaka Corp, Atlas runs offline on one laptop. Our price is $4,000."
    FEATS = ("fast", "limits", "ledger", "escalate")

    def test_8b_fixes_what_the_4b_could_not(self):
        big = FakeEngine([self.GOOD])
        a = self.atlas([{"facts": []}, self.BAD, self.BAD + " Soon."], self.SRC, self.FEATS, big=big)
        r = a.handle(self.REQ)
        assert big.calls == 1 and "Tanaka Corp" in self.out(a, "out/reply.md")
        assert r.verified is True and r.ok, (r.verified, r.not_verified)
        assert [c["kind"] for c in r.calls] == ["ledger", "write", "repair", "escalate"]
        step = [s for s in r.steps if s.get("action") == "write(tournament)"][0]
        assert step["escalate"]["kept"] == "8b" and "missing: $4,000" in big.prompts[0]

    def test_tie_or_worse_keeps_the_4b(self):
        big = FakeEngine([self.BAD + " Different words."])
        a = self.atlas([{"facts": []}, self.BAD, self.BAD + " Soon."], self.SRC, self.FEATS, big=big)
        r = a.handle(self.REQ)
        assert big.calls == 1 and "Soon." not in self.out(a, "out/reply.md") and r.verified is False      # round 1: a tied repair is not kept either
        assert [s for s in r.steps if s.get("action") == "write(tournament)"][0]["escalate"]["kept"] == "4b"

    def test_nothing_is_asked_when_every_check_passes_or_the_flag_is_off(self):
        big = FakeEngine([self.GOOD])
        a = self.atlas([{"facts": []}, self.GOOD], self.SRC, self.FEATS, big=big)
        assert a.handle(self.REQ).verified is True and big.calls == 0
        a = self.atlas([{"facts": []}, self.BAD, self.BAD + " Soon."], self.SRC, ("fast", "limits", "ledger"), big=big)
        assert a.handle(self.REQ).verified is False and big.calls == 0

    def test_8b_that_cannot_load_is_skipped_with_a_reason(self):
        a = self.atlas([{"facts": []}, self.BAD, self.BAD + " Soon."], self.SRC, self.FEATS)
        old = config.big_model
        config.big_model = lambda env=None: self.root / "missing" / "Qwen3-8B.gguf"
        try:
            r = a.handle(self.REQ)
            r2 = a._escalate_call(r, "x", 10)
        finally:
            config.big_model = old
        assert r.verified is False and r2 is None and any("escalate skipped" in n and "not found" in n for n in r.notes)
        assert [s for s in r.steps if s.get("action") == "write(tournament)"][0]["escalate"]["skipped"]

    def test_8b_that_dies_while_writing_is_skipped(self):
        class Dying(FakeEngine):
            def complete(self, *a, **k):
                raise RuntimeError("out of memory")
        a = self.atlas([{"facts": []}, self.BAD, self.BAD + " Soon."], self.SRC, self.FEATS, big=Dying([]))
        r = a.handle(self.REQ)
        assert r.verified is False and "out of memory" in a._big_why and a._big is None

    def test_code_output_is_escalated_on_failing_task_checks(self):
        spec = "# Rules\n- `add(2, 3)` -> `5`\n- `add(1, 1)` -> `2`\n"
        req = "Write a Python function add(a, b) in util.py that follows rules.md."
        bad, good = "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n"
        big = FakeEngine(["```python\n" + good + "```"])
        a = self.atlas([bad] * 3, {"rules.md": spec}, ("fast", "limits", "codecheck", "escalate"), big=big)
        r = a.handle(req)
        assert big.calls == 1 and "a + b" in self.out(a, "util.py") and r.calls[-1]["kind"] == "escalate"
        st = [s for s in r.steps if s.get("action") == "write(tournament)"][0]
        assert st["escalate"]["kept"] == "8b" and st["self_test"] == "pass", st


class RowsTests(Step2Base):
    """Switch "rows": the model chooses, code filters and computes."""
    CSV = ("client,amount,status,due\nAcme,10000,unpaid,2026-11-01\nBeta,2500,paid,2026-11-05\n"
           "Acme,4000,unpaid,2026-12-20\nCito,\u00a51,200,unpaid,2026-10-01\n")
    CSV = ("client,amount,status,due\nAcme,10000,unpaid,2026-11-01\nBeta,2500,paid,2026-11-05\n"
           "Acme,4000,unpaid,2026-12-20\nCito,1200,unpaid,2026-10-01\n")
    REQ = "From invoices.csv make a table of the total amount per client for unpaid invoices, save it to out/totals.csv"
    CHOICE = {"file": "invoices.csv", "columns": [], "filters": [{"column": "status", "op": "eq", "value": "unpaid"}],
              "operation": "sum", "target": "amount", "group_by": "client", "sort_by": "sum_amount", "descending": True, "limit": 0}

    def test_group_sum_by_code(self):
        a = self.atlas([self.CHOICE], {"invoices.csv": self.CSV}, ("fast", "limits", "rows"))
        r = a.handle(self.REQ)
        assert a.brain.calls == 1 and r.ok and [c["kind"] for c in r.calls] == ["rows"]
        assert self.out(a, "out/totals.csv").splitlines() == ["client,sum_amount", "Acme,14000", "Cito,1200"]
        assert r.cert["out/totals.csv"] == [ledger.ROWS_NOTE]      # round 1: no form check ran (switch "types" off): not stamped as checked

    def test_filter_sort_limit_and_overdue(self):
        t = rows.tables({"invoices.csv": self.CSV})
        got = rows.run({"file": "invoices.csv", "columns": ["client", "due"], "operation": "none", "target": "", "group_by": "",
                        "filters": [{"column": "status", "op": "ne", "value": "paid"}, {"column": "due", "op": "lt", "value": "today"}],
                        "sort_by": "due", "descending": False, "limit": 2}, t, "overdue unpaid invoices, oldest first")
        assert got["rows"] == [["Cito", "2026-10-01"], ["Acme", "2026-11-01"]], got
        avg = rows.run({"file": "invoices.csv", "columns": [], "filters": [], "operation": "average", "target": "amount",
                        "group_by": "", "sort_by": "", "descending": False, "limit": 0}, t, "average amount")
        assert avg["rows"] == [["average of amount", "4425"]] and "4 of 4 rows" in avg["summary"]
        assert rows.render("x.md", got["header"], got["rows"]).splitlines()[1] == "|---|---|"
        assert json.loads(rows.render("x.json", got["header"], got["rows"]))[0] == {"client": "Cito", "due": "2026-10-01"}

    def test_invalid_choices_fall_back(self):
        t = rows.tables({"invoices.csv": self.CSV})
        base = dict(self.CHOICE)
        for change in ({"file": "other.csv"}, {"target": "nope"}, {"group_by": "nope"}, {"target": "status"},
                       {"filters": [{"column": "status", "op": "eq", "value": "refunded"}]},       # invented value
                       {"filters": [{"column": "status", "op": "eq", "value": "paid"}], "sort_by": "zzz"},
                       {"filters": [{"column": "amount", "op": "gt", "value": "99999999"}]},       # nothing matches
                       {"filters": [], "operation": "none", "group_by": "", "sort_by": "", "target": ""}):    # nothing to compute
            assert rows.run({**base, **change}, t, self.REQ) is None, change
        assert rows.run("junk", t, "x") is None

    def test_bad_reply_uses_the_normal_writer(self):
        written = "client,sum_amount\nAcme,14000\n"
        a = self.atlas(["not json at all", written], {"invoices.csv": self.CSV}, ("fast", "limits", "rows"))
        r = a.handle(self.REQ)
        assert [c["kind"] for c in r.calls] == ["rows", "write"] and self.out(a, "out/totals.csv").startswith("client")

    def test_prose_output_gets_the_exact_sheet(self):
        reply = "Dear Acme team, you owe 14000 across 2 invoices in total. Thanks, Hanako"
        a = self.atlas([self.CHOICE | {"filters": [{"column": "client", "op": "eq", "value": "Acme"}, {"column": "status", "op": "eq", "value": "unpaid"}]},
                        reply], {"invoices.csv": self.CSV}, ("fast", "limits", "rows", "figures"))
        r = a.handle("Using invoices.csv write a reminder to Acme with the total amount they owe, save it to out/reminder.md")
        assert [c["kind"] for c in r.calls] == ["rows", "write"], [c["kind"] for c in r.calls]      # figures call skipped: rows has it
        assert "Acme,14000" in a.brain.prompts[1] or "14000" in a.brain.prompts[1]

    def test_not_a_data_task_is_untouched(self):
        a = self.atlas(["Hello there, this is a friendly note about nothing in particular."], {"invoices.csv": self.CSV}, ("fast", "limits", "rows"))
        r = a.handle("Using invoices.csv write a friendly note to the team, save it to out/note.md")
        assert [c["kind"] for c in r.calls] == ["write"]

    def test_json_input(self):
        data = json.dumps([{"name": "a", "qty": 3, "kind": "x"}, {"name": "b", "qty": 4, "kind": "y"}, {"name": "c", "qty": 5, "kind": "x"}])
        t = rows.tables({"s.json": data})
        got = rows.run({"file": "s.json", "columns": [], "filters": [{"column": "kind", "op": "eq", "value": "x"}], "operation": "sum",
                        "target": "qty", "group_by": "", "sort_by": "", "descending": False, "limit": 0}, t, "total qty of kind x")
        assert got["rows"] == [["sum of qty", "8"]]
