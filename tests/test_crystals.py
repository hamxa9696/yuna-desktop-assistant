"""Crystals v1 (design/CRYSTALS-V1.md).

    python -m unittest -v tests.test_crystals        the tests
    python -m tests.test_crystals report             what tonight's logged tasks would do (no AI engine is used)
"""
import ast
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

from atlas.crystals import Crystal, CrystalStore, export_script, make_crystal, replay
from atlas.tools import ToolError, Tools

ROOT = Path(__file__).resolve().parent.parent
T5A = "draft a proposal for Acme Corp from proposal_template.md for AI automation at $4,000 and save it as proposals/acme.md"
T5B = "draft a proposal for Sakura Trading from proposal_template.md for content marketing at $2,500 and save it as proposals/sakura.md"
T2A = ("using notes.md, write a different post for X (under 280 characters) and for Facebook, "
       "save them to posts/x.md and posts/facebook.md")
X_POST = "Your routines, remembered: Atlas saves what worked and replays it offline, on your own laptop."
FB_POST = ("Ever wished your computer remembered how you work? Atlas watches a task succeed once, saves it as a "
           "small skill, and next time simply runs it.")


def step(tool, **args):
    return {"tool": tool, "args": args}


def t5a_trace():
    """What the 4B model did tonight: a first, incomplete fill, then the complete one."""
    return [step("fill_template", template="proposal_template.md", output="proposals/acme.md", values="price=$4,000"),
            step("fill_template", template="proposal_template.md", output="proposals/acme.md",
                 values="client=Acme Corp, date=2026-12-05, price=$4,000, service=AI automation")]


def t2a_trace():
    return [step("read_file", path="notes.md"), step("write_file", path="posts/x.md", content=X_POST),
            step("write_file", path="posts/facebook.md", content=FB_POST)]


class Base(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._d.name)
        self.asked = []
        self.tools = Tools(self.tmp / "ws", ask=lambda q: self.asked.append(q) or True, open_browser=False)

    def tearDown(self):
        self._d.cleanup()


class NamedValues(Base):
    def test_several_values_are_read_by_name(self):
        c, why = make_crystal(T5A, t5a_trace(), today="2026-12-05")
        assert c, why
        assert c.kind == "full" and c.pattern() == "draft a proposal for {p0} from {p1} for {p2} at {p3} and save it as {p4}"
        assert len(c.steps) == 1, "the first fill, overwritten by the second, is not kept"
        assert c.steps[0]["args"]["values"] == {"kv": {"client": "{p0}", "date": "{today}", "price": "{p3}", "service": "{p2}"}}
        assert c.tests == ["reproduce", "round-trip", "no-leak", "no-stored-text"]
        got = c.render(c.match(T5B + "."), today="2026-12-07")
        assert got == [step("fill_template", template="proposal_template.md", output="proposals/sakura.md",
                            values="client=Sakura Trading; date=2026-12-07; price=$2,500; service=content marketing")]

    def test_replay_writes_the_same_file_the_ai_wrote(self):
        self.tools.write_file("proposal_template.md", "# Proposal for {{client}}\nDate: {{date}}\n{{service}}: {{price}}\n")
        c, _ = make_crystal(T5A, t5a_trace(), today="2026-12-05")
        for s in t5a_trace():                                   # the original run
            self.tools.run(s["tool"], s["args"])
        original = (self.tmp / "ws/proposals/acme.md").read_text()
        (self.tmp / "ws/proposals/acme.md").unlink()
        outs = replay(c, c.match(T5A), self.tools)              # no writer given: none is needed
        assert outs == ["created proposals/acme.md from proposal_template.md"]
        assert (self.tmp / "ws/proposals/acme.md").read_text().replace(time.strftime("%Y-%m-%d"), "2026-12-05") == original
        replay(c, c.match(T5B), self.tools)
        assert "Sakura Trading" in (self.tmp / "ws/proposals/sakura.md").read_text()
        assert "{{" not in (self.tmp / "ws/proposals/sakura.md").read_text()

    def test_a_value_cannot_smuggle_in_a_second_pair(self):
        c, _ = make_crystal(T5A, t5a_trace(), today="2026-12-05")
        bad = c.match(T5B.replace("Sakura Trading", "Sakura; price=$1"))
        assert bad and bad["p0"] == "Sakura; price=$1"
        with self.assertRaises(ToolError):
            c.render(bad)
        with self.assertRaises(ToolError):
            c.render(c.match(T5B.replace("content marketing", "design, price=$1")))
        assert c.render(c.match(T5B.replace("content marketing", "design, copy and ads")))   # a plain comma is fine

    def test_one_plain_word_between_fixed_words_may_become_several(self):
        req = "draft a proposal for Acme from proposal_template.md and save it as out/acme.md"
        c, why = make_crystal(req, [step("fill_template", template="proposal_template.md", output="out/acme.md", values="client=Acme")])
        assert c, why
        p = c.match("draft a proposal for Sakura Trading Co from proposal_template.md and save it as out/sakura.md")
        assert p and p["p0"] == "Sakura Trading Co"
        assert c.match("draft a proposal for Sakura from my template.md and save it as out/s.md") is None   # a file name stays one word

    def test_todays_date_is_recomputed_and_an_old_date_is_refused(self):
        req = "save a dated note for Acme Corp to notes/acme.md from note_tpl.md"
        ok = [step("fill_template", template="note_tpl.md", output="notes/acme.md", values="client=Acme Corp; date=2026-12-05")]
        c, why = make_crystal(req, ok, today="2026-12-05")
        assert c and "date=2027-01-02" in c.render(c.match(req), today="2027-01-02")[0]["args"]["values"]
        c, why = make_crystal(req, ok, today="2026-12-09")     # the date in the step is neither today nor in the request
        assert c is None and "date" in why
        dated = "save a note for Acme Corp dated 2026-12-05 to notes/acme.md from note_tpl.md"
        c, why = make_crystal(dated, ok, today="2026-12-09")   # here the owner gave the date: an ordinary blank
        assert c and c.render(c.match(dated.replace("2026-12-05", "2027-03-01")))[0]["args"]["values"].endswith("date=2027-03-01")


class Blanks(Base):
    def test_a_piece_of_a_word_is_never_a_blank(self):
        # v0: "post" (in "write a post") was found inside "posts/x.md" and became a blank
        req = "write a post saying Hello team and save it to posts/x.md"
        c, why = make_crystal(req, [step("write_file", path="posts/x.md", content="Hello team")])
        assert c, why
        assert c.pattern() == "write a post saying {p0} and save it to {p1}"

    def test_punctuation_around_a_value_is_not_part_of_it(self):
        c, _ = make_crystal("create a file hello.txt containing Hello Atlas", [step("write_file", path="hello.txt", content="Hello Atlas")])
        assert c.render(c.match('Create a file notes.txt, containing: "Buy milk, eggs".')) == \
            [step("write_file", path="notes.txt", content="Buy milk, eggs")]
        assert c.match("create a file a.txt b.txt containing x") is None       # a file name stays one word

    def test_two_one_word_blanks_side_by_side_are_fine_two_free_ones_are_not(self):
        c, why = make_crystal("open github.com python.org", [step("open_url", url="https://github.com"), step("open_url", url="https://python.org")])
        assert c, why
        assert [s["args"]["url"] for s in c.render(c.match("open a.example b.example"))] == ["https://a.example", "https://b.example"]
        assert c.match("open a.example") is None
        c, why = make_crystal("note Acme Corp Hello there from tpl.md to out.md",
                              [step("fill_template", template="tpl.md", output="out.md", values="client=Acme Corp; note=Hello there")])
        assert c is None and "next to each other" in why

    def test_the_same_value_twice_must_be_the_same_twice(self):
        req = "copy a.txt to the clipboard and then show me a.txt"
        c, why = make_crystal(req, [step("copy_file_to_clipboard", path="a.txt"), step("read_file", path="a.txt")])
        assert c, why
        assert c.n_params == 1 and c.match(req.replace("a.txt", "b.txt")) == {"p0": "b.txt"}
        assert c.match("copy b.txt to the clipboard and then show me c.txt") is None

    def test_nothing_of_the_old_request_stays_in_a_fixed_part(self):
        # the request never names the output file: the AI made "acme" up from "Acme Corp". v0 kept
        # "proposals/acme.md" as fixed text, so a replay for Sakura would have written over Acme's file.
        req = "draft a proposal for Acme Corp from proposal_template.md"
        c, why = make_crystal(req, [step("fill_template", template="proposal_template.md", output="proposals/acme.md", values="client=Acme Corp")])
        assert c is None and "'acme'" in why

    def test_echo_of_the_request_and_overlapping_values_are_refused(self):
        req = "draft a proposal for Acme Corp and save it as proposals/acme.md"
        c, why = make_crystal(req, [step("write_file", path="proposals/acme.md", content=req)], writer=True)
        assert c is None and "overlaps" in why


class HalfCrystals(Base):
    def test_composed_text_is_refused_without_a_writer(self):
        c, why = make_crystal(T2A, t2a_trace())
        assert c is None and "not from the request" in why and "half-crystal" in why

    def test_half_crystal_stores_no_text_and_asks_the_writer_again(self):
        c, why = make_crystal(T2A, t2a_trace(), writer=True)
        assert c, why
        assert c.kind == "half" and c.needs_ai()
        assert c.steps == [{"tool": "read_file", "args": {"path": "{p0}"}},
                           {"tool": "write_file", "args": {"path": "{p1}"}, "ai": "write"},
                           {"tool": "write_file", "args": {"path": "{p2}"}, "ai": "write"}]
        store = CrystalStore(self.tmp / "c")
        store.add(c)
        saved = "".join(f.read_text(encoding="utf-8") for f in (self.tmp / "c").iterdir())
        assert "remembered" not in saved and "Ever wished" not in saved, "composed text must never be stored"
        ast.parse(export_script(c))

        # replay on other files: reads run with no AI, the writer gets the NEW file's text and nothing old
        self.tools.write_file("ideas.md", "New idea: weekly tips.")
        calls = []

        def writer(path, sources, written, outputs):
            calls.append((path, sources, written, outputs))
            text = f"text for {path}"
            return self.tools.write_file(path, text), text
        new = T2A.replace("notes.md", "ideas.md").replace("posts/x.md", "out/a.md").replace("posts/facebook.md", "out/b.md")
        assert store.find(new) is None, "the plain crystal gate (no writer) must never be handed a half-crystal"
        found, params = store.find(new, half=True)
        outs = replay(found, params, self.tools, writer)
        assert [c[0] for c in calls] == ["out/a.md", "out/b.md"]
        assert calls[0][1] == ["[file: ideas.md]\nNew idea: weekly tips."] and calls[0][3] == ["out/a.md", "out/b.md"]
        assert calls[1][2] == {"out/a.md": "text for out/a.md"}                 # the second piece sees the first
        assert (self.tmp / "ws/out/b.md").read_text() == "text for out/b.md" and len(outs) == 3
        with self.assertRaises(ToolError):
            replay(found, params, self.tools)                                   # no writer: refuses, writes nothing more

    def test_a_file_the_ai_picked_must_be_picked_again(self):
        req = "read msg_boss.txt and draft a reply that answers each of the questions, save it to replies/boss.md"
        trace = [step("read_file", path="msg_boss.txt"), step("read_file", path="meeting_notes.md"),
                 step("write_file", path="replies/boss.md", content="Dear boss, " + "the budget is fine. " * 10)]
        c, why = make_crystal(req, trace, writer=True)
        assert c is None and "meeting_notes.md" in why and "does not name" in why

    def test_a_short_composed_text_is_still_composed(self):
        # 40 characters the AI wrote: under v0's 60-character allowance it would have been frozen and replayed
        req = "turn blog.md into a one-line teaser and save it to out/teaser.md"
        trace = [step("read_file", path="blog.md"), step("write_file", path="out/teaser.md", content="Invoices that send themselves. Really.")]
        c, why = make_crystal(req, trace)
        assert c is None and "not from the request" in why
        c, why = make_crystal(req, trace, writer=True)
        assert c and c.kind == "half" and "Invoices" not in json.dumps(c.steps)

    def test_dictated_text_stays_a_full_crystal_even_with_a_writer(self):
        c, why = make_crystal("create a file hello.txt containing Hello Atlas",
                              [step("write_file", path="hello.txt", content="Hello Atlas")], writer=True)
        assert c and c.kind == "full"

    def test_code_written_from_the_request_alone(self):
        req = "write a Python function slugify(text) in code/textutils.py that lowercases the text"
        c, why = make_crystal(req, [step("write_file", path="code/textutils.py", content="def slugify(text):\n    return text.lower()\n")], writer=True)
        assert c and c.kind == "half", why
        assert c.pattern() == "write a Python function slugify(text) in {p0} that lowercases the text"


class Store(Base):
    def test_most_specific_first_and_full_before_half(self):
        store = CrystalStore(self.tmp / "c")
        a, _ = make_crystal("open github.com", [step("open_url", url="https://github.com")])
        b, _ = make_crystal("open github.com and python.org", [step("open_url", url="https://github.com"), step("open_url", url="https://python.org")])
        store.add(a), store.add(b)
        assert store.find("open a.example and b.example")[0].id == b.id
        assert store.find("open a.example")[0].id == a.id

    def test_v0_files_still_load_and_replay(self):
        folder = self.tmp / "c"
        folder.mkdir()
        old = {"id": "old00001", "example": "open github.com", "template": ["open", {"p": 0}],
               "steps": [{"tool": "open_url", "args": {"url": "https://{p0}"}}], "n_params": 1, "created": 1.0,
               "uses": 3, "fails": 0, "status": "ok", "single_word": [0]}
        (folder / "old00001.json").write_text(json.dumps(old), encoding="utf-8")
        (folder / "broken.json").write_text("{not json", encoding="utf-8")
        (folder / "future.json").write_text(json.dumps(dict(old, id="future01", a_new_field=1)), encoding="utf-8")
        store = CrystalStore(folder)
        assert set(store.items) == {"old00001", "future01"} and (folder / "broken.json").exists()
        c, params = store.find("open python.org")
        assert replay(c, params, self.tools) == ["opened https://python.org (dry run)"]
        assert store.find("open my email settings") is None

    def test_save_and_load_round_trip(self):
        store = CrystalStore(self.tmp / "c")
        c, _ = make_crystal(T5A, t5a_trace(), today="2026-12-05")
        h, _ = make_crystal(T2A, t2a_trace(), writer=True)
        store.add(c), store.add(h)
        again = CrystalStore(self.tmp / "c")
        assert again.items[c.id] == c and again.items[h.id] == h
        assert again.items[c.id].render(c.match(T5B), "2026-12-05") == c.render(c.match(T5B), "2026-12-05")
        for cid in (c.id, h.id):
            ast.parse((self.tmp / "c" / f"{cid}.py").read_text(encoding="utf-8"))

    def test_tools_safety_still_applies_on_replay(self):
        c, _ = make_crystal("create a file hello.txt containing Hello Atlas", [step("write_file", path="hello.txt", content="Hello Atlas")])
        with self.assertRaises(ToolError):
            replay(c, c.match("create a file ../outside.txt containing x"), self.tools)
        replay(c, c.match("create a file a.txt containing one"), self.tools)
        replay(c, c.match("create a file a.txt containing two"), self.tools)
        assert self.asked == ["Overwrite existing file a.txt?"]


# ---------------------------------------------------------------- tonight's logs
BENCHES = (("daily10", "v0.7-4b"), ("fresh", "v0.7-4b"))
# the log cuts "values" at 60 characters; these are the two full lines (checked below against the files the run wrote)
FULL_VALUES = {"T5a": "client=Acme Corp, date=2026-12-05, price=$4,000, service=AI automation",
               "T5b": "client=Sakura Trading, date=2026-12-05, price=$2,500, service=content marketing"}
STILL_AI = ("write", "tester", "repair", "figures")     # the model calls a half-crystal replay still makes


def requests_of(bench):
    """The task requests, read from the benchmark script without running it."""
    tree = ast.parse((ROOT / "bench" / f"{bench}.py").read_text(encoding="utf-8"))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Tuple) and len(node.elts) >= 3 and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts[:3]):
            out.setdefault(node.elts[0].value, node.elts[2].value)
    return out


def trace_of(row, ws):
    """The tool steps of a logged task, as the ladder recorded them (res.trace)."""
    trace = []
    for s in row.get("steps", []):
        a = s["action"]
        if a.startswith("read_file"):
            trace.append(step("read_file", path=s["args"]["path"]))
        elif a == "write(tournament)":
            f = ws / s["path"]
            trace.append(step("write_file", path=s["path"], content=f.read_text(encoding="utf-8") if f.is_file() else "(text the AI composed) " * 10))
        elif a in Tools.SPECS:
            args = dict(s["args"])
            if a == "fill_template" and args.get("values", "").endswith("..."):
                args["values"] = FULL_VALUES[row["id"]]
            trace.append(step(a, **args))
    return trace


def tonight():
    """One row per task logged tonight: would it crystallize, and how long would the replay take?"""
    rows = []
    for bench, label in BENCHES:
        log = ROOT / "bench" / f"{bench}-{label}.json"
        if not log.is_file():
            continue
        data = json.loads(log.read_text(encoding="utf-8"))
        reqs, ws = requests_of(bench), ROOT / "workspace" / bench / label
        for row in data["rows"]:
            if row.get("gate") in (None, "not tested"):
                continue
            req, day = reqs[row["id"]], data["date"][:10]
            out = {"id": row["id"], "request": req, "seconds": row["seconds"], "ok": bool(row.get("ok") and row.get("check")),
                   "v0": next((n for n in row.get("notes", []) if "skill" in n), "task failed: nothing to save"),
                   "kind": None, "why": "task failed: nothing to save", "replay_s": None, "ai_s": 0.0}
            rows.append(out)
            if not out["ok"]:
                continue
            trace = trace_of(row, ws)
            c, why = make_crystal(req, trace, writer=False, today=day)
            if c is None:
                c, why = make_crystal(req, trace, writer=True, today=day)
            out["why"] = why
            if c is None:
                continue
            out["kind"], out["pattern"] = c.kind, c.pattern()
            # replay it for real in a copy of the files the task started from (the writer is a stub: no engine)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
                shutil.copytree(ROOT / "bench" / bench / "inputs", Path(d) / "ws", dirs_exist_ok=True)
                tools = Tools(Path(d) / "ws", ask=lambda q: True, open_browser=False)
                store = CrystalStore(Path(d) / "c")
                store.add(c)

                def writer(path, sources, written, outputs):
                    return tools.write_file(path, "stub"), "stub"
                t0 = time.perf_counter()
                found, params = store.find(req, half=True)
                steps = found.render(params, today=day)
                replay(found, params, tools, writer)
                out["replay_s"] = time.perf_counter() - t0
                out["steps"] = steps
                if c.kind == "full":
                    out["same_file"] = all((Path(d) / "ws" / s["args"]["output"]).read_text(encoding="utf-8").replace(time.strftime("%Y-%m-%d"), day)
                                           == (ws / s["args"]["output"]).read_text(encoding="utf-8")
                                           for s in steps if s["tool"] == "fill_template" and (ws / s["args"]["output"]).is_file())
            if c.kind == "half":
                out["ai_s"] = round(sum(x["s"] for x in row.get("calls") or [] if x["kind"] in STILL_AI), 2)
    return rows


@unittest.skipUnless(all((ROOT / "bench" / f"{b}-{l}.json").is_file() for b, l in BENCHES), "tonight's logs are not here")
class TonightsLogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = [json.loads((ROOT / "bench" / f"{b}-{l}.json").read_text(encoding="utf-8"))["date"] for b, l in BENCHES]
        if dates != ["2026-12-05 23:27", "2026-12-05 23:40"]:
            raise unittest.SkipTest("the logs were made again: these figures are for the night of 2026-12-05")
        cls.rows = {r["id"]: r for r in tonight()}

    def test_what_now_crystallizes(self):
        kinds = {k: [i for i, r in self.rows.items() if r["kind"] == k] for k in ("full", "half", None)}
        assert kinds["full"] == ["T5a", "T5b"], kinds
        assert kinds["half"] == ["T2a", "F1", "F3", "F10", "F12"], kinds
        assert kinds[None] == ["T8", "T9a", "F4", "F7", "F8"], kinds
        for i in ("T9a", "F4", "F7", "F8"):
            assert "does not name" in self.rows[i]["why"], self.rows[i]["why"]
        assert all("not saved" in r["v0"] or not r["ok"] for r in self.rows.values()), "v0 saved none of them"

    def test_the_proposal_replay_writes_the_file_the_ai_wrote(self):
        assert self.rows["T5a"]["same_file"] and self.rows["T5b"]["same_file"]
        assert self.rows["T5a"]["replay_s"] < 1 and self.rows["T5b"]["replay_s"] < 1

    def test_one_proposal_teaches_the_other(self):
        a, b = self.rows["T5a"], self.rows["T5b"]
        assert a["pattern"] == b["pattern"]
        c, _ = make_crystal(a["request"], [step("fill_template", template="proposal_template.md", output="proposals/acme.md",
                                                values=FULL_VALUES["T5a"])], today="2026-12-05")
        assert c.render(c.match(b["request"]), today="2026-12-05") == b["steps"]


def report():
    rows = tonight()
    ran, done = len(rows), [r for r in rows if r["ok"]]
    print(f"{'task':5} {'original':>9} {'replay':>10} {'saved':>6}  result")
    for r in rows:
        if r["kind"] == "full":
            rep, saved, what = f"{r['replay_s'] * 1000:.0f} ms", f"{100 * (1 - r['replay_s'] / r['seconds']):.0f}%", "FULL crystal, no AI"
        elif r["kind"] == "half":
            total = r["ai_s"] + r["replay_s"]
            rep, saved, what = f"{total:.1f} s", f"{100 * (1 - total / r['seconds']):.0f}%", f"half-crystal (writer {r['ai_s']} s + {r['replay_s'] * 1000:.0f} ms no-AI part)"
        else:
            rep, saved, what = "-", "-", "not saved: " + r["why"][:110]
        print(f"{r['id']:5} {r['seconds']:8.1f}s {rep:>10} {saved:>6}  {what}")
    full = sum(r["kind"] == "full" for r in rows)
    half = sum(r["kind"] == "half" for r in rows)
    print(f"\ntasks run {ran}, succeeded {len(done)}; v0 saved 0")
    print(f"v1 as committed (no ladder change): {full}/{ran} = {100 * full / ran:.0f}% of tasks run ({100 * full / len(done):.0f}% of the ones that succeeded)")
    print(f"v1 with the ladder hook:            {full + half}/{ran} = {100 * (full + half) / ran:.0f}% ({full} full + {half} half)")


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        unittest.main()
