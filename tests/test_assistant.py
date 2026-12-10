import unittest

from atlas.assistant import calc, route


class Routing(unittest.TestCase):
    def test_intents(self):
        cases = {"open notepad": "open", "Please open YouTube": "open", "go to github.com": "open",
                 "open notepad and write a short poem about rain": "open_write",
                 "write a LinkedIn post about our launch": "write", "Draft an email to Sara about Friday": "write",
                 "research effects of AI on critical thinking": "research", "find studies on sleep and memory": "research",
                 "what is 12% of 2400": "calc", "15*34": "calc", "how are you today": "chat",
                 "what is the capital of France?": "chat"}
        for text, want in cases.items():
            self.assertEqual(route(text)[0], want, text)

    def test_open_write_split(self):
        k, a = route("open notepad and write a short poem about rain")
        self.assertEqual(a, {"app": "notepad", "ask": "write a short poem about rain"})

    def test_calc(self):
        self.assertEqual(calc("12% of 2400"), "288")
        self.assertEqual(calc("15*34"), "510")
        self.assertEqual(calc("10/4"), "2.5")
        with self.assertRaises(Exception):
            calc("__import__('os')")



class FollowUps(unittest.TestCase):
    LAST = "Excited to announce our new AI assistant!"

    def test_followups_need_last_text(self):
        self.assertEqual(route("make it shorter")[0], "chat")
        self.assertEqual(route("make it shorter", self.LAST)[0], "edit")

    def test_followup_routes(self):
        cases = {"put it in notepad": "put", "save it": "put", "open this in notepad": "put", "copy it": "copy",
                 "make it more formal": "edit", "translate it to Urdu": "edit", "open calculator": "open",
                 "write a tweet about rain": "write"}
        for text, want in cases.items():
            self.assertEqual(route(text, self.LAST)[0], want, text)

    def test_write_in_notepad(self):
        self.assertEqual(route("write a poem about rain in notepad"),
                         ("open_write", {"app": "notepad", "ask": "write a poem about rain"}))



class OpenAndPlay(unittest.TestCase):
    def test_play_routes(self):
        cases = {"Play Shape of You by Ed Sheeran on YouTube": "Shape of You by Ed Sheeran", "open despacito on youtube": "despacito",
                 "play tum hi ho": "tum hi ho", "open youtube and search lofi beats": "lofi beats"}
        for text, q in cases.items():
            self.assertEqual(route(text), ("play", {"query": q}), text)
        self.assertEqual(route("Open YouTube.")[0], "open")

    def test_open_cleanup(self):
        self.assertEqual(route("Can you open LinkedIn on my browser?"), ("open", {"target": "LinkedIn on my browser"}))
        from atlas.assistant import WHERE_RE
        self.assertEqual(WHERE_RE.sub("", "LinkedIn on my browser"), "LinkedIn")


class MusicPhrasings(unittest.TestCase):
    def test_any_way_of_asking(self):
        for t in ["I want to listen to Miki Matsubara", "Put on some Miki Matsubara", "Open YouTube, play Miki Matsubara",
                  "Miki Matsubara on YouTube please", "Could you please play Miki Matsubara?"]:
            self.assertEqual(route(t), ("play", {"query": "Miki Matsubara"}), t)

    def test_not_music(self):
        for t, k in [("write a song about rain", "write"), ("what is your favourite song?", "chat"),
                     ("how do I play guitar?", "chat"), ("Open YouTube please", "open")]:
            self.assertEqual(route(t)[0], k, t)


class Planner(unittest.TestCase):
    def test_grammar_has_every_action(self):
        from atlas import agent
        for a in agent.ACTIONS:
            self.assertIn('\\"%s\\"' % a, agent.GRAMMAR)

    def test_note_has_conversation_and_failures(self):
        from atlas import agent
        n = agent.note_for("Karachi", [{"role": "user", "content": "book a flight"},
                                       {"role": "assistant", "content": "Where to?"}], "", ["open x failed"])
        self.assertIn("Owner: book a flight", n)
        self.assertIn("Atlas: Where to?", n)
        self.assertIn("open x failed", n)
        self.assertTrue(n.endswith("Request: Karachi\nPlan again with a DIFFERENT step so the owner still gets what they want (for example search instead of open), or ask.\n=>"))

    def test_clear_commands_skip_planning(self):
        from atlas.assistant import fast_steps
        self.assertEqual(fast_steps(*route("open notepad"), "open notepad"), [{"do": "open", "arg": "notepad", "to": ""}])
        self.assertIsNone(fast_steps("chat", {"ask": "hi"}, "hi"))


class Drafts(unittest.TestCase):
    def test_send_only_known_draft_once(self):
        from atlas import assistant
        did = assistant.new_draft("test", "Bob", "", "lunch at 1")
        self.assertIn("test message", assistant.send_draft(did, "Bob", "", "lunch at 1 (edited)"))
        with self.assertRaises(RuntimeError):
            assistant.send_draft(did, "Bob", "", "again")
        with self.assertRaises(RuntimeError):
            assistant.send_draft("made-up", "Bob", "", "x")

    def test_channel_guess(self):
        from atlas.messaging import channel_of
        self.assertEqual(channel_of("email sara"), "gmail")
        self.assertEqual(channel_of("whatsapp ali"), "whatsapp")
        self.assertEqual(channel_of("message on linked in"), "linkedin")

if __name__ == "__main__":
    unittest.main()
