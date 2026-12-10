import tempfile
import unittest
from pathlib import Path

from atlas import formrecipes as fr
from atlas.formfill import extract_easy, quote_ok

ITEMS = [{"id": 6, "role": "textbox", "label": "First name *"}, {"id": 8, "role": "textbox:email", "label": "Email *"},
         {"id": 11, "role": "select", "label": "Source", "options": ["", "Website", "Event"]},
         {"id": 12, "role": "textbox:number", "label": "Deal value (USD)"},
         {"id": 14, "role": "checkbox", "label": "Agreed to be contacted", "checked": False}]


class FakePage:
    def __init__(self, items):
        self.items = items

    def evaluate(self, js):
        return {"title": "", "url": "", "items": self.items}


class Recipes(unittest.TestCase):
    def test_learn_types_checks_options(self):
        r = fr.learn("file:///C:/x/lead_form.html", ITEMS)
        self.assertEqual(r["types"], {"email": "email", "deal_value_usd": "amount"})
        self.assertEqual(r["checks"], ["agreed_to_be_contacted"])
        self.assertEqual(r["options"]["source"], ["Website", "Event"])
        self.assertIn("submit", r["never_click"])

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            r = fr.learn("https://crm.example.com/leads/new", ITEMS)
            fr.save(r, Path(d))
            self.assertEqual(fr.load("https://crm.example.com/leads/new", Path(d))["fields"], r["fields"])
            self.assertIsNone(fr.load("https://crm.example.com/other", Path(d)))

    def test_repair_by_close_label_without_ai(self):
        r = fr.learn("u", ITEMS)
        changed = [dict(ITEMS[0], label="First Name"), *ITEMS[1:]]
        left = fr.repair(FakePage(changed), r, ["First name *"], use_ai=False)
        self.assertEqual(left, [])
        self.assertEqual(r["fields"]["first_name"], "First Name")


class Exact(unittest.TestCase):
    def test_extract_easy(self):
        self.assertEqual(extract_easy("Sara, sara@acme.com, +92 300 1234567, budget about $12k."),
                         {"email": "sara@acme.com", "phone": "+92 300 1234567", "amount": "12000",
                          "note": "Sara, sara@acme.com, +92 300 1234567, budget about $12k."})
        self.assertEqual(extract_easy("Studio 9, website chat"), {"note": "Studio 9, website chat"})

    def test_quote_must_be_in_note(self):
        self.assertTrue(quote_ok("OK to email him the brochure.", "OK to email him"))
        self.assertFalse(quote_ok("Budget 3k.", "Agreed to be contacted"))


if __name__ == "__main__":
    unittest.main()


class Guards(unittest.TestCase):
    def test_app_risky_buttons_refused(self):
        from atlas.appmap import RISKY, act
        self.assertTrue(RISKY.search("Send"))
        self.assertTrue(RISKY.search("Delete account"))
        self.assertFalse(RISKY.search("Save draft"))
        self.assertTrue(act([{"id": 1, "name": "Send now", "kind": "button", "ctrl": None}], 1, "click").startswith("REFUSED"))

    def test_form_recipe_never_clicks_submit(self):
        self.assertIn("submit", fr.learn("u", ITEMS)["never_click"])


class AppAgent(unittest.TestCase):
    def test_keys_and_screen_proof(self):
        from atlas.appagent import normalize_keys, on_screen, make_recipe
        self.assertEqual(normalize_keys("Ctrl+S"), "^s")
        self.assertEqual(normalize_keys("Enter"), "{ENTER}")
        self.assertEqual(normalize_keys("Alt+F4"), "")
        self.assertEqual(on_screen("The result is 69104.", "Display is 69,104"), "69,104")
        self.assertEqual(on_screen("42", "Display is 0"), "")
        r = make_recipe("calc", "calculator", None, [{"action": "key", "text": "1234*56="}], {"a": "1234", "b": "56"})
        self.assertEqual(r["steps"][0]["text"], "{a}*{b}=")
