import unittest
from atlas.pagemap import format_item, format_map, approx_tokens


class FormatMap(unittest.TestCase):
    def test_textbox_with_value_and_required(self):
        self.assertEqual(format_item({"id": 3, "role": "textbox", "label": "Email", "value": "a@b.com", "required": True}),
                         '[3] textbox "Email" = "a@b.com" (required)')

    def test_checkbox_and_select(self):
        self.assertEqual(format_item({"id": 9, "role": "checkbox", "label": "Agree", "checked": False}), '[9] checkbox "Agree" [ ]')
        self.assertIn("options: Website | Referral",
                      format_item({"id": 6, "role": "select", "label": "Source", "value": "", "options": ["", "Website", "Referral"]}))

    def test_map_has_header_and_lines(self):
        m = format_map({"title": "T", "url": "u", "items": [{"id": 1, "role": "button", "label": "Go"}]})
        self.assertEqual(m.splitlines(), ["PAGE: T", "URL: u", '[1] button "Go"'])
        self.assertGreater(approx_tokens(m), 0)


if __name__ == "__main__":
    unittest.main()
