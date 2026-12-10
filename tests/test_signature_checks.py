"""A task line that names parameters (a signature) must not become a hard check; real examples still do."""
import unittest

from atlas.codecheck import harvest


class SignatureLines(unittest.TestCase):
    def test_signature_lines_skipped_examples_kept(self):
        text = ("- `normalize_phone(raw, default_country)` returns str, in code/phone.py\n"
                "- `retry_schedule(first_failure, max_attempts=6)` returns list of datetimes\n"
                "- `slug(\"A B\")` -> `\"a-b\"`\n"
                "- `f(x=3)` returns 4\n"
                "- `g(None)` returns None\n")
        got = harvest(text, ["normalize_phone", "retry_schedule", "slug", "f", "g"], {})
        self.assertEqual(got, ["assert slug(\"A B\") == 'a-b'", "assert f(x=3) in (4, '4')", "assert g(None) is None"])


if __name__ == "__main__":
    unittest.main()
