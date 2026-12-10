"""Older code self-test path (codecheck off): its AI calls are logged, and blind repairs are capped (default 0)."""
import types
import unittest
from unittest import mock

from atlas import config
from atlas.engine import Completion
from atlas.ladder import Atlas as Ladder

TESTS = "assert f(1) == 2\nassert f(2) == 3\n"
BAD = "def f(x):\n    return x\n"
GOOD = "def f(x):\n    return x + 1\n"


class FakeBrain:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt, n, schema=None):
        self.calls += 1
        if self.calls == 1:
            return Completion(text=TESTS, prompt_tokens=10, gen_tokens=5, seconds=1.0)
        return Completion(text="fix\n```python\n" + GOOD + "```", prompt_tokens=20, gen_tokens=9, seconds=2.0)


def make():
    lad = Ladder.__new__(Ladder)
    lad.brain = FakeBrain()
    lad.tools = types.SimpleNamespace(ask=lambda q: True)
    res = types.SimpleNamespace(prompt_tokens=0, gen_tokens=0, calls=[], notes=[])
    return lad, res


class SelfTestCap(unittest.TestCase):
    def test_default_no_blind_repair_and_tester_logged(self):
        lad, res = make()
        with mock.patch.object(config, "SELFTEST_REPAIRS", 0):
            code, bad = lad._self_test("add one", "u", BAD, "a.py", res)
        self.assertEqual(code, BAD)
        self.assertEqual(len(bad), 2)
        self.assertEqual(lad.brain.calls, 1)
        self.assertEqual([c["kind"] for c in res.calls], ["tester"])
        self.assertEqual((res.prompt_tokens, res.gen_tokens), (10, 5))

    def test_repairs_when_enabled_are_logged(self):
        lad, res = make()
        with mock.patch.object(config, "SELFTEST_REPAIRS", 2):
            code, bad = lad._self_test("add one", "u", BAD, "a.py", res)
        self.assertEqual(code, GOOD)
        self.assertEqual(bad, [])
        self.assertEqual([c["kind"] for c in res.calls], ["tester", "repair"])


if __name__ == "__main__":
    unittest.main()
