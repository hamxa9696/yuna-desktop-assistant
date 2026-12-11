"""Writing style options (2026-12-11): word penalties, contrastive for posts, invented-name check."""
import unittest

from atlas import style


class StyleTests(unittest.TestCase):
    def test_penalties_cover_spaced_and_capitalised_forms(self):
        p = dict((k, v) for k, v in style.word_penalties(["journey"]))
        self.assertEqual(set(p), {"journey", " journey", "Journey", " Journey"})
        self.assertTrue(all(v < 0 for v in p.values()))

    def test_contrast_only_for_posts_and_stories(self):
        self.assertTrue(style.wants_contrast("write a LinkedIn post about our launch"))
        self.assertTrue(style.wants_contrast("a short story about rain"))
        self.assertFalse(style.wants_contrast("draft an email to Omar about the invoice"))

    def test_new_names_flags_only_lone_unasked_names(self):
        self.assertEqual(style.new_names("Last week, Sarah told me the plan failed.", "post about failure"), ["Sarah"])
        self.assertEqual(style.new_names("I met with Bilal yesterday.", "meeting with Bilal"), [])
        self.assertEqual(style.new_names("We grew across South Asia on Monday.", "post"), [])


class BiasTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("needs numpy")
        from atlas import mlxserver
        self.m = mlxserver

    def test_single_and_multi_piece_penalties(self):
        import numpy as np
        x = np.zeros(10)
        s = {"_bias": {3: -10.0}, "_seq_bias": [((5,), 7, -10.0)], "_ctx": [1, 5]}
        y = self.m.apply_bias(x, s)
        self.assertEqual(y[3], -10.0)
        self.assertEqual(y[7], -10.0)                       # last piece lowered right after its first piece
        s["_ctx"] = [1, 2]
        self.assertEqual(self.m.apply_bias(x, s)[7], 0.0)  # elsewhere the piece stays free
        self.assertEqual(x[3], 0.0)                         # the caller's scores are not changed

    def test_brain_resolves_logit_bias_texts(self):
        class E(self.m.Engine):
            vocab_size = 100
            def encode(self, t):
                return {"a": [1], " b": [2, 3], "long": [1, 2, 3, 4, 5]}.get(t, [])
        b = self.m.Brain(E())
        single, seq = b._bias([["a", -5], [" b", False], [9, 2.0], ["long", -1]])
        self.assertEqual(single, {1: -5.0, 9: 2.0})
        self.assertEqual(seq, [((2,), 3, -1e9)])            # too-long texts are skipped


if __name__ == "__main__":
    unittest.main()
