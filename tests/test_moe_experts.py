import unittest

from atlas import config


class BrainExperts(unittest.TestCase):
    def test_experts_flag_added_only_when_set(self):
        base = dict(ATLAS_ENGINE_PROFILE="split,kv8,diet", ATLAS_BRAIN_NGL="8", ATLAS_DRAFT="off", ATLAS_K="1")
        self.assertNotIn("--override-kv", list(config.brain_args(env=base)))
        a = list(config.brain_args(env=dict(base, ATLAS_BRAIN_EXPERTS="6")))
        i = a.index("--override-kv")
        self.assertEqual(a[i + 1], "qwen3moe.expert_used_count=int:6")


if __name__ == "__main__":
    unittest.main()
