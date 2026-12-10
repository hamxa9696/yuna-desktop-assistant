"""8B time guard (ladder.BigGuard + Engine.max_predict_s). No real engine: a stand-in records what it was asked."""
import unittest
from unittest import mock

from atlas import config, ladder
from atlas.engine import Completion


class FakeBig:
    def __init__(self, completions=None, exc=None, clock=None, cost=0.0):
        self.completions, self.exc, self.clock, self.cost = list(completions or []), exc, clock, cost
        self.max_predict_s, self.limits = None, []

    def complete(self, prompt, n):
        self.limits.append(self.max_predict_s)
        if self.clock is not None:
            self.clock.t += self.cost
        if self.exc:
            raise self.exc
        return self.completions.pop(0)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def comp(tokens, pred_s, stop="eos"):
    return Completion("x", 100, tokens, pred_s + 5, {"predicted_ms": pred_s * 1000}, stop)


@mock.patch.object(config, "BIG_MAX_S", 300.0)
@mock.patch.object(config, "BIG_BUDGET_S", 600.0)
@mock.patch.object(config, "BIG_MIN_TPS", 1.0)
class BigGuardTest(unittest.TestCase):
    def test_normal_answer_passes_and_limit_is_set(self):
        g, big = ladder.BigGuard(), FakeBig([comp(300, 75)])
        c = g(big, "p", 512)
        self.assertEqual(c.gen_tokens, 300)
        self.assertEqual(big.limits, [300.0])

    def test_answer_cut_by_time_limit_is_dropped(self):
        g, big = ladder.BigGuard(), FakeBig([comp(500, 299, stop="limit")])
        with self.assertRaises(TimeoutError) as e:
            g(big, "p", 900)
        self.assertIn("time limit", str(e.exception))
        self.assertEqual(g.stop_why, "")          # a cut answer alone does not stop later calls

    def test_grinding_laptop_drops_answer_and_skips_the_rest(self):
        g = ladder.BigGuard()
        with self.assertRaises(TimeoutError):
            g(FakeBig([comp(91, 200)]), "p", 512)        # 0.46 tokens/s
        self.assertIn("short of memory", g.stop_why)
        nxt = FakeBig([comp(300, 60)])
        with self.assertRaises(TimeoutError):
            g(nxt, "p", 512)
        self.assertEqual(nxt.limits, [])                  # not even called

    def test_budget_shrinks_the_limit_then_stops(self):
        clock = Clock()
        g = ladder.BigGuard(clock=clock)
        big = FakeBig([comp(300, 100), comp(300, 100)], clock=clock, cost=450)
        g(big, "p", 512)
        g(big, "p", 512)
        self.assertEqual(big.limits[0], 300.0)
        self.assertAlmostEqual(big.limits[1], 150.0)      # 600 budget - 450 spent
        with self.assertRaises(TimeoutError) as e:
            g(big, "p", 512)
        self.assertIn("budget", str(e.exception))

    def test_socket_timeout_becomes_guard_stop(self):
        g = ladder.BigGuard()
        with self.assertRaises(TimeoutError):
            g(FakeBig(exc=TimeoutError("timed out")), "p", 512)
        self.assertIn("did not answer in time", g.stop_why)

    def test_short_answers_are_not_judged_by_speed(self):
        g = ladder.BigGuard()
        self.assertEqual(g(FakeBig([comp(10, 30)]), "p", 64).gen_tokens, 10)

    def test_limits_off(self):
        with mock.patch.object(config, "BIG_MAX_S", 0.0), mock.patch.object(config, "BIG_BUDGET_S", 0.0), \
                mock.patch.object(config, "BIG_MIN_TPS", 0.0):
            big = FakeBig([comp(91, 10000)])
            self.assertEqual(ladder.BigGuard()(big, "p", 512).gen_tokens, 91)
            self.assertEqual(big.limits, [None])


class EngineLimitTest(unittest.TestCase):
    def test_body_and_timeout_carry_the_limit(self):
        from atlas.engine import Engine
        e = Engine("escalate", config.ROOT / "x.gguf", 1, [])
        e.max_predict_s = 120
        seen = {}

        def post(path, body, timeout=1800):
            seen.update(body=body, timeout=timeout)
            return {"content": "ok", "timings": {"prompt_n": 3, "predicted_n": 1}}
        with mock.patch.object(e, "start"), mock.patch.object(e, "fit_room", lambda p, n: (n, 0)), \
                mock.patch.object(e, "_post", post), mock.patch.object(config, "KV_LIB", False):
            e.complete("hi", 50)
        self.assertEqual(seen["body"]["t_max_predict_ms"], 120000)
        self.assertEqual(seen["timeout"], 1020)

    def test_no_limit_by_default(self):
        from atlas.engine import Engine
        e = Engine("brain", config.ROOT / "x.gguf", 1, [])
        seen = {}

        def post(path, body, timeout=1800):
            seen.update(body=body, timeout=timeout)
            return {"content": "ok", "timings": {}}
        with mock.patch.object(e, "start"), mock.patch.object(e, "fit_room", lambda p, n: (n, 0)), \
                mock.patch.object(e, "_post", post), mock.patch.object(config, "KV_LIB", False):
            e.complete("hi", 50)
        self.assertNotIn("t_max_predict_ms", seen["body"])
        self.assertEqual(seen["timeout"], 1800)


if __name__ == "__main__":
    unittest.main()
