"""python -m unittest -v"""
import unittest
import numpy as np

import world as Wd
import mind as M
import controllers as C
import sim


class WorldTest(unittest.TestCase):
    def test_every_reversal_wobbles_first(self):
        w = Wd.World(3)
        wob = []
        for _ in range(6000):
            wob.append((w.t, w.truth()["wobble"]))
            w.step(0.0)
        rev = [e for e in w.events if e["kind"] == "reverse"]
        self.assertGreater(len(rev), 5)
        for e in rev:
            t_in = e["t"] - e["hidden_for"]
            self.assertTrue(any(wb for t, wb in wob if t_in - 1.6 <= t <= t_in), e)

    def test_creature_only_sees_the_open_within_view(self):
        w = Wd.World(4)
        rng = np.random.default_rng(0)
        for _ in range(3000):
            o = w.observe(rng)
            tr = w.truth()
            if o["seen"]:
                self.assertFalse(tr["hidden"])
                self.assertLessEqual(abs(tr["x"] - tr["cx"]), Wd.VIEW)
            w.step(0.0)


class MindTest(unittest.TestCase):
    def test_mind_has_no_world_access(self):
        self.assertFalse(hasattr(M, "World"))

    def test_encoder_reads_back(self):
        e = M.VectorEncoder()
        r = e.read(e.encode(dict(seen=True, x=7.3, y=5.2, cx=3.0, t=0)))
        self.assertAlmostEqual(r["x"], 7.3, places=6)
        self.assertAlmostEqual(r["y"], 5.2, places=6)
        self.assertIsNone(e.read(e.encode(dict(seen=False, x=None, y=None, cx=3.0, t=0)))["x"])

    def test_thinking_costs_movement(self):
        res = sim.episode(C.Threshold(), 123, {"w": [0, 0], "n": [0, 0]}, record=True)
        F = res["frames"]
        for a, b in zip(F, F[1:]):
            if a["act"] != "move":
                self.assertAlmostEqual(a["cx"], b["cx"])

    def test_memory_lets_it_learn_the_wobble_and_nothing_else_does(self):
        with_mem = sim.life(C.Threshold, 1001, 5)
        without = sim.life(C.Threshold, 1001, 5, memory=False)
        self.assertTrue(with_mem[-1]["lesson"])
        self.assertFalse(without[-1]["lesson"])
        self.assertEqual(sum(e["remember"] for e in without), 0)


class ControllerTest(unittest.TestCase):
    def test_geometric_loop_runs_and_uses_all_three(self):
        acts = set(sim.episode(C.Geometric(), 5, {"w": [0, 0], "n": [0, 0]})["acts"])
        self.assertEqual(acts, {"move", "imagine", "remember"})

    def test_replay_is_blind(self):
        r = C.Replay(["move", "imagine"], "x")
        self.assertEqual([r.decide({}) for _ in range(3)], ["move", "imagine", "move"])


if __name__ == "__main__":
    unittest.main()
