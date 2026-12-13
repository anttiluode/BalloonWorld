"""Who decides, every tick, whether to MOVE, IMAGINE (look ahead) or REMEMBER (look back).

All of them see only the creature's own signals (mind.Creature.signals), never the world.

reflex      never thinks: walks after its belief of where the balloon is (a plain motion predictor)
fixed       imagines every 10 ticks and reviews its past every 100 ticks, whatever happens
threshold   thinks when a signal crosses a line: reviews after a surprise, imagines when its plan
            is stale or it is unsure
geometric   the archived ecg.json loop. The square size q becomes how much of its own recent
            history the creature takes in at once; the four taps read its signals averaged over
            that window; q decides: small = move, middle = imagine, blind (q >= 64) = remember
learned     a linear policy over the same signals, fitted by the cross-entropy method on training
            worlds (no gradients, no world access)
"""

import sys
from collections import deque
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "origin" / "experiments"))

ACTIONS = ("move", "imagine", "remember")


class Reflex:
    name = "reflex"

    def decide(self, s):
        return "move"


class Fixed:
    name = "fixed schedule"

    def __init__(self, every=10, review=100):
        self.k, self.every, self.review = 0, every, review

    def decide(self, s):
        self.k += 1
        if s["remembering"]:
            return "remember"
        if s["imagining"]:
            return "imagine"
        if self.k % self.review == 0 and s["unreviewed"]:
            return "remember"
        if self.k % self.every == 0:
            return "imagine"
        return "move"


class Threshold:
    name = "uncertainty threshold"

    def decide(self, s):
        if s["remembering"]:
            return "remember"
        if s["imagining"]:
            return "imagine"
        if s["reviewable"]:
            return "remember"
        if (s["surprise"] > 0.5 or s["plan_age"] > 20 or (s["sigma"] > 1.0 and s["plan_age"] > 10)
                or (s["near_tree"] and s["plan_age"] > 8)):
            return "imagine"
        return "move"


def taps(s):
    return np.array([s["surprise"], min(s["sigma"] / 3.0, 1.0), min(s["plan_age"] / 30.0, 1.0), s["reviewable"]])


class Geometric:
    """The archived loop, unchanged, listening to the creature's own recent history."""
    name = "geometric (ecg.json loop)"
    MOVE_BELOW, BLIND = 35, 64

    def __init__(self):
        import ecg_causal_reduction as ecg
        self.history = deque(maxlen=60)
        self.sim = ecg.Reduced(self)                 # the loop looks up r = self[q]
        self.q = 0
        self.qs = []

    def __getitem__(self, q):
        """r(q): the four taps averaged over the last L(q) ticks; blind at q >= 64."""
        self.q = q
        if q >= self.BLIND or not self.history:
            return 0.0
        L = 1 if q < 5 else int(min(60, q - 4))
        h = list(self.history)[-L:]
        return float(np.mean(h, axis=0).sum())

    def decide(self, s):
        self.history.append(taps(s))
        self.q = None
        self.sim.step()
        q = self.q if self.q is not None else self.sim.q_of(self.sim.outs[-1])
        self.qs.append(q)
        if q >= self.BLIND:
            return "remember"
        if s["remembering"] and q >= self.MOVE_BELOW:
            return "remember"
        return "imagine" if q >= self.MOVE_BELOW else "move"


class Replay:
    """Control: replays another life's sequence of decisions, blind to this one's signals.
    If it does as well as the controller it copies, that controller was a clock."""
    def __init__(self, acts, name):
        self.acts, self.k, self.name = acts, 0, name

    def decide(self, s):
        a = self.acts[self.k % len(self.acts)]
        self.k += 1
        return a


def features(s):
    return np.array([1.0, s["seen"], min(s["sigma"] / 3.0, 1.0), s["surprise"], min(s["plan_age"] / 30.0, 1.0),
                     s["reviewable"], s["imagining"], s["remembering"], s["lesson"], s["near_tree"]])


N_FEAT = 10


class Learned:
    name = "learned"

    def __init__(self, theta):
        self.theta = np.asarray(theta).reshape(len(ACTIONS), N_FEAT)

    def decide(self, s):
        return ACTIONS[int(np.argmax(self.theta @ features(s)))]


def cem(fitness, iters=25, pop=24, elite=6, seed=0, log=print):
    """Cross-entropy method over the linear policy's weights. fitness(theta, it) -> float."""
    rng = np.random.default_rng(seed)
    mu, sd = np.zeros(len(ACTIONS) * N_FEAT), np.ones(len(ACTIONS) * N_FEAT)
    mu[0] = 1.0                                       # start by preferring to move
    best = (-1e9, mu.copy())
    for it in range(iters):
        cand = mu + sd * rng.normal(size=(pop, len(mu)))
        f = np.array([fitness(c, it) for c in cand])
        top = cand[np.argsort(-f)[:elite]]
        mu, sd = top.mean(0), top.std(0) + 0.05
        if f.max() > best[0]:
            best = (float(f.max()), cand[int(np.argmax(f))].copy())
        log(f"  CEM {it + 1}/{iters}: best {f.max():.2f}, mean {f.mean():.2f}")
    return mu, best
