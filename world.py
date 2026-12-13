"""The world: a sky above a strip of ground, a few trees, one balloon, one small creature.

Everything here is GROUND TRUTH. The creature never reads this module's state directly; it gets
only what world.observe() returns: the balloon when it is in the open and within the creature's
view, with a little noise, and the tree map (trees are in plain sight).

The balloon drifts left or right and bounces off the ends. Behind a tree it may break the pattern:
    reverse   turns back and comes out where it went in       (p = 0.25)
    stop      waits 2-4 s inside, then goes on                 (p = 0.15)
    pass      comes out the far side on time                   (otherwise)
Every reversal is announced, about a second before the balloon reaches the tree, by a quick small
wobble in height. Some passes wobble too (false alarms, p = 0.10 of passes). Nothing else announces
anything. A creature can only learn what the wobble means by looking back at it after being fooled.
"""

import math
import numpy as np

W = 20.0          # length of the world
DT = 0.1          # one tick = 0.1 s
SPEED = 1.25      # balloon
CREATURE = 1.0    # creature's top speed: slower than the balloon, so chasing loses and waiting wins
VIEW = 8.0        # the creature sees this far either way
TREE_W = 3.0
HEIGHT = 5.0
P_REVERSE, P_STOP, P_FALSE_WOBBLE = 0.25, 0.15, 0.10
WOBBLE_S = 1.2    # wobble lasts this long, ending at the tree
EPISODE = 600     # ticks (60 s)


def make_trees(rng, n=3):
    while True:
        c = np.sort(rng.uniform(3.5, W - 3.5, n))
        if np.all(np.diff(c) > 5.0):
            return [(float(x - TREE_W / 2), float(x + TREE_W / 2)) for x in c]


class World:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.trees = make_trees(self.rng)
        self.t = 0.0
        self.tick = 0
        while True:
            self.x = float(self.rng.uniform(1.0, W - 1.0))
            if self.tree_at(self.x) is None:
                break
        self.v = SPEED * float(self.rng.choice([-1.0, 1.0]))
        self.cx = float(self.rng.uniform(1.0, W - 1.0))
        self.phase = float(self.rng.uniform(0, 2 * math.pi))
        self.fate = {}            # tree index -> decided fate for the coming visit
        self.wobble_until = -1.0
        self.stop_left = 0.0
        self.turn_at = None       # x where a reversal happens inside the tree
        self.stop_at = None
        self.hidden_in = None     # tree the balloon is behind, if any
        self.entered = None       # (tree, side, t) of the current visit
        self.events = []          # emergences: dict(t, x, tree, kind, side_in, side_out)

    # -------------------------------------------------------------- geometry
    def tree_at(self, x):
        for i, (a, b) in enumerate(self.trees):
            if a <= x <= b:
                return i
        return None

    def tree_ahead(self):
        best = None
        for i, (a, b) in enumerate(self.trees):
            edge = a if self.v > 0 else b
            d = (edge - self.x) * np.sign(self.v)
            if d > 0 and (best is None or d < best[1]):
                best = (i, d)
        return best

    def y(self):
        y = HEIGHT + 0.1 * math.sin(2 * math.pi * self.t / 4.0 + self.phase)
        if self.t < self.wobble_until:
            y += 0.25 * math.sin(2 * math.pi * 3.0 * self.t)
        return y

    # -------------------------------------------------------------- dynamics
    def step(self, creature_move):
        """Advance one tick. creature_move: desired displacement this tick (clipped to top speed)."""
        m = max(-CREATURE * DT, min(CREATURE * DT, creature_move))
        self.cx = min(W, max(0.0, self.cx + m))

        ahead = self.tree_ahead()
        if ahead is not None and self.hidden_in is None:
            i, d = ahead
            if d < SPEED * WOBBLE_S and i not in self.fate:
                u = self.rng.uniform()
                fate = "reverse" if u < P_REVERSE else "stop" if u < P_REVERSE + P_STOP else "pass"
                self.fate[i] = fate
                if fate == "reverse" or (fate == "pass" and self.rng.uniform() < P_FALSE_WOBBLE):
                    self.wobble_until = self.t + d / SPEED

        if self.stop_left > 0:
            self.stop_left -= DT
        else:
            self.x += self.v * DT
        if self.x < 0.5 or self.x > W - 0.5:
            self.v = -self.v
            self.x = min(W - 0.5, max(0.5, self.x))
            if self.hidden_in is None:                 # turned back before reaching the tree
                self.fate.clear()

        tree = self.tree_at(self.x)
        if tree is not None and self.hidden_in is None:           # going in
            a, b = self.trees[tree]
            side = "left" if self.v > 0 else "right"
            self.hidden_in, self.entered = tree, (tree, side, self.t)
            fate = self.fate.get(tree, "pass")
            depth = self.rng.uniform(0.2, 0.8) * (b - a)
            if fate == "reverse":
                self.turn_at = a + depth if self.v > 0 else b - depth
            elif fate == "stop":
                self.stop_at = a + depth if self.v > 0 else b - depth
        if self.hidden_in is not None:
            if self.turn_at is not None and (self.x - self.turn_at) * np.sign(self.v) >= 0:
                self.v, self.turn_at = -self.v, None
            if self.stop_at is not None and (self.x - self.stop_at) * np.sign(self.v) >= 0:
                self.stop_left, self.stop_at = float(self.rng.uniform(2.0, 4.0)), None
            if tree is None:                                        # coming out
                t_in, side_in, t0 = self.entered
                side_out = "right" if self.v > 0 else "left"
                kind = self.fate.pop(t_in, "pass")
                self.events.append(dict(t=self.t, tick=self.tick, x=self.x, tree=t_in, kind=kind,
                                        side_in=side_in, side_out=side_out, hidden_for=self.t - t0))
                self.hidden_in = self.entered = None

        self.t += DT
        self.tick += 1

    def observe(self, rng):
        """What the creature gets: the balloon only if in the open and within view, with noise."""
        seen = self.hidden_in is None and abs(self.x - self.cx) <= VIEW
        return dict(t=self.t, cx=self.cx, seen=bool(seen),
                    x=float(self.x + rng.normal(0, 0.05)) if seen else None,
                    y=float(self.y() + rng.normal(0, 0.03)) if seen else None)

    def truth(self):
        """For the viewer and the score only."""
        return dict(x=self.x, y=self.y(), hidden=self.hidden_in is not None, cx=self.cx,
                    wobble=self.t < self.wobble_until)
