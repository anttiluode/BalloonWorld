"""The creature's mind: present, past and future, and an inner eye that moves between them.

PRESENT  what it sees this tick (world.observe), encoded into an internal vector z.
PAST     a rolling archive of its own internal vectors, 30 s deep. Not the world's history: its
         own representations of what it saw. The archive is all it has of the past.
FUTURE   predictions it builds by imagining: rolling its belief forward past the trees.

The inner eye looks at one of the three at a time. On the past it has a centre in time and a width:
a wide glance blends many moments, a narrow one reads single moments. Every look inward costs one
tick, and the world keeps moving while the creature looks: the balloon does not wait.

The representation is an interface (Encoder.encode / Encoder.read). VectorEncoder uses plain
Fourier features; a Qwen encoder would put residual states in the archive and read blends back with
a Patchscope (ConceptEye's qwen.py), and nothing else in this file would change.

The creature never touches world state. Its belief is built only from observations.
"""

import math
import numpy as np

from world import W, DT, CREATURE, VIEW, HEIGHT, SPEED

ARCHIVE = 300          # 30 s of past
WOBBLE_T = 0.15        # mean |second difference| of height that counts as "jittery"
REVIEW_GLIMPSES = (-1.75, -1.25, -0.75, -0.25)   # seconds before the balloon went in
HORIZON = 8.0          # how far ahead imagination runs (s)


class VectorEncoder:
    """Internal vector of one moment: is the balloon seen, where (Fourier), how high, where am I."""
    K = 3

    def __init__(self):
        self.dim = 1 + 2 * self.K + 2 + 2

    def encode(self, obs):
        z = np.zeros(self.dim)
        a = 2 * math.pi * obs["cx"] / W
        z[-2:] = math.cos(a), math.sin(a)
        if obs["seen"]:
            z[0] = 1.0
            p = 2 * math.pi * obs["x"] / W
            for k in range(1, self.K + 1):
                z[2 * k - 1], z[2 * k] = math.cos(k * p), math.sin(k * p)
            h = 4.0 * (obs["y"] - HEIGHT)
            z[1 + 2 * self.K], z[2 + 2 * self.K] = h, h * h
        return z

    def read(self, z):
        """Read a vector back (exact for one moment, a blur for a blend)."""
        s = float(z[0])
        if s < 0.3:
            return dict(seen=s, x=None, y=None)
        x = (math.atan2(z[2], z[1]) / (2 * math.pi) * W) % W
        return dict(seen=s, x=x, y=float(z[1 + 2 * self.K] / s / 4.0 + HEIGHT))


class Archive:
    def __init__(self, dim, size=ARCHIVE):
        self.Z = np.zeros((size, dim))
        self.T = np.full(size, -1e9)
        self.n, self.size = 0, size

    def add(self, t, z):
        i = self.n % self.size
        self.Z[i], self.T[i] = z, t
        self.n += 1

    def window(self, a, b):
        m = (self.T >= a - 1e-9) & (self.T <= b + 1e-9)
        order = np.argsort(self.T[m])
        return self.T[m][order], self.Z[m][order]

    def glimpse(self, center, width):
        """Blend of moments around `center` (Gaussian in time). Returns weights' times and the blend."""
        m = self.T > -1e8
        w = np.exp(-0.5 * ((self.T[m] - center) / max(width, 1e-3)) ** 2)
        if w.sum() < 1e-9:
            return None
        return (w @ self.Z[m]) / w.sum()


def jitter(enc, times, Z):
    """Mean |second difference| of the height read from consecutive single moments."""
    ys = [(t, enc.read(z)) for t, z in zip(times, Z)]
    out = []
    for (t0, a), (t1, b), (t2, c) in zip(ys, ys[1:], ys[2:]):
        if a["y"] is None or b["y"] is None or c["y"] is None:
            continue
        if abs(t2 - t0 - 2 * DT) > 1e-6:
            continue
        out.append(abs(c["y"] - 2 * b["y"] + a["y"]))
    return float(np.mean(out)) if out else None


def tree_of(trees, x):
    for i, (a, b) in enumerate(trees):
        if a <= x <= b:
            return i
    return None


class Creature:
    def __init__(self, trees, encoder=None, memory=True, lesson=None):
        self.trees = trees
        self.enc = encoder or VectorEncoder()
        self.archive = Archive(self.enc.dim)
        self.memory = memory                  # False: remembering is impossible (ablation)
        self.lesson = lesson if lesson is not None else {"w": [0, 0], "n": [0, 0]}   # carried across a life
        self.t, self.cx = 0.0, 0.0
        # belief (built from observations only)
        self.x, self.v, self.sigma = None, 0.0, 10.0
        self.seen, self.prev_seen_x = False, None
        self.occ = None                       # the occlusion the creature believes is going on
        self.occlusions = []                  # finished ones: entry, outcome, surprise, reviewed, wobble
        self.missing = 0
        self.plan = None
        self.queue = []                       # steps of a thought in progress: ("glance"|"rollout"|"review", ...)
        self.surprise, self.surprise_kind = 0.0, None
        self.log = {}

    # ================================================================ perception (free)
    def perceive(self, obs):
        self.t, self.cx = obs["t"], obs["cx"]
        self.archive.add(self.t, self.enc.encode(obs))
        self.surprise *= 0.85
        self.surprise_kind = None
        if obs["seen"]:
            self._seen(obs)
        else:
            self._unseen()
        self.seen = obs["seen"]

    def _surprise(self, kind):
        self.surprise, self.surprise_kind = 1.0, kind
        if self.occ is not None:
            self.occ["surprise"] = True

    def _seen(self, obs):
        x = obs["x"]
        if self.occ is not None:                                  # it came out
            o = self.occ
            if abs(x - o["x_e"]) > 2.0:
                self._surprise("mismatch")
            a, b = self.trees[o["tree"]]
            entry_edge = a if o["side"] == "left" else b
            far_edge = b if o["side"] == "left" else a
            if abs(x - entry_edge) < 1.0:
                o["outcome"] = "reversed"
            elif abs(x - far_edge) < 1.0:
                o["outcome"] = "late" if self.t - o["t_in"] > 1.6 * (b - a) / SPEED else "pass"
            else:
                o["outcome"] = "unknown"
            o["t_out"] = self.t
            self.occlusions.append(o)
            self.occ = None
            c = (a + b) / 2
            self.v = math.copysign(SPEED, x - c)
        elif self.seen and self.prev_seen_x is not None:
            v = (x - self.prev_seen_x) / DT
            self.v = 0.7 * self.v + 0.3 * v if self.v else v
        elif self.x is not None and abs(x - self.x) > 2.0:
            self._surprise("mismatch")
        self.x, self.sigma, self.missing = x, 0.1, 0
        self.prev_seen_x = x

    def _unseen(self):
        if self.x is None:
            return
        if self.seen and self.occ is None:                        # just lost sight of it
            i = tree_of(self.trees, self.x + self.v * DT * 3)
            if i is not None and self.v != 0:
                a, b = self.trees[i]
                side = "left" if self.v > 0 else "right"
                self.occ = dict(tree=i, side=side, t_in=self.t, surprise=False, reviewed=False, wobble=None,
                                outcome=None, kind="pass", x_e=b if side == "left" else a,
                                t_e=self.t + (b - a) / abs(self.v), guess="default")
        self.prev_seen_x = None
        if self.occ is not None:                                  # behind a tree: follow the expectation
            o = self.occ
            a, b = self.trees[o["tree"]]
            if self.t < o["t_e"]:
                self.x = (a + b) / 2
                self.sigma = min(10.0, self.sigma + 0.03)
            else:
                self.x = o["x_e"]
                if self.t > o["t_e"] + 0.8 and abs(o["x_e"] - self.cx) < VIEW - 0.5 and not o.get("missed"):
                    o["missed"] = True                            # expected, and it is not there
                    self._surprise("missing")
                    far = b if o["side"] == "left" else a                 # most likely: it stopped
                    o["kind"], o["x_e"], o["t_e"] = "late", far, self.t + 2.0
                    self.sigma = 2.5
            return
        self.x += self.v * DT
        if self.x < 0.5 or self.x > W - 0.5:
            self.v = -self.v
            self.x = min(W - 0.5, max(0.5, self.x))
        self.sigma = min(10.0, self.sigma + 0.05)
        if abs(self.x - self.cx) < VIEW - 0.5 and tree_of(self.trees, self.x) is None:
            self.missing += 1
            if self.missing == 6:                                 # should be visible, is not
                self._surprise("missing")
                self.sigma = 5.0
        else:
            self.missing = 0

    # ================================================================ the lesson
    def p_reverse(self, wobble):
        k = 1 if wobble else 0
        return (self.lesson["w"][k] + 0.5) / (self.lesson["n"][k] + 1.0)

    def lesson_learned(self):
        return self.lesson["n"][1] >= 2 and self.p_reverse(True) - self.p_reverse(False) > 0.3

    # ================================================================ thoughts
    def reviewable(self, surprised_only=True):
        if not self.memory:
            return []
        return [o for o in self.occlusions if not o["reviewed"] and o["outcome"] in ("reversed", "pass", "late")
                and (o["surprise"] or not surprised_only) and o["t_in"] - 2.0 > self.t - ARCHIVE * DT]

    def _start(self, kind):
        if kind == "remember":
            todo = self.reviewable(True) or self.reviewable(False)
            if todo:
                o = todo[0]
                self.queue = [("review", o, g) for g in REVIEW_GLIMPSES]
            else:
                self.queue = [("drift",)]
        else:
            steps = []
            if self.memory and self.lesson_learned():
                o = self.occ
                if o is not None and o["guess"] == "default":
                    steps.append(("glance", o))
                elif o is None and self.seen and self._heading_into_tree(3.0) is not None:
                    steps.append(("glance", None))
            self.queue = steps + [("rollout",)]

    def _heading_into_tree(self, within):
        if self.x is None or self.v == 0:
            return None
        for i, (a, b) in enumerate(self.trees):
            edge = a if self.v > 0 else b
            d = (edge - self.x) * math.copysign(1, self.v)
            if 0 < d < within:
                return i
        return None

    def think(self, kind):
        """One tick of looking inward. kind: 'imagine' or 'remember'. Continues a thought of the
        same kind if one is in progress; otherwise starts one. Returns the gaze for the viewer."""
        cur = self.queue[0][0] if self.queue else None
        same = (kind == "remember" and cur in ("review", "drift")) or (kind == "imagine" and cur in ("glance", "rollout"))
        if not same:
            if kind == "remember" and not self.memory:
                return dict(where="past", center=0.0, width=0.0, what="cannot remember")
            self._start(kind)
        step = self.queue.pop(0)
        if step[0] == "review":
            o, g = step[1], step[2]
            center = o["t_in"] + g
            times, Z = self.archive.window(center - 0.25, center + 0.25)
            j = jitter(self.enc, times, Z)
            o.setdefault("jit", []).append(j if j is not None else 0.0)
            if not any(s[0] == "review" for s in self.queue):     # last glimpse: what did it mean?
                o["wobble"] = max(o["jit"]) > WOBBLE_T
                o["reviewed"] = True
                k = 1 if o["wobble"] else 0
                self.lesson["n"][k] += 1
                self.lesson["w"][k] += int(o["outcome"] == "reversed")
            return dict(where="past", center=center - self.t, width=0.25, what=f"review {o['outcome']}",
                        jitter=j)
        if step[0] == "drift":
            return dict(where="past", center=-2.0, width=2.0, what="nothing to review")
        if step[0] == "glance":
            o = step[1]
            end = o["t_in"] if o is not None else self.t
            times, Z = self.archive.window(end - 1.5, end)
            j = jitter(self.enc, times, Z)
            self._pending_wobble = (j is not None and j > WOBBLE_T)
            if o is not None:
                self._apply_wobble(o, self._pending_wobble)
            return dict(where="past", center=end - 0.75 - self.t, width=0.75, what="glance back", jitter=j)
        return self._rollout()

    def _apply_wobble(self, o, wobble):
        a, b = self.trees[o["tree"]]
        if wobble and self.p_reverse(True) > 0.5:
            o["kind"], o["guess"] = "reverse", "lesson"
            o["x_e"] = a if o["side"] == "left" else b
            o["t_e"] = o["t_in"] + (b - a) / SPEED
        else:
            o["guess"] = "lesson"

    def _rollout(self):
        """Imagine forward from the belief until the balloon next comes out of a tree, or meet it."""
        if self.x is None:
            self.plan = None
            return dict(where="future", center=0.0, width=0.0, what="nothing to imagine")
        traj, t, x, v = [], self.t, self.x, self.v
        if abs(v) < 0.1:                                          # no idea which way: assume it drifts on
            v = 0.1 if v >= 0 else -0.1
        events = []
        if self.occ is not None:
            o = self.occ
            events.append((o["t_e"], o["x_e"]))
            t, x = max(self.t, o["t_e"]), o["x_e"]
            a, b = self.trees[o["tree"]]
            v = math.copysign(SPEED, x - (a + b) / 2)
            traj.append((self.t - self.t, (a + b) / 2, True))
        wobble_now = getattr(self, "_pending_wobble", False)
        self._pending_wobble = False
        inside = None
        while t < self.t + HORIZON:
            t += DT
            x += v * DT
            if x < 0.5 or x > W - 0.5:
                v, x = -v, min(W - 0.5, max(0.5, x))
            i = tree_of(self.trees, x)
            if i is not None and inside is None:
                inside = i
                a, b = self.trees[i]
                rev = wobble_now and self.lesson_learned() and self.p_reverse(True) > 0.5
                wobble_now = False
                if rev:                                           # back out where it went in
                    xe, te, vout = (a if v > 0 else b), t + (b - a) / SPEED, -v
                else:
                    xe, te, vout = (b if v > 0 else a), t + (b - a) / max(abs(v), 0.5), v
                traj.append((t - self.t, x, True))
                events.append((te, xe))
                t, x, v = te, xe, vout
                inside = None
                continue
            traj.append((t - self.t, x, False))
        target, t_target = None, None
        for te, xe in events:                                     # wait where it will come out
            if abs(xe - self.cx) <= CREATURE * (te - self.t) + 1.0:
                target, t_target = xe, te
                break
        if target is None:                                        # or meet it in the open
            for dt_, x_, hid in traj:
                if not hid and abs(x_ - self.cx) <= CREATURE * dt_:
                    target, t_target = x_, self.t + dt_
                    break
        if target is None and traj:
            target, t_target = traj[-1][1], self.t + traj[-1][0]
        self.plan = dict(target=target, t=t_target, made=self.t)
        return dict(where="future", center=(t_target - self.t) if t_target else 0.0, width=1.0,
                    what="imagine", traj=[(round(a, 2), round(b, 2)) for a, b, _ in traj[::4]],
                    target=target)

    # ================================================================ acting
    def move(self):
        """Desired displacement this tick: to the plan's waiting place, else after the belief."""
        goal = None
        if self.plan is not None and self.plan["target"] is not None and self.t <= self.plan["t"] + 1.0:
            goal = self.plan["target"]
        elif self.x is not None:
            goal = self.x
        if goal is None:
            return 0.0
        d = goal - self.cx
        return 0.0 if abs(d) < 0.05 else math.copysign(min(abs(d), CREATURE * DT), d)

    # ================================================================ what controllers may know
    def signals(self):
        cur = self.queue[0][0] if self.queue else None
        age = (self.t - self.plan["made"]) / DT if self.plan else 999.0
        return dict(seen=float(self.seen), sigma=self.sigma, surprise=self.surprise,
                    plan_age=age, reviewable=float(bool(self.reviewable(True))),
                    unreviewed=float(bool(self.reviewable(False))),
                    imagining=float(cur in ("glance", "rollout")), remembering=float(cur in ("review", "drift")),
                    lesson=float(self.lesson_learned()),
                    near_tree=float(self._heading_into_tree(3.0) is not None or self.occ is not None))
