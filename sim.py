"""Run a creature through a life of several minutes, score it, and record it for the viewer.

A life is several 60 s episodes in new forests. What the creature has learned about the wobble is
carried from one episode to the next; everything else starts fresh.

Score: a CATCH is being within 1.2 of the spot where the balloon comes out of a tree, at the moment
it comes out. Tracking: share of the time the balloon is in the open and the creature is under it.
"""

import numpy as np

from world import World, EPISODE, DT
from mind import Creature

CATCH = 1.2


def episode(ctrl, seed, lesson, memory=True, record=False):
    world = World(seed)
    rng = np.random.default_rng(seed + 7777)
    me = Creature(world.trees, memory=memory, lesson=lesson)
    cx, acts, frames = [], [], []
    surprises, after = [], []
    for k in range(EPISODE):
        obs = world.observe(rng)
        me.perceive(obs)
        s = me.signals()
        a = ctrl.decide(s)
        if a == "move":
            mv, gaze = me.move(), dict(where="present", center=0.0, width=0.0, what="move")
        else:
            mv, gaze = 0.0, me.think(a)
        if me.surprise_kind:
            surprises.append(k)
        if record:
            tr = world.truth()
            o = me.occ
            frames.append(dict(
                t=round(world.t, 1), bx=round(tr["x"], 3), by=round(tr["y"], 3), hidden=tr["hidden"],
                wobble=tr["wobble"], cx=round(world.cx, 3), act=a, gaze=gaze,
                belief=None if me.x is None else [round(me.x, 2), round(me.sigma, 2)],
                plan=None if not me.plan or me.plan["target"] is None else [round(me.plan["target"], 2),
                                                                          round(me.plan["t"] - me.t, 2)],
                expect=None if o is None else dict(kind=o["kind"], x=round(o["x_e"], 2), t=round(o["t_e"] - me.t, 2)),
                surprise=me.surprise_kind, seen=obs["seen"],
                p_rev=[round(me.p_reverse(False), 2), round(me.p_reverse(True), 2)],
                lesson=me.lesson_learned()))
        world.step(mv)
        cx.append(world.cx)
        acts.append(a)
    cx = np.array(cx)
    ev = world.events
    caught = [abs(cx[e["tick"]] - e["x"]) <= CATCH for e in ev]
    by = {}
    for e, c in zip(ev, caught):
        by.setdefault(e["kind"], []).append(c)
    acts = np.array(acts)
    # after a surprise, does it look back within 3 s?
    looked = [bool((acts[k:k + 30] == "remember").any()) for k in surprises]
    res = dict(catches=int(sum(caught)), emergences=len(ev), by_kind={k: [int(sum(v)), len(v)] for k, v in by.items()},
               think=float(np.mean(acts != "move")), remember=float(np.mean(acts == "remember")),
               imagine=float(np.mean(acts == "imagine")), surprises=len(surprises),
               looked_back=float(np.mean(looked)) if looked else float("nan"),
               reviews=sum(o["reviewed"] for o in me.occlusions),
               lesson=bool(me.lesson_learned()),
               anticipated=sum(1 for o in me.occlusions if o["kind"] == "reverse" and o["outcome"] == "reversed"),
               false_reverse=sum(1 for o in me.occlusions if o["kind"] == "reverse" and o["outcome"] != "reversed"))
    res["acts"] = list(acts)
    if record:
        res["frames"] = frames
        res["trees"] = world.trees
    return res


def life(make_ctrl, seed, episodes=5, memory=True, record=()):
    lesson = {"w": [0, 0], "n": [0, 0]}
    out = []
    for e in range(episodes):
        out.append(episode(make_ctrl(), seed * 100 + e, lesson, memory, record=e in record))
    return out
