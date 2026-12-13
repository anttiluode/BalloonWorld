"""The experiment. CPU, a few minutes.

    python run.py                writes runs/report.md, runs/report.json, runs/learned.json, runs/episodes.json

Seeds: world parameters were set on development lives (seeds 1000-1007). The learned controller is
fitted on training lives (seeds 2000+). Every number in the report comes from 40 fresh test lives
(seeds 5000-5039), 5 episodes of 60 s each, the same worlds for every controller.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np

import controllers as C
import sim

HERE = Path(__file__).parent
TEST = range(5000, 5040)
EPISODES = 5


def train(log=print, iters=30, pop=24, lives=4, episodes=EPISODES):
    def fitness(theta, it):
        seeds = [2000 + 50 * it + j for j in range(lives)]
        eps = [e for s in seeds for e in sim.life(lambda: C.Learned(theta), s, episodes)]
        return sum(e["catches"] for e in eps) / max(1, sum(e["emergences"] for e in eps))
    mu, best = C.cem(fitness, iters=iters, pop=pop, log=log)
    return mu


def boot(values, n=2000, seed=0):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    m = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def rate(eps, kind=None):
    if kind is None:
        a, b = sum(e["catches"] for e in eps), sum(e["emergences"] for e in eps)
    else:
        a = sum(e["by_kind"].get(kind, [0, 0])[0] for e in eps)
        b = sum(e["by_kind"].get(kind, [0, 0])[1] for e in eps)
    return a / b if b else float("nan"), a, b


def evaluate(theta, log=print):
    geo_acts = {}

    def geo_life(s):
        out = sim.life(C.Geometric, s, EPISODES)
        geo_acts[s] = [e["acts"] for e in out]
        return out

    runs = {}
    plan = [("reflex (motion predictor)", lambda s: sim.life(C.Reflex, s, EPISODES)),
            ("fixed schedule", lambda s: sim.life(C.Fixed, s, EPISODES)),
            ("uncertainty threshold", lambda s: sim.life(C.Threshold, s, EPISODES)),
            ("learned", lambda s: sim.life(lambda: C.Learned(theta), s, EPISODES)),
            ("geometric (ecg.json loop)", geo_life),
            ("threshold, no memory", lambda s: sim.life(C.Threshold, s, EPISODES, memory=False)),
            ("learned, no memory", lambda s: sim.life(lambda: C.Learned(theta), s, EPISODES, memory=False)),
            ("geometric, no memory", lambda s: sim.life(C.Geometric, s, EPISODES, memory=False))]
    for name, fn in plan:
        t0 = time.time()
        runs[name] = [fn(s) for s in TEST]
        log(f"  {name}: {time.time() - t0:.1f}s")
    order = list(TEST)
    replay = []
    for j, s in enumerate(order):                       # each life gets the NEXT life's geometric decisions
        donor = geo_acts[order[(j + 1) % len(order)]]
        lesson = {"w": [0, 0], "n": [0, 0]}
        replay.append([sim.episode(C.Replay(donor[e], "replay"), s * 100 + e, lesson) for e in range(EPISODES)])
    runs["geometric decisions replayed from another life"] = replay
    return runs


def summarize(runs):
    rows, data = [], {}
    for name, lives in runs.items():
        eps = [e for l in lives for e in l]
        per_life = [rate(l)[0] for l in lives]
        early = [l[0] for l in lives]
        late = [e for l in lives for e in l[3:]]
        d = dict(catch=boot(per_life), catch_all=rate(eps), pass_=rate(eps, "pass"), stop=rate(eps, "stop"),
                 reverse_early=rate(early, "reverse"), reverse_late=rate(late, "reverse"),
                 think=float(np.mean([e["think"] for e in eps])), remember=float(np.mean([e["remember"] for e in eps])),
                 looked_back=float(np.nanmean([e["looked_back"] for e in eps])),
                 lesson=float(np.mean([l[-1]["lesson"] for l in lives])),
                 anticipated=int(sum(e["anticipated"] for e in eps)), false_reverse=int(sum(e["false_reverse"] for e in eps)))
        data[name] = d
        f = lambda r: f"{r[0]:.2f} ({r[1]}/{r[2]})"  # noqa: E731
        rows.append(f"|{name}|{d['catch'][0]:.2f} [{d['catch'][1]:.2f}, {d['catch'][2]:.2f}]|{f(d['pass_'])}|"
                    f"{f(d['stop'])}|{f(d['reverse_early'])}|{f(d['reverse_late'])}|{d['think']:.2f}|"
                    f"{d['remember']:.3f}|{d['looked_back']:.2f}|{d['lesson']:.2f}|{d['anticipated']} / {d['false_reverse']}|")
    head = ["|Controller|Catch rate [95% CI over lives]|Pass|Stop|Reversal, episode 1|Reversal, episodes 4-5|"
            "Thinking share|Remembering share|Looked back after surprise|Learned the wobble|Reversals foreseen / false|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    return head + rows, data


def record(theta, out):
    """A few episodes tick by tick for the viewer: same test life, different minds."""
    s = TEST[0]
    shows = []
    for name, mk, eps in [("uncertainty threshold", C.Threshold, (0, 4)), ("learned", lambda: C.Learned(theta), (4,)),
                          ("geometric (ecg.json loop)", C.Geometric, (4,)), ("reflex (motion predictor)", C.Reflex, (0,)),
                          ("threshold, no memory", C.Threshold, (4,))]:
        mem = "no memory" not in name
        lv = sim.life(mk, s, EPISODES, memory=mem, record=eps)
        for e in eps:
            r = lv[e]
            shows.append(dict(name=f"{name}, episode {e + 1}", trees=r["trees"], frames=r["frames"],
                              catches=r["catches"], emergences=r["emergences"]))
    (out / "episodes.json").write_text(json.dumps(shows, separators=(",", ":"),
                                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def main(out=HERE / "runs", log=print, iters=30):
    out.mkdir(parents=True, exist_ok=True)
    log("training the learned controller (CEM) ...")
    theta = train(log, iters=iters)
    (out / "learned.json").write_text(json.dumps(dict(theta=theta.tolist(), actions=C.ACTIONS)))
    log("evaluating on 40 test lives ...")
    runs = evaluate(theta, log)
    lines, data = summarize(runs)
    report = ["# BalloonWorld: first run", "",
              "40 test lives x 5 episodes x 60 s, identical worlds for every controller. A catch is being within "
              "1.2 of the spot where the balloon comes out of a tree at the moment it comes out. Reversals are "
              "always announced by a wobble about a second before the tree; 10% of passes wobble too.", ""] + lines
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(data, indent=1))
    log("\n".join(report))
    record(theta, out)
    log(f"wrote {out}")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "runs")
    p.add_argument("--iters", type=int, default=30)
    a = p.parse_args()
    main(a.out, iters=a.iters)
