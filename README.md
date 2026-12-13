# BalloonWorld

A small creature, a strip of ground, three trees, one balloon. The balloon drifts back and forth.
Behind a tree it sometimes breaks the pattern: it **turns back** (25%), **stops** for 2–4 s (15%),
or goes through on time. Every turn-back is announced about a second earlier by a quick small
**wobble** in height. Some ordinary passes wobble too (10%). Nothing tells the creature what the
wobble means.

The creature is slower than the balloon, so chasing loses. To catch it, the creature has to be
waiting where the balloon will come out. Each tick the creature can do one of three things:

- **move**
- **imagine**: roll its belief forward past the trees to see where the balloon will come out
- **remember**: look back through its own archive of what it saw

Thinking costs a tenth of a second per look, and **the world keeps moving while it thinks**.

Open `index.html` (serve the folder with `python -m http.server`, or turn on GitHub Pages) to watch it.
The top panel is the world; the balloon behind a tree is drawn faded for you, not for the creature.
The middle panel is the inner eye: what the creature saw over the last 10 s, the future it last
imagined, and the band it is looking at right now.

## The mind (`mind.py`)

| | What it is |
|---|---|
| **Present** | This tick's observation: the balloon only if it is in the open and within view, with noise. Encoded into an internal vector |
| **Past** | A rolling 30 s archive of those internal vectors. Not the simulator's history: its own record |
| **Future** | Predictions made by rolling its belief forward past the trees |
| **Inner eye** | Looks at one of the three. On the past it has a centre in time and a width. A narrow look reads single moments; a wide one blends many |

The creature never reads the simulator. Its belief about where the balloon is comes only from what
it has seen. When the balloon is behind a tree, the belief is an expectation ("it should come out
there, in 1.9 s"). When that expectation fails, the creature is **surprised**: either the balloon
came out somewhere else, or it should be visible now and isn't.

**Reinterpreting the past.** After a surprise, the creature can review the archive around the
moment the balloon went in: four narrow looks in the 2 s before the tree, each reading the height
jitter. It records whether there was a wobble and what happened. Once wobbles and turn-backs line
up, it has learned something. From then on, when it imagines, it first glances back at the last
1.5 s. If it sees a wobble, it expects the balloon back where it went in and waits there.

At the time it happens, the wobble means nothing. Only the later failure makes the creature go back
and find it.

**Swapping in Qwen.** The representation is an interface (`Encoder.encode` / `Encoder.read`).
`VectorEncoder` uses plain Fourier features. A Qwen encoder would store residual states from
SihtiSuper or ConceptEye and read blends back with ConceptEye's write-back. Nothing else would change.

## Who decides when to think (`controllers.py`)

- **reflex (motion predictor):** never thinks; walks after its belief.
- **fixed schedule:** imagines every 1 s and reviews its past every 10 s, whatever happens.
- **uncertainty threshold:** reviews after a surprise; imagines when its plan is stale, it is unsure, or the balloon is near a tree.
- **geometric (ecg.json loop):** the archived Homeostatic Coupler loop from `origin/`, unchanged.
  - The square size q becomes how much of its own recent history the creature takes in at once.
  - The four taps read its signals averaged over that window: surprise, uncertainty, plan age and whether there is something to review.
  - Small q means move, middle q means imagine, blind (q ≥ 64) means remember.
- **learned:** a linear policy over the same signals, fitted by the cross-entropy method on training worlds. It is rewarded only for catches.

There are also memory-free versions of three of them, and the geometric loop's decisions replayed
blind from another life.

## Results ([runs/report.md](runs/report.md))

40 test lives × 5 episodes × 60 s, the same worlds for every controller. World parameters were set
on separate development lives, and the learned controller was fitted on separate training lives.

| Controller | Catch rate [95% CI] | Turn-backs caught, episode 1 | Turn-backs caught, episodes 4–5 | Thinking share | Looked back after a surprise | Learned the wobble |
|---|---:|---:|---:|---:|---:|---:|
| reflex | 0.17 [0.16, 0.18] | 0.33 | 0.40 | 0.00 | – | 0% |
| fixed schedule | 0.42 [0.41, 0.44] | 0.29 | 0.57 | 0.16 | 28% | 100% |
| **uncertainty threshold** | **0.42 [0.41, 0.44]** | 0.35 | **0.58** | 0.23 | **90%** | 100% |
| threshold, no memory | 0.39 [0.37, 0.41] | 0.26 | 0.36 | 0.19 | – | 0% |
| learned | 0.42 [0.40, 0.44] | 0.32 | 0.33 | 0.12 | 0% | 0% |
| geometric (ecg.json loop) | 0.33 [0.31, 0.34] | 0.24 | 0.31 | 0.46 | 84% | 100% |
| geometric, no memory | 0.36 [0.34, 0.37] | 0.31 | 0.33 | 0.31 | – | 0% |
| geometric, replayed from another life | 0.32 [0.30, 0.33] | 0.21 | 0.28 | 0.46 | – | 100% |

What it shows:

- **The future changed the significance of the past.** With memory, the threshold creature looks
  back after 90% of its surprises and learns the wobble in every life. Turn-backs caught go from 0.35
  in the first episode to 0.58 in episodes 4–5. Without memory they stay at 0.26 → 0.36. Same worlds,
  same controller; the only difference is whether it can look back. A fixed review schedule learns the
  wobble too (0.57), but it spends its looks without being prompted.
- **Thinking pays.** Every creature that imagines catches more than 2.4 times as often as the reflex
  creature (0.40–0.42 vs 0.17). Waiting where the balloon will come out beats running after it.
- **The learner never discovered remembering.** Rewarded only for catches, the fitted policy matches
  the overall catch rate by imagining well, and it is better at stops (0.79). But it never looks
  back, so it never learns the wobble. Turn-backs are 18% of emergences and the payoff of a review
  arrives episodes later. Rare, delayed credit is exactly the hard case, and plain trial and error did
  not find it here. (Its memory-free version differs because it uses "something surprising has not
  been reviewed" as a cue, even though it never reviews.)
- **The geometric loop is still mostly a clock.** It thinks 46% of the time and catches less (0.33).
  Its decisions replayed blind from another life do almost as well (0.32), and it does better with
  memory switched off (0.36): its blinks spend time remembering that does not pay. It does look back
  after most surprises (84%), but its beat does that, not the surprise.

## Run it

```powershell
cd D:\anttiluode
git clone https://github.com/anttiluode/BalloonWorld.git
cd BalloonWorld
python3.13 -m pip install -r requirements.txt
python3.13 run.py                 # CPU, about 8 minutes; rewrites runs/
python3.13 -m http.server         # then open http://localhost:8000
python3.13 -m unittest -v
```

## What is known

- **Learning when to think, with thinking costing time:** Jensen, Hennequin and Mattar,
  *A recurrent network model of planning explains hippocampal replay and human behavior*, Nature
  Neuroscience 2024. Their agent learned when imagined rollouts were worth the time, in a maze.
- **When to retrieve episodic memories:** Lu, Hasson and Norman, 2022.
- **Moving glimpses:** recurrent attention models (Mnih et al., 2014).
- **A model's own past internal states as memory:** Memorizing Transformers (Wu et al., 2022).

What BalloonWorld adds to those is small and specific:
- **Retrospective credit:** a cue that only becomes meaningful after a later failure, found by
  looking back through the creature's own record.
- **Past, present and future as three separate places** an inner eye can visit, each at a cost, while
  the world moves on.
- **A representation slot** where a frozen language model's states can go later.

## Files

`world.py` (ground truth) · `mind.py` (present, past, future, inner eye, belief, reviews) ·
`controllers.py` · `sim.py` (lives and scoring) · `run.py` (the experiment) · `index.html` (viewer) ·
`origin/` (the original loop, unchanged) · `test_balloon.py`
