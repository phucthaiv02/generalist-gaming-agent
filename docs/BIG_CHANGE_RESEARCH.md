# A big change instead of small tweaks: research notes (2026-12-14)

Five measured versions (A-E) moved the true score on the 4 sample games between 0.239 and 0.308, and every
change after A measured lower than A. The SD of one version's mean (4 games x 2 plays) is about 0.03, so no
small change can be confirmed or rejected this way. This note collects what the competition's public work
and our own logs say, then proposes one large change and the measurement it needs.

## 1. What the evidence says

### 1.1 The public leaderboard gap is mostly sample-game solvers, not general play
* The 0.37-0.43 public notebooks route the 4 sample games to scripted per-game solvers (Tong Hui Kang's
  "GGA Public Solver"). The 0.429 notebook measured: Gemma 31B + start step 0.138/0.142 on the board, the
  same plus the sample solvers 0.317. The solvers alone add ~0.18 (4 of 16 public games).
* The private board is 16 hidden games: no sample games, so solvers are worth nothing there.
* Rough split of our board score (assumption: hidden-game mean = (board - 4/16 x sample mean) x 16/12):
  ours 0.198 with a sample mean ~0.28 -> hidden mean ~0.17. A 0.37 public stack with solvers scoring ~0.8 on
  the samples -> hidden mean ~0.23. So the real gap on unseen games is ~0.06, inside two board draws of
  noise (identical code: 0.406 vs 0.371, 0.319 vs 0.389; per-submission noise ~+-0.035).
* Conclusion: copying public tricks will not move the private score much; what matters is general play.

### 1.2 Reply latency is what costs most in real-time games
* 0.429 notebook: a *perfect* scripted Off Line player scores 0.825 with no delay, 0.259 with 0.4 s delay
  and 0.118 with 1.25 s delay.
* Our actor answers in ~0.2-0.4 s, the coach in 4-12 s (p50). Only code running every 200 ms with no model in
  the loop (a controller) can approach the zero-delay curve.
* AutoPILOT (Zhao et al. 2026; 120 browser games): model-written controllers send 98% of the steps in hostile
  real-time games and 89% in benign ones; removing them drops hostile real-time success 62.5% -> 50.8%.

### 1.3 Our controllers fail on reliability, not on the idea
* Controller versions per 10-minute game (D/E): Off Line 22-26, Asteroid 10-19. The coach writes pixel code
  from screenshots, cannot test it, and learns that it is broken from a 20-s live trial (deaths included).
* Run analysis (docs/RUN2_ANALYSIS.md): Asteroid time went into debugging player detection and colour
  filters; Off Line used a wrong dodge model; Blarglike lacked a grid map and path planning.
* A (no controller versions; Off Line played by coach + actor for the first 250-310 s) is still our best
  Off Line run (107 points vs 33-80 for B-E).

### 1.4 Getting the game running is a large, generic lever
* 0.429 notebook: a code-only start step (clicks through title screens before the model plays) gave +0.18
  capped mean on 11 jam games (small Gemma, 2 min, 2 repeats).
* GGA Open Jam Games test set (54 js13k games with score readers): 21 of 54 games were never scored by
  random input or simple fixed policies, mostly because they need a start key or button.
* Counter-evidence to respect: reflexes that override a healthy model cost -0.06 on the board, and a
  game-over detector + restart cost ~-0.15 (false positives on slow or puzzle games). Restarts and overrides
  must be gated by evidence, not timers.

### 1.5 Exact replay is not generally available
* gga/lockstep.py runs every page on a virtual clock; gga/browser.py seeds Math.random and crypto once per
  document. A restart inside the page does *not* reseed, so replaying an input prefix after a game over
  reproduces the old run only where the game regenerates its world deterministically (the host changed Off
  Line to do exactly that). Go-Explore-style replay is therefore a per-game opportunity the agent would have
  to detect, not a foundation.

### 1.6 Our measurement is the bottleneck for everything else
* 4 games, one of them (Cavebots, 0.59-0.95) dominating the mean. Paired differences on many games are
  needed. The Open Jam test set gives 25 non-trivial scored games + 21 "never started" games, in the host's
  games.json format, playable offline in the same harness, 2 minutes each.

## 2. Proposal: objective-programmed control ("Harness v2")

Change the coach's job from *writing controller code* to *choosing an objective*, and move perception, the
action model and the moment-to-moment decisions into tested harness code that runs every 200 ms.

```
frame --> perception (harness) --> object table: id, colour class, box, velocity, "self", camera motion
                                      |
coach (LLM, every few s) --> OBJECTIVE spec (small JSON)     action model (learned from probes + play)
                                      |                              |
                                      v                              v
                          generic planner (harness, every 200 ms): simulate each candidate input over
                          a short horizon, score it with the objective, send the best
```

### 2.1 Pieces
1. **Object table** (extends perception.Tracker): connected components per colour class, tracked with ids and
   velocities; "self" = the object whose motion follows the inputs (EffectLearner); camera mode when the scene
   moves instead (self fixed on screen, world velocity = -camera).
2. **Action model** (extends effects.py): for each input, the self displacement per step *or* the velocity
   change per step (pick the model with the lower fit error, which covers both direct and momentum control);
   grid step size for turn-based games; which keys fire, jump or select.
3. **Objective spec** written by the coach, e.g.
   `{"mode":"steer","self":"auto","avoid":["class 3"],"seek":["class 5"],"stay_on":null,"fire":null}`
   (classes are the object table's own ids; which ones to avoid or seek is decided in the game, see 2.4).
   Modes: `steer` (dodge / collect / follow a track), `shoot` (steer + aim the pointer or face the nearest
   target + fire when aligned), `grid` (BFS on the learned grid to the nearest seek cell, walls = cells a move
   failed into or classes marked wall), `click` (priority list of click targets with a cadence), `hold`
   (open-loop program, the current behaviour), `code` (today's model-written controller, kept as an escape
   hatch).
4. **Generic planner**: enumerate the candidate inputs (each learned key, key pairs, none), roll the action
   model forward 0.4-1.0 s, move the other objects at constant velocity, score = seek gain - avoid risk -
   off-region penalty - wall bumps; pick the best; re-plan every step. No model call in the loop.
5. **Coach loop**: unchanged shape (stateful conversation, screenshots, score readings) but it answers with a
   spec, which is 50-200 tokens instead of 1000-1800 tokens of code. It sees a one-line plan trace ("avoided 3
   orange, 1 hit, on green 82%") and the score trend, and edits the spec. Specs are versioned like controllers
   today and fall back the same way.

### 2.2 Why it should beat noise, not just tweak
* It attacks the measured failure (broken, untested pixel code; 10-26 rewrites per game) with code that is
  written once and unit-tested on mock games, while keeping the zero-delay play that 1.2 says matters most.
* A spec is short, so coach replies get faster (fewer completion tokens), and the coach spends its reasoning
  on rules and goals instead of numpy.
* It is game-agnostic: nothing in it names a game; roles are colour classes the coach reads off the screen.

### 2.3 Risks and limits
* Perception: many-coloured sprites, gradients and textured backgrounds break colour-class segmentation.
  Mitigation: classes from the effect learner and motion, not only colour; `code` mode stays available.
* Rotation/thrust ships and physics platformers fit neither action model well; they stay on `hold`/`code`.
* Puzzle, strategy and card games gain little; they keep today's coach + actor path.
* Build cost: ~1.5-2k lines plus tests; about a week of focused work before the first comparison.

### 2.4 What keeps this from becoming a solver
A solver carries knowledge of one game (its rules, sprites, positions, what to do), written by someone who
has seen it. The line kept here: the harness may hold abilities that apply to any game (find objects, learn
what each input does, predict motion, avoid / approach / path-find), never facts about a particular game.
* No game names, colours, coordinates or rules anywhere in the code; game facts (which object is "self",
  which classes hurt or help, which mode) are decided at run time from the brief and from what is observed.
  Prefer evidence over priors: a class whose contact is followed by a score or health drop becomes "avoid",
  one followed by a gain becomes "seek"; the coach can override.
* The mode list is a human prior about game *kinds*, which is the grey zone. To keep it from being a disguised
  solver for the 4 samples, modes and planner settings are designed and tuned only on the Open Jam games
  (different games); the 4 sample games stay held out and are only measured, never used to tune.
* Test for every piece: would it be written the same way for a game invented tomorrow?

## 3. Measurement that has to come first
1. Add the Open Jam test set as a notebook input; extend local_eval to play its games through our harness with
   its score readers, 2 minutes each, two browsers sharing one SGLang server (~25 non-trivial games + the 21
   unstarted ones ~= 50-60 min per pass on the RTX Pro 6000).
2. Report per game: normalised score, "started" (raw > idle) and time to first score change; compare versions
   on *paired* per-game differences (sign test / mean of differences), plus the 4 sample games at 10 minutes.
3. Baselines to run once: A, E, and A with controllers disabled, so v2 is judged against the best measured
   agent and against "no controller at all".

## 4. Order of work
1. Jam benchmark in local_eval (prerequisite; also tells us how often we fail to start a game at all).
2. Object table + action model on mock games (tests), then `steer` and `grid` modes and the spec protocol.
3. Measure v2 vs A on jam + samples. Keep only if the paired gain is clear.
4. Then `shoot` and `click`, and a gated start step if (1) shows unstarted games are common.
5. Later, optional: detect deterministic attempts (identical frames after identical inputs) and only then try
   replaying the best run's prefix.

## Sources
* Kaggle discussion 766295 (copy variance, reflexes and restart detector hurt, startup times)
* Kaggle discussion 766900 (Planto, game-agnostic APC, dual-brain baseline ~0.36, 0.035 spread)
* Notebook ozertuu/gga-agent-0-429 "Measured (2026-11-25)" table (solvers, start step, latency curve)
* Notebook kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor (stack composition, sample solvers)
* Dataset alexchilton/gga-open-jam-games-test-set (54 games, readers, 21 unstarted)
* AutoPILOT project page, autopilot-harness.github.io (controllers' share of steps, ablations)
* Competition data: gga/lockstep.py and gga/browser.py docstrings (virtual clock, per-document seeding)
* Our runs: Kaggle Versions 10-15 summaries (controller versions, coach latency and tokens)
