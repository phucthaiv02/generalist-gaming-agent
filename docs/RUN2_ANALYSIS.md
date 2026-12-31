# Run 2 (Kaggle Version 6, code fabc576): what the traces show

4 sample games × 2 plays, 10 min each. Estimated score (best number the coach read, normalised with
games.json): Cavebots 0.91 / 0.54, Asteroid Capitalist 0.23 / 0.39, Off Line 0.09 / 0.06, Blarglike 0.006 / 0.006,
mean ≈ 0.28. That is about the same as runs 3 and 4 of the old code; the two plays of one game differ more than
the old and new code do.

## 1. Known screens were never recognised
No scene change was registered in any of the 8 games. Scene detection needs a mean thumbnail change above 0.22,
but the largest change after the first frame was 0.195:

| transition | mean change | share of changed pixels |
|---|---|---|
| Cavebots Defeat → menu → game | 0.17–0.19 | 0.89–0.94 |
| Blarglike map ↔ dark screen | 0.15–0.19 | 0.67–0.79 |
| Off Line game → "press space to start" | 0.03 | 0.14 |
| normal play (median between frames 2 s apart) | 0.00–0.03 | 0.00–0.07 |

Fix: a separate *transition* signal that the known-screen memory uses. A transition is either a scene, or more
than 50% of the pixels changing, or at least 10% of the pixels changing when that is more than 4 times the usual
share of the last ~10 s. Stillness and screen matching are now measured as a share of changed pixels. Replayed on
the saved frames, the new signal fires on Cavebots' menu and defeat screens, Off Line's title and Blarglike's dark
screen, and almost never in Asteroid Capitalist (a busy clicker).

Cavebots lost about 43 s of 600 on the menu and defeat screens (20 s before the first game, then about 7 s and
16 s after deaths). After a death the known-screen memory should now cut that to about 1–2 s.

## 2. Controllers were replaced too often
Off Line went through 26–29 controller versions per game, each playing 5–30 s. In Asteroid Capitalist,
version 7 played 342 s and reached $1310, and was then replaced by five shorter versions that all did worse.
The prompt's "judge a version on ~30 s" was ignored.

Fix (enforced by the harness, not the prompt): new code waits until the running version has played 20 s,
unless that version has stopped. If the coach sends more code in the meantime, the latest code is the one that
starts. A later `keep`, `none` or `revert` cancels the queued code.

## 3. Off Line: short runs, not menus
The title screen was seen 190–257 times, but for only 0.2–0.4 s each time, about 56–79 s in total. The loss
comes from runs of a few seconds (scores 2–93 against a reference of 781), which is a play-quality problem and
not menu time.

## 4. Proxy score was missing
`scoring_of` found no `reference` key in games.json. It now searches any key name containing ref, human or target
(and floor, idle or baseline for the floor). If that fails, it falls back to a built-in table of the four sample
games, used only for measurement. The raw games.json entry is saved in `local_eval.json` so the parse can be
checked.

# Run 3 (Kaggle Version 7, code abfa065)

Leaderboard: A (code 6413268) 0.198, B (fabc576) 0.170; C (abfa065) submitted.

* **Known screens now work where they should.** Off Line: "Space" learned on the title screen and replayed 17–31 times,
  every replay left the screen; the run's best reached 86 (the game's own high score is 63).
  Cavebots: "click PLAY/OK" learned (defeat → menu → battle).
* **They hurt Blarglike.** R (restart) puts the turn-based dungeon on a dark screen, so every R the actor pressed
  "left" a screen and was learned; 16 replays restarted runs. Fix: an input containing a key the brief names as
  restart is never learned as a way out of a screen.
* **The proxy score is unreliable.** In Cavebots the coach read "~58 s" and "224 s", but the battles lasted
  from about 16 s to 462 s and from 7 s to 458 s (about 446 s and 451 s, so about 0.74–0.75), judging by when
  the battle and defeat screens appear. The coach misread a counter that only updates at the end of a battle.
  Off Line readings mix "current run", "best" and "game high score". The drop of C against B in the local
  numbers is mostly this measurement error; only the leaderboard is a real score.
* **Controllers are still replaced every ~20 s** (19–24 versions per game): the trial queue just makes each
  version last exactly 20 s.

# True scores (score readers, Kaggle Versions 10-13, 15, 17, 19; 4 sample games × 2 plays)

| game | A 6413268 | B fabc576 | C abfa065 | D 7eb20bf | E ba45c0b | F 31e5843 | G d0da3a5 |
|---|---|---|---|---|---|---|---|
| Cavebots | 0.852 / 0.813 | 0.952 / 0.633 | 0.585 / 0.763 | 0.727 / 0.703 | 0.725 / 0.620 | 0.707 / 0.850 | 0.695 / 0.508 |
| Asteroid Capitalist | 0.361 / 0.224 | 0.205 / 0.278 | 0.321 / 0.217 | 0.222 / 0.224 | 0.250 / 0.210 | 0.260 / 0.328 | 0.276 / 0.247 |
| Off Line | 0.137 / 0.076 | 0.115 / 0.059 | 0.068 / 0.059 | 0.110 / 0.059 | 0.056 / 0.042 | 0.074 / 0.058 | 0.095 / 0.114 |
| Blarglike | 0.001 / 0.001 | 0.009 / 0.001 | 0.003 / 0.001 | 0.006 / 0.003 | 0.006 / 0.001 | 0.006 / 0.003 | 0.006 / 0.001 |
| mean (per play) | 0.338 / 0.279 | 0.320 / 0.243 | 0.244 / 0.260 | 0.266 / 0.247 | 0.259 / 0.218 | 0.262 / 0.310 | 0.268 / 0.218 |
| **mean** | **0.308** | **0.282** | **0.252** | **0.257** | **0.239** | **0.286** | **0.243** |
| leaderboard | 0.198 | 0.170 | 0.200 | 0.196 | 0.189 | (submitted) | - |

D (control-effect learner) ran with the first learner, whose control table had false "object" rows from
background drift (fixed in 332f3d9); its coach saw some wrong control information.

On the 4 sample games A ≥ B ≥ C, but the two plays of one version differ by 0.02–0.08, as much as the versions
differ; the leaderboard (32 games, one play) does not follow the same order (C 0.200 ≥ A 0.198 > B 0.170).

E (Version 15: reasoning floors 2400/1200, lean coach prompt, controller resume after a flash) scored 0.239.
Coach prompts stayed at ~29-30K tokens per call (D: 28-32K) with ~78% cached, so the gated sections were not
where the tokens go: the conversation history and the screenshots are. The flash resume never fired in 8 games.
In Off Line the bigger budget made replies longer (1258/1836 completion tokens per call, D 1035/1049) and slower
(p50 6.7/11.8 s, D 6.3/6.3 s), with 22-23 controller versions in 10 minutes; Off Line fell to 0.056/0.042.
A (no controller versions; in Off Line the coach and actor played the first ~250-310 s before any controller)
is still the best measured version. With 2 plays the SD of a version mean is ~0.03, so A - E (0.07) is ~2 SD.

F (Version 17: explore phase of 20% of the episode before any controller, controller code tested on ~60 recorded
frames before it plays) scored 0.286, between B and A. Asteroid 0.260/0.328 is the best pair since A; Off Line
0.074/0.058 is still far from A's 0.137. The explore phase delayed the first controller to t=120 s, but did not
reduce churn afterwards: 17-23 controller versions in Asteroid and Off Line, 8-10 in Blarglike. The test rejected
1-2 versions per Asteroid game; one rejection was the harness's fault (the replay stand-in lacked
Tracker.velocity, so code using s.lead() failed), fixed after the run. Coach replies stayed slow in the real-time
games (p50 7-11 s, 1300-1900 completion tokens). E on the public board: 0.189 (D 0.196, C 0.200, A 0.198).

G (Version 19: F + champion/challenger: a new controller version is judged on its best score reading after a 30-s
trial and goes back to the best earlier version if it scored lower; that one then plays 25 s untouched) scored
0.243. The change did what it was built for: 7-10 controller versions per real-time game instead of 17-23, 3-6
automatic returns to the best version per game, coach replies shorter (~1100 completion tokens instead of
1300-1900) and faster (p50 4.5-7.5 s). Off Line 0.095/0.114 (mean 0.104) is back to A's level (0.107), its best
since A. The lower mean comes from Cavebots 0.695/0.508, a game where G never runs a controller (0 versions,
actor only), so the change cannot have caused it: per-play Cavebots scores range 0.51-0.95 across versions.
Per game, mean of 2 plays:

| game | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Cavebots (no controller) | .833 | .793 | .674 | .715 | .673 | .779 | .602 |
| Asteroid | .293 | .242 | .269 | .223 | .230 | .294 | .261 |
| Off Line | .107 | .087 | .064 | .085 | .049 | .066 | .104 |
| Blarglike | .001 | .005 | .002 | .005 | .004 | .005 | .003 |

The 4-game mean is dominated by Cavebots, whose spread between plays is larger than any version effect. Without
more games (docs/BIG_CHANGE_RESEARCH.md, section 3) versions cannot be ranked reliably.

# Open Jam test set (24 scored, non-trivial js13k games, 2 min each; off_line left out)

Kaggle Version 21 (smoke, G, 4 games) checked the pipeline: every reader returned values, every game ran 120 s.
Version 22, A 6413268: mean normalised 0.695 over 24 games; 11 of 24 at the 1.0 cap (the dataset's reference
is a random or fixed-policy agent), 3 games never left the idle reading (falling_down, bridge_the_gap,
sopwith_back). Raw values in docs/jam/A_6413268.json. Versions are compared on raw values per game
(local_eval.compare_jam), not on the capped mean. Public board after G: A .198, B .170, C .200, D .196,
E .189, F .176, G .168.

Version 23, G 675ebf4 (the d0da3a5 harness): mean normalised 0.671, started 21/24. Paired with A on raw values
(local_eval.compare_jam): G better on 10 games, worse on 9, equal on 5; sign-test p = 1.0; mean normalised
difference -0.025. No measurable difference between A and G on unseen games. One run per game is itself noisy:
the smoke run of the same G code read roads 2472 against 682 in Version 23 (cat_out 39/45, pulse 9/14,
glitched_15 2/3). Games where both A and G stay below a random or fixed-policy agent: falling_down (0 vs 102),
sopwith_back (0 vs 1400), bridge_the_gap (A 0, G 2 vs 3), hyperspace (A 10, G 5; idle 7), terraform (G 3).
Raw values: docs/jam/A_6413268.json, docs/jam/G_675ebf4.json.

## Correction (2026-12-31)
A's falling_down was 89, not 0: the reading left after the episode starts over when the game reloads its page, while
get_score() kept 0.8725. The only affected cell in Versions 22-23. Corrected: A mean normalised 0.732, 22/24
started; G vs A 10 better / 10 worse / 4 equal, relative difference -0.086, 90% interval [-0.231, +0.057].
Fixed in local_eval.jam_raw. A stays below the random / fixed-policy reference on 13 of 24 games, G on 15.

# Version H (2026-12-31): use the idle model time for different ideas

What the jam logs say (summaries of Versions 22-23)
* Games were entered; the agent learns too slowly. Median first coach advice at 23-25 s of 120 s, first controller at
  31 s (A) and 56 s (G); 11-12 coach replies per game. The right idea often came in the last seconds.
* While no controller played, the coach was asked only every 15 s although it answers in ~6 s, so the explore phase
  of F/G was the time with the least thinking. In runs 2-3 a coach request was in flight ~54% of the time, and the
  actor was hardly slower meanwhile (0.50 s vs 0.45 s): the server has room.
* glitched_15 (G): two "known screens" whose way out was the same key (Escape toggles a pause overlay) replayed each
  other for the last 30 s.
* sopwith_back: the score goes negative; raw 0 is the starting value, not "never started".

What others measured without sample-game solvers (Kaggle discussions 774937, 769714)
* The public 0.429 notebook with its solvers off: 0.181 / 0.194 / 0.186, mean 0.187. Our seven versions average 0.185.
* The largest effect one team saw was between two runs of the SAME version (e.g. 66,943 vs 2,035 points): one run
  finds the good idea, the other does not. Loop detectors, stuck-score hints, model-written simulators, latency
  compensation and past-frame tests gave no proven gain.
* Paired, interleaved runs with an interval over games; more games before more repeats.

Changes
1. Scouts: when the coach has written a controller and the score is flat, two extra samples of the same conversation
   run in parallel, one asked for a different way to play, one for the most robust controller. They are tested on
   recorded frames off the game loop, wait in a pool, and get a 30-s trial between two runs of the game; the
   champion/challenger rule keeps or drops them. Server concurrency 2 -> 4.
2. The coach is asked again at once (6 s) also while no controller plays; no explore delay (code still tested).
3. Replays that only toggle between still screens are forgotten (4 in 20 s, same input, nothing else happening).

Test: Kaggle Version 24, arms G (with fix 3) and H, same session, same seeds, alternating order, 24 jam games x 5 min.
Rule fixed before the run: ACCEPT if the 90% interval of the relative difference is above 0; REPEAT with new seeds if
the mean is at least +0.08 and more games are better than worse; otherwise REJECT.

Result (Version 24, all 24 pairs): H better on 8 games, worse on 15, equal on 1; relative difference and interval in
docs/jam/V24_G_vs_H.json; mean normalised G 0.845, H 0.707. By the rule fixed before the run: REJECT H.
Scout versions held the best score reading in 3 of the 19 games whose details could be read; H tried more versions
per game without better scores. The server handled 4 concurrent requests and the actor did not slow down.
super_section: H's 0 (against 7537) is a page that hung on its loading text from t=0, not play. Without it: 8 better,
14 worse, relative difference -0.152, 90% interval [-0.326, +0.033]: still REJECT. Three changes were tested together,
so which of them hurts is not known. Defaults are back to G (plus the replay-loop fix).
