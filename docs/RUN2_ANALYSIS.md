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
