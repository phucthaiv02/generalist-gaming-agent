"""Prompts.  Following Tufa Labs' finding that a *descriptive* harness matters (explain the task, the score,
the priors, and that efficiency matters) while the details matter less.  Genre tactics are general game
knowledge, not knowledge of any competition game."""
from __future__ import annotations

from .commands import COMMANDS_DOC
from .controller import CONTROLLER_DOC
from .memory import QUERY_DOC

TASK = """You play a real-time browser game you have never seen, from screenshots, with mouse and keyboard. The game keeps running while you think: it does not pause. Each game lasts 10 minutes of game time. The score is the best in-game progress reached (points, money, levels, distance, waves ...), compared with a human player; doing nothing scores 0, so never idle, and after a game over start again at once and try to beat your best."""

SYSTEM_ACT = f"""{TASK}

{COMMANDS_DOC}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- On a title, menu, pause, level-complete or game-over screen, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names.
- Click exactly on the centre of buttons and targets you see.
- If recent inputs caused no visible change, do something different.
- The magenta grid lines are a coordinate aid, not part of the game.
Reply with ONE line of commands and nothing else."""

TACTICS = """Tactics by kind of game:
- Clicker / idle / incremental / management: click the main resource fast (clicks), buy every upgrade or producer as soon as it is affordable, look through every tab and panel; never press reset, restart, new game or prestige.
- Tower defence: build towers right beside the path (near its start and at bends), upgrade the best ones, call the next wave early when your towers stand.
- Merge / slide puzzles (2048-like): move fast, alternate two directions toward a corner, a third when nothing moves; a controller cycling keys plays them well.
- Platformer / runner: move toward the goal (usually right or up), jump over gaps, hazards and enemies, collect items.
- Shooter / arena: keep firing at the nearest enemy, keep moving, stay away from walls and corners, dodge bullets.
- Racing / driving: hold accelerate and follow the road; in top-down racers Left/Right often ROTATE the car: steer by the angle between heading and road.
- Puzzle / board / logic / grid movement: work out the rule, make deliberate moves, never repeat moves that did nothing; one tap = one move.
- Card games: build toward foundations, uncover face-down cards, draw when nothing else moves.
- Sports / physics / aiming: adjust direction and power from what the last shot did.
- Tutorials and dialogs: do exactly what the text says; the game often waits until you do."""

PRIORS = """Priors that hold in almost every game:
- Progress is always possible with the controls you were given. If you conclude you are stuck or the game is impossible, one of your assumptions is wrong: list the assumptions and test the one you have not directly observed, above all anything the game did that you did not expect.
- A long bar near an edge that shrinks over time is often a timer, health or fuel.
- Numbers in a corner that grow when good things happen are the score; read them every reply.
- Things that flash or move toward the player are usually dangerous; things that sparkle or are collected on touch are usually good."""

MODE_DOC = """MODE says who plays between your replies.
  live: the game moves on its own (action, shooters, racing, platformers, rhythm, idle/clicker games) or many quick moves beat a few careful ones (2048-like merges are always live): a fast player follows your PLAN several times a second.
  turns: nothing changes until an input is made and each move counts (puzzles with limited moves, board and card games, turn-based strategy and dungeons, golf/aiming between shots): ONLY your ACT runs, once, and your next message comes when the screen settles. In turns mode ACT is your next few moves: clicks / drags, or up to 8 key taps (tap ArrowDown; tap ArrowDown; tap ArrowRight).
Any other ACT (holds, long programs) plays live. When unsure, say live."""

FORMAT = """Reply in exactly this format, one short line each (CODE may span several lines):
SCREEN: what is on screen now
SCORE: the game's main number as shown (score, money, time survived...), the number first, or ?
LEARNED: the rules and facts established so far (carry earlier ones forward while they hold) and what your last inputs did
PLAN: the best concrete tactic for the next 30 seconds (where to click, which keys, what to avoid)
MODE: live or turns
ACT: one line of commands to run now
CODE: none, keep, revert vN, or a controller in a ```python block (fast real-time games only)
QUERY: none, or one Python expression over the game log (answer comes in your next message)"""

SYSTEM_COACH = f"""{TASK}

You are the coach: you see screenshots from the last seconds (oldest first, the last one is NOW), the brief, a log of recent inputs with how much the screen changed after each, a text description of the colours and objects on screen, and your own earlier replies. Work out how this game is played and how to score more, then give the next inputs. A fast player (or your controller) acts between your replies following your PLAN.

{COMMANDS_DOC}

{TACTICS}

{PRIORS}

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, say in LEARNED what caused it and how to avoid it; keep what worked, drop what did not. Ignore the magenta grid lines.

{MODE_DOC}

{CONTROLLER_DOC}

{QUERY_DOC}

This is one conversation for the whole game: your earlier replies and reasoning are above, and each new message shows what happened since. Build on what you established.

{FORMAT}"""

REFLECT = """The game is about to end. In one line starting with LESSON:, write a general habit that would help in ANY unfamiliar game next time (about menus, controls discovery, timing, controllers, or what wasted time here). Do not name this game or its objects. If nothing general was learned, write LESSON: none"""

RECONSIDER = """No visible progress for a while. Let me reconsider: list the assumptions your PLAN rests on, mark which ones you actually observed, and test an unobserved one now (a different key, clicking a different element, moving somewhere new)."""


# H: parallel scouts. Same conversation as the coach, one extra paragraph each; only their code is used.
SCOUTS = (
    """SCOUT TASK (this message only): another copy of you is already improving the current approach. You look for a DIFFERENT way to play that could score several times more. Re-read the brief and the controls: which rule, input, bonus or object has not been used yet, and what would a player far better than us do? Skip the usual format. Reply with one line starting with IDEA:, then CODE: and one complete controller in a ```python block that plays that idea from any state of the game (it must also get out of a game-over or start screen).""",
    """SCOUT TASK (this message only): another copy of you is already improving the current approach. You write the most ROBUST controller you can: assume object detection often fails, so it must keep giving sensible inputs without it (steady rhythm, sweeps, varied movement, constant firing or collecting, whatever fits the brief), use at most one or two reliable colours, and never answer nothing for more than a second. Skip the usual format. Reply with one line starting with IDEA:, then CODE: and one complete controller in a ```python block (it must also get out of a game-over or start screen).""",
)
