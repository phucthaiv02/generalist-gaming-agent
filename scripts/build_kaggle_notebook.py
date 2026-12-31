"""Build the self-contained Kaggle submission notebook from this repository.

    python scripts/build_kaggle_notebook.py            # -> notebooks/gga-harness-submission.ipynb

Every file of ``gga_harness/`` is written into the notebook with ``%%writefile`` so the notebook needs no
extra dataset for the code; it only needs the model inputs listed in the first markdown cell.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "gga-harness-submission.ipynb"
WORK = "/kaggle/working"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


INTRO = """
# GGA: training-free harness transferred from ARC-AGI-3

One general agent for every game: no game-specific solver, no routing by game id, no fine-tuning or RL.
Source: https://github.com/phucthaiv02/generalist-gaming-agent (see `docs/RESEARCH.md`).

**Design** (ARC-AGI-3 ideas adapted to real time): a slow *coach* (stateful conversation, notes that survive
trims, programmatic memory queries, optional model-written `control(s)` controller running at 5 Hz) and a fast
*actor* (one screenshot -> one line of commands), both on background threads so `step()` never blocks.

**Model:** Qwen3.8-Flash-Next W4A16 AutoRound + MTP drafter on the Pennyroyal SGLang fork (the public serving
stack of Daniel Franzen's ARC-AGI-3 milestone-2 solution), on the single RTX PRO 6000. Public checkpoints only.

**Inputs to attach** (Add Input):
1. Competition: *Generalist Gaming Agent*
2. Dataset: `dfranzen/pennyroyal-v253`
3. Model: `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`
4. Model: `dfranzen/albucino-qwen3-8-flash-next-drafter` (optional, faster decoding)
5. Optional, faster start: the output of notebook `ozertuu/gga-sglang-cache-builder` (`sgl-intel-prebuilt.tar*`)

Accelerator: GPU RTX Pro 6000; Internet: off.
"""

SETUP = """
# 1. Setup: paths, GGA kit (Chromium for local play), virtual display. Nothing here touches the GPU.
import os, sys, time, subprocess, threading
from pathlib import Path
NOTEBOOK_START = time.time()
RERUN = os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() in {'1', 'true'}
SERVE_DEADLINE_S = 13.5 * 60     # start the GGA server by then, ready or not (hard limit: 15 min)
LOCAL_EVAL = 'local'             # commit run only (never in the rerun):
                                 #  'local': gga_harness/local_eval.py plays every mounted game (the 4 sample games)
                                 #           with the gga harness directly (no Kaggle scoring server), 10 min each,
                                 #           one Agent instance, scores from game.get_score() -> local_eval.json
                                 #  'smoke': each sample game for SMOKE_MINUTES in a separate gga.game process
                                 #  'jam':   gga_harness/local_eval.evaluate_jam plays the Open Jam test set (attach
                                 #           the dataset alexchilton/gga-open-jam-games-test-set), JAM_MINUTES each
                                 #  'arms':  evaluate_jam_arms: the configurations in ARMS play the same jam games in
                                 #           this one session, alternating (paired comparison) -> jam_arms.json
                                 #  'none':  just start the model server
MAKE_SUBMITTABLE = True          # commit run: also start GGAInferenceServer so the version gets the placeholder
                                 # submission.parquet the Submit button needs (the rerun always serves)
SMOKE_MINUTES = 3
LOCAL_REPEATS = 2                # 'local': play each sample game this many times (different seeds; ~11 min each)
JAM_GAMES = None                 # 'jam': None = every scored, non-trivial jam game (off_line, a sample game, left out)
JAM_MINUTES = 2.0
JAM_REPEATS = 1
JAM_UNSCORED = False             # also the games no simple policy scored on (did the agent get them started?)
ARMS = {'base': {'scouts': 0, 'explore_frac': 0.2, 'coach_every_s': 15.0},   # version G (plus bug fixes)
        'H': {}}                                                              # the current defaults
ARMS_WALL_S = 7.5 * 3600         # stop before the session limit; a game always has all its arms
LOCAL_WAIT_S = 45 * 60           # commit run: how long to wait for the model before the local evaluation
WORK = Path('/kaggle/working'); WORK.mkdir(parents=True, exist_ok=True)

root = Path('/kaggle/input')
harness_root = next(root.rglob('gga/protocol.py')).parents[1]
kit = next(root.rglob('kit/wheels')).parent
chromium = subprocess.Popen(f'cp -r {kit}/browsers /tmp && chmod -R +x /tmp/browsers'
                            f' && dpkg -i {kit}/debs/*.deb > /dev/null 2>&1', shell=True)
subprocess.run(f'pip install -q --no-index --find-links {kit}/wheels playwright', shell=True, check=False)
subprocess.Popen(['Xvfb', ':99', '-screen', '0', '1920x1080x24'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.path.insert(0, str(harness_root)); sys.path.insert(0, str(WORK))
os.environ.update(GGA_ROOT=str(harness_root), DISPLAY=':99', PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers')
os.makedirs(WORK / 'gga_harness' / 'serving', exist_ok=True)
print(f'rerun={RERUN} harness={harness_root} setup done at {time.time() - NOTEBOOK_START:.0f}s')
"""

LAUNCH = """
# 3. Launch Qwen3.8-Flash-Next on SGLang in the background (install + load take several minutes).
import importlib
from gga_harness.serving import flashnext
SERVER = flashnext.FlashNextServer()
SERVER_ERROR = []
def _start():
    try:
        SERVER.start()
    except Exception as e:
        SERVER_ERROR.append(e)
        print('server start failed:', repr(e)[:500])
threading.Thread(target=_start, daemon=True).start()
"""

AGENT = """
%%writefile /kaggle/working/agent.py
import os, sys
sys.path.insert(0, '/kaggle/working')
os.environ.setdefault('GGA_PRESET', 'kaggle')
os.environ.setdefault('GGA_BASE_URL', 'http://127.0.0.1:8001/v1')
os.environ.setdefault('GGA_MODEL', 'flashnext')
from gga_harness import HarnessAgent, HarnessConfig

class Agent(HarnessAgent):
    def __init__(self):
        super().__init__(HarnessConfig.from_env('kaggle'))
"""

WAIT = """
# 4. Wait for the model (the agent plays generic probes until it answers).
#    Commit run only: play the 4 sample games with the same general agent and print what it did.
#    (Local GGA runs report no score; the real score only comes from Submit. The agent has no code for
#    these games: they are a test of the general harness, exactly like the hidden ones.)
import json
# The 15-minute limit only binds the rerun (the server must listen by then; the agent plays generic probes until
# the model answers). A commit run that evaluates locally can wait for the model instead.
if not RERUN and LOCAL_EVAL == 'local' and not SERVER_ERROR:
    # while the model loads: check that the (measurement-only) score readers see each sample game
    chromium.wait()
    os.environ['GGA_HEADLESS'] = '1'
    try:
        from gga_harness.local_eval import check_readers
        READER_CHECK = check_readers(seconds=40)
        (WORK / 'reader_check.json').write_text(json.dumps(READER_CHECK, indent=1, default=str))
    except Exception as e:
        print('reader check failed:', repr(e)[:300])
    try:   # what each control does, learned from one-input-at-a-time probes (no model needed)
        from gga_harness.local_eval import check_controls
        CONTROLS_CHECK = check_controls(seconds=45)
        (WORK / 'controls_check.json').write_text(json.dumps(CONTROLS_CHECK, indent=1, default=str))
    except Exception as e:
        print('controls check failed:', repr(e)[:300])

wait_s = SERVE_DEADLINE_S if (RERUN or LOCAL_EVAL == 'none') else LOCAL_WAIT_S
ok = SERVER.wait(NOTEBOOK_START + wait_s) if not SERVER_ERROR else False
print(f'model ready={ok} at {time.time() - NOTEBOOK_START:.0f}s; errors={SERVER_ERROR}')

def sample_games():
    ids = []
    try:
        data = json.loads((harness_root / 'games.json').read_text())
        items = data if isinstance(data, list) else data.get('games', data)
        if isinstance(items, dict):
            items = [dict(v, game_id=k) if isinstance(v, dict) else {'game_id': k} for k, v in items.items()]
        for g in items:
            gid = g.get('game_id') or g.get('id') or g.get('name') if isinstance(g, dict) else g
            if gid:
                ids.append(str(gid))
    except Exception as e:
        print('games.json not readable:', repr(e)[:120])
    if not ids and (harness_root / 'assets').is_dir():
        ids = sorted(p.name for p in (harness_root / 'assets').iterdir() if p.is_dir())
    return ids or ['asteroid_capital', 'blarglike', 'cavebots', 'off_line']

if not RERUN and LOCAL_EVAL == 'smoke' and ok:
    chromium.wait()
    from gga_harness.report import print_report
    for gid in sample_games()[:4]:
        print(f'--- playing {gid} for {SMOKE_MINUTES} min')
        env = dict(os.environ, GGA_HEADLESS='1', GGA_LOG_DIR=str(WORK / 'runs' / gid), GGA_VERBOSE='1')
        r = subprocess.run([sys.executable, '-m', 'gga.game', '--game', gid, '--agent', str(WORK / 'agent.py'),
                            '--minutes', str(SMOKE_MINUTES)], cwd=str(harness_root), env=env,
                           capture_output=True, text=True)
        print((r.stdout or '')[-3000:], (r.stderr or '')[-3000:] if r.returncode else '')
    print_report(WORK / 'runs')
    import shutil
    shutil.make_archive(str(WORK / 'runs'), 'zip', str(WORK / 'runs'))   # download runs.zip from the Output tab
    print('logs: /kaggle/working/runs/<game>/game_00/trace.jsonl, images/, summary.json  (runs.zip)')
"""

SERVE = """
# 5. Commit run with LOCAL_EVAL='local': play the mounted sample games with the gga harness directly
#    (gga_harness/local_eval.py: 10 min each, one Agent instance, 90 s decision limit, game.get_score()).
#    No Kaggle scoring server is involved.
chromium.wait()
if not RERUN and LOCAL_EVAL == 'local' and ok:
    import importlib.util, shutil
    os.environ.update(GGA_LOG_DIR=str(WORK / 'runs' / 'local'), GGA_VERBOSE='1', GGA_HEADLESS='1')
    spec = importlib.util.spec_from_file_location('local_agent', str(WORK / 'agent.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    local_agent = mod.Agent()
    from gga_harness.local_eval import evaluate
    t0 = time.time()
    try:
        evaluate(local_agent, out_path=WORK / 'local_eval.json', repeats=LOCAL_REPEATS)
    finally:
        local_agent.close()
        print(f'local evaluation finished in {(time.time() - t0) / 60:.1f} min')
        from gga_harness.report import print_report
        if (WORK / 'runs').exists():
            print_report(WORK / 'runs')
            shutil.make_archive(str(WORK / 'runs'), 'zip', str(WORK / 'runs'))
    for k in ('GGA_LOG_DIR', 'GGA_VERBOSE'):
        os.environ.pop(k, None)

if not RERUN and LOCAL_EVAL == 'arms' and ok:
    import shutil
    os.environ.update(GGA_VERBOSE='0', GGA_HEADLESS='1', GGA_BASE_URL='http://127.0.0.1:8001/v1', GGA_MODEL='flashnext')
    from gga_harness.local_eval import evaluate_jam_arms
    t0 = time.time()
    try:
        evaluate_jam_arms(ARMS, minutes=JAM_MINUTES, repeats=JAM_REPEATS, game_ids=JAM_GAMES,
                          out_path=WORK / 'jam_arms.json', log_root=WORK / 'runs' / 'arms', max_wall_s=ARMS_WALL_S)
    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        print(f'arms evaluation finished in {(time.time() - t0) / 60:.1f} min')
        if (WORK / 'runs').exists():
            shutil.make_archive(str(WORK / 'runs'), 'zip', str(WORK / 'runs'))

if not RERUN and LOCAL_EVAL == 'jam' and ok:
    # The jam set repoints the gga harness at its own games: nothing else is played in this run.
    import importlib.util, shutil
    os.environ.update(GGA_LOG_DIR=str(WORK / 'runs' / 'jam'), GGA_VERBOSE='1', GGA_HEADLESS='1')
    spec = importlib.util.spec_from_file_location('local_agent', str(WORK / 'agent.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    local_agent = mod.Agent()
    from gga_harness.local_eval import evaluate_jam
    t0 = time.time()
    try:
        evaluate_jam(local_agent, game_ids=JAM_GAMES, minutes=JAM_MINUTES, repeats=JAM_REPEATS,
                     include_unscored=JAM_UNSCORED, out_path=WORK / 'jam_eval.json')
    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        local_agent.close()
        print(f'jam evaluation finished in {(time.time() - t0) / 60:.1f} min')
        if (WORK / 'runs').exists():
            shutil.make_archive(str(WORK / 'runs'), 'zip', str(WORK / 'runs'))
    for k in ('GGA_LOG_DIR', 'GGA_VERBOSE'):
        os.environ.pop(k, None)

# 6. The competition rerun needs the inference server (it plays all 32 games there). In a commit run it is only
#    started when MAKE_SUBMITTABLE is set (it then just writes the placeholder submission.parquet).
if RERUN or MAKE_SUBMITTABLE:
    from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
    server = GGAInferenceServer()
    server.run()
"""


def main() -> None:
    cells = [md(INTRO), code(SETUP), md("## 2. The harness package (written from the repository)")]
    for path in sorted((ROOT / "gga_harness").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        cells.append(code(f"%%writefile {WORK}/{rel}\n" + path.read_text()))
    cells += [code(LAUNCH), code(AGENT), code(WAIT), code(SERVE)]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaRtxPro6000", "isInternetEnabled": False, "isGpuEnabled": True}},
        "nbformat": 4, "nbformat_minor": 4}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
