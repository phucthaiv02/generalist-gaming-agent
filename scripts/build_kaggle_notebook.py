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
SMOKE_TEST = False               # commit run only: play one sample game for 1 minute after the model is up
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
# 4. Wait for the model (the agent plays generic probes until it answers), optional smoke test.
ok = SERVER.wait(NOTEBOOK_START + SERVE_DEADLINE_S) if not SERVER_ERROR else False
print(f'model ready={ok} at {time.time() - NOTEBOOK_START:.0f}s; errors={SERVER_ERROR}')
if not RERUN and SMOKE_TEST and ok:
    chromium.wait()
    subprocess.run([sys.executable, '-m', 'gga.game', '--game', 'off_line', '--agent', str(WORK / 'agent.py'),
                    '--minutes', '1'], cwd=str(harness_root), env=dict(os.environ, GGA_HEADLESS='1'))
"""

SERVE = """
# 5. Serve the agent (unconditionally, last cell). In the competition rerun this plays all 32 games.
chromium.wait()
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
