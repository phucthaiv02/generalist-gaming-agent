"""Entry point loaded by the GGA harness (``python -m gga.game --agent agent.py``) and by the Kaggle
inference server (``/kaggle/working/agent.py``).

Configuration comes from environment variables, see README.md:
    GGA_PRESET=openai  OPENAI_API_KEY=...  [GGA_ACTOR_MODEL=...] [GGA_COACH_MODEL=...]
    GGA_PRESET=kaggle  [GGA_BASE_URL=http://127.0.0.1:8001/v1] [GGA_MODEL=flashnext]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gga_harness import HarnessAgent, HarnessConfig  # noqa: E402


class Agent(HarnessAgent):
    def __init__(self):
        super().__init__(HarnessConfig.from_env())
