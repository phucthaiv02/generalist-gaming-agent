"""Training-free generalist gaming harness for the Kaggle Generalist Gaming Agent competition.

Transfers the ideas of the ARC-AGI-3 (ARC Prize 2026) winning harnesses to real-time browser games:
a descriptive prompt, model-written code (controllers, memory queries), programmatic memory, notes that
survive context trims, and a fast/slow split so the game never waits for the model.
"""
from .agent import HarnessAgent
from .config import HarnessConfig, LLMEndpoint

__all__ = ["HarnessAgent", "HarnessConfig", "LLMEndpoint"]
__version__ = "0.1.0"
