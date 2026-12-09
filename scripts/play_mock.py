"""Try the harness against the built-in mock game (no GGA dataset needed).

    OPENAI_API_KEY=... python scripts/play_mock.py --seconds 60          # real OpenAI models
    python scripts/play_mock.py --mock                                  # scripted fake model, no key

The mock game is only a plumbing check (title screen + coin collecting); real evaluation needs the
competition's games: see scripts/run_gga_local.sh.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

from gga_harness import HarnessAgent, HarnessConfig  # noqa: E402
from mock_env import CoinGame, Runner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--mock", action="store_true", help="use the scripted fake model server")
    ap.add_argument("--log-dir", default="runs/mock")
    args = ap.parse_args()
    srv = None
    if args.mock:
        from mock_llm import start_server
        srv, url = start_server()
        cfg = HarnessConfig.preset_kaggle(base_url=url, model="mock")
    else:
        cfg = HarnessConfig.from_env("openai")
        if not cfg.actor.api_key:
            sys.exit("set OPENAI_API_KEY (or use --mock)")
    cfg.log_dir, cfg.verbose = args.log_dir, True
    agent = HarnessAgent(cfg)
    try:
        score = Runner(agent, CoinGame(seed=0), seconds=args.seconds).run()
    finally:
        agent.close()
        if srv:
            srv.shutdown()
    print(f"coins: {score}")
    print("actor:", agent.actor_client.stats.summary())
    print("coach:", agent.coach_client.stats.summary())
    print("lessons:", agent.run.lessons)
    print(f"logs: {args.log_dir}/  ->  python -m gga_harness.report {args.log_dir} [--timeline 0 | --llm 0]")


if __name__ == "__main__":
    main()
