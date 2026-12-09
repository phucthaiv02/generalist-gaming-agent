#!/usr/bin/env bash
# Play a competition sample game locally with the official GGA harness and this agent.
#
#   1. Download the competition data (kaggle competitions download -c generalist-gaming-agent) and unzip it.
#   2. pip install playwright==1.60.0 pillow numpy && playwright install chromium   (Python >= 3.11)
#   3. GGA_DATA=/path/to/unzipped/data OPENAI_API_KEY=... scripts/run_gga_local.sh off_line 2
#
# Local runs report no score; read the trace in runs/<game>/ and watch the window (unset GGA_HEADLESS).
set -euo pipefail
GAME="${1:-off_line}"
MINUTES="${2:-1}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
: "${GGA_DATA:?set GGA_DATA to the unzipped competition data folder (it contains gga/ and assets/)}"
export GGA_PRESET="${GGA_PRESET:-openai}"
export GGA_LOG_DIR="${GGA_LOG_DIR:-$REPO/runs/$GAME}"
export GGA_VERBOSE="${GGA_VERBOSE:-1}"
export GGA_HEADLESS="${GGA_HEADLESS:-1}"
cd "$GGA_DATA"
python -m gga.game --game "$GAME" --agent "$REPO/agent.py" --minutes "$MINUTES"
