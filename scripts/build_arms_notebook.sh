#!/bin/bash
# Paired in-session comparison of configurations on the jam set (HEAD code, arms = config overrides).
#   scripts/build_arms_notebook.sh <out.ipynb> [minutes] [repeats] [games, comma list]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; out="$1"; minutes="${2:-5}"; repeats="${3:-1}"; games="${4:-}"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
git -C "$here" archive HEAD | tar -x -C "$tmp"; cd "$tmp"
f=scripts/build_kaggle_notebook.py
sed -i "s/^LOCAL_EVAL = '[a-z]*' */LOCAL_EVAL = 'arms'   /; s/^MAKE_SUBMITTABLE = True /MAKE_SUBMITTABLE = False/; s/^JAM_MINUTES = .*/JAM_MINUTES = $minutes/; s/^JAM_REPEATS = .*/JAM_REPEATS = $repeats/" "$f"
if [ -n "$games" ]; then sed -i "s/^JAM_GAMES = None /JAM_GAMES = [$(echo "$games" | sed "s/[^,][^,]*/'&'/g")] /" "$f"; fi
python "$f" >/dev/null; cp notebooks/gga-harness-submission.ipynb "$out"
echo "built $out from $(git -C "$here" rev-parse --short HEAD): $minutes min x $repeats, games ${games:-all scored}"
