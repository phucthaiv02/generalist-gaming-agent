#!/usr/bin/env bash
# Build a notebook that plays the 4 sample games with an OLDER harness version but today's measurement
# (local_eval.py + eval_readers.py), so versions are compared on the same true scores.
#   scripts/build_version_notebook.sh <git-commit> <out.ipynb> [repeats]
set -euo pipefail
commit="$1"; out="$2"; repeats="${3:-2}"
here="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
cp -r "$here/." "$tmp/"
rm -rf "$tmp/gga_harness"
git -C "$here" archive "$commit" gga_harness | tar -x -C "$tmp"
cp "$here/gga_harness/local_eval.py" "$here/gga_harness/eval_readers.py" "$tmp/gga_harness/"
cd "$tmp"
sed -i "s/^MAKE_SUBMITTABLE = True /MAKE_SUBMITTABLE = False/; s/^LOCAL_EVAL = '[a-z]*' */LOCAL_EVAL = 'local'  /; s/^LOCAL_REPEATS = [0-9]* /LOCAL_REPEATS = $repeats /" scripts/build_kaggle_notebook.py
python scripts/build_kaggle_notebook.py >/dev/null
cp notebooks/gga-harness-submission.ipynb "$out"
echo "built $out from harness $commit (measurement from $(git -C "$here" rev-parse --short HEAD), repeats $repeats)"
rm -rf "$tmp"
