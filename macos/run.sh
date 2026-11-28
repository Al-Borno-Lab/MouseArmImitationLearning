#!/bin/bash
# Runs a repo script with the macOS fixes applied. Paths are relative to the repo root.
#   macos/run.sh imitation_learning/train_test_record.py           (train / record)
#   macos/run.sh --viewer imitation_learning/train_test_record.py  (test mode with the live viewer)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export HF_HOME="$ROOT/.cache/huggingface"
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES   # the code uses 'fork' multiprocessing
cd "$ROOT"
if [ "${1:-}" = "--viewer" ]; then
  shift
  exec "$ROOT/.venv/bin/mjpython" "$@"            # macOS needs mjpython for the MuJoCo viewer
else
  exec "$ROOT/.venv/bin/python" "$@"
fi
