#!/bin/bash
# One-time setup for MouseArmImitationLearning on macOS (Apple Silicon, CPU only).
# Run from anywhere:  macos/setup_mac.sh
# uv, Python, the .venv and caches are put inside the repo (ignored by git).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export UV_INSTALL_DIR="$ROOT/.tools/uv"
export UV_CACHE_DIR="$ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$ROOT/.tools/python"
export UV_NO_MODIFY_PATH=1
export HF_HOME="$ROOT/.cache/huggingface"

echo "== 1/5 Installing uv (inside .tools/) =="
find_uv() { for c in "$UV_INSTALL_DIR/uv" "$UV_INSTALL_DIR/bin/uv"; do [ -x "$c" ] && { echo "$c"; return; }; done; }
if [ -z "$(find_uv)" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV="$(find_uv)"

echo "== 2/5 Creating Python 3.10 environment in .venv =="
"$UV" venv --python 3.10 "$ROOT/.venv"

echo "== 3/5 Installing packages (PyTorch is large; this takes a few minutes) =="
"$UV" pip install --python "$ROOT/.venv/bin/python" -r requirements.txt huggingface_hub tensorboard

echo "== 4/5 Downloading MuJoCo model and public kinematics from Hugging Face =="
"$ROOT/.venv/bin/hf" download AlBornoLab/MouseArmModel --repo-type dataset --local-dir ./models
"$ROOT/.venv/bin/hf" download AlBornoLab/MouseArmKinematics --repo-type dataset --local-dir ./MouseArmKinematics

echo "== 5/5 Adding column headers to the kinematics files (into data_headered/) =="
HEADER="time,paw_x,paw_y,paw_z,marker_x,marker_y,marker_z,shoulder_x,shoulder_y,shoulder_z,elbow_x,elbow_y,elbow_z"
for f in MouseArmKinematics/reachset_*/*.csv; do
  rs=$(basename "$(dirname "$f")")
  mkdir -p "data_headered/$rs"
  { echo "$HEADER"; cat "$f"; } > "data_headered/$rs/$(basename "$f")"
done

echo
echo "Done. Next: scale a model and edit imitation_learning/config.yml (see macos/README.md),"
echo "then run:  macos/run.sh imitation_learning/train_test_record.py"
