#!/usr/bin/env bash
# Install Ostris AI-Toolkit and prepare the workspace.
# Idempotent: safe to re-run.
set -euo pipefail

AI_TOOLKIT_DIR="${AI_TOOLKIT_DIR:-/workspace/ai-toolkit}"
WORKSPACE="${WORKSPACE:-/workspace/z-image-turbo-lora}"

echo "[*] AI_TOOLKIT_DIR = $AI_TOOLKIT_DIR"
echo "[*] WORKSPACE      = $WORKSPACE"

mkdir -p "$WORKSPACE/datasets/train" "$WORKSPACE/output"

if [ ! -d "$AI_TOOLKIT_DIR/.git" ]; then
  echo "[*] Cloning ostris/ai-toolkit ..."
  git clone https://github.com/ostris/ai-toolkit.git "$AI_TOOLKIT_DIR"
else
  echo "[*] ai-toolkit already present; pulling latest ..."
  git -C "$AI_TOOLKIT_DIR" pull --ff-only || true
fi

cd "$AI_TOOLKIT_DIR"
git submodule update --init --recursive

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install hf_transfer pyyaml

echo
echo "[✓] Setup complete."
echo "    1) Put images + matching .txt captions in: $WORKSPACE/datasets/train/"
echo "       (see datasets/README.md for captioning guidance)"
echo "    2) Run: bash scripts/train.sh"
