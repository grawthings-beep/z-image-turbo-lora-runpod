#!/usr/bin/env bash
# Generate the AI-Toolkit config from env vars and launch training.
set -euo pipefail

AI_TOOLKIT_DIR="${AI_TOOLKIT_DIR:-/workspace/ai-toolkit}"
WORKSPACE="${WORKSPACE:-/workspace/z-image-turbo-lora}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DATASET_DIR="${DATASET_DIR:-$WORKSPACE/datasets/train}"
CONFIG_OUT="${CONFIG_OUT:-$WORKSPACE/run_config.yaml}"
export WORKSPACE DATASET_DIR CONFIG_OUT

# Speed up Hugging Face downloads if available.
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

echo "[*] Validating dataset in: $DATASET_DIR"
img_count=$(find "$DATASET_DIR" -type f \
  \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' \) 2>/dev/null | wc -l | tr -d ' ')
echo "    found $img_count image(s)"
if [ "$img_count" -eq 0 ]; then
  echo "ERROR: no training images found in $DATASET_DIR" >&2
  echo "       Add images + matching .txt captions, then re-run." >&2
  exit 1
fi

echo "[*] Generating AI-Toolkit config ..."
CONFIG_PATH="$(python "$REPO_DIR/scripts/make_config.py")"
echo "    wrote $CONFIG_PATH"
echo "----------------------------------------"
cat "$CONFIG_PATH"
echo "----------------------------------------"

if [ ! -f "$AI_TOOLKIT_DIR/run.py" ]; then
  echo "ERROR: ai-toolkit not found at $AI_TOOLKIT_DIR. Run scripts/setup.sh first." >&2
  exit 1
fi

echo "[*] Launching AI-Toolkit (Z-Image Turbo + de-distillation adapter) ..."
cd "$AI_TOOLKIT_DIR"
exec python run.py "$CONFIG_PATH"
