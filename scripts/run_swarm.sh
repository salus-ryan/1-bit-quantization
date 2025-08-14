#!/usr/bin/env bash
set -euo pipefail

# This script orchestrates:
# 1) Optional model downloads via Ollama or HF
# 2) Quantization of HF models to 1-bit Braille Infinity Tokens
# 3) Placeholder for SCL (semantic compression language) distribution build

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
VENV="$ROOT/.venv"
PYTHON="$VENV/bin/python"
PIP="$VENV/bin/pip"

if [ ! -x "$PYTHON" ]; then
  if command -v python3 >/dev/null 2>&1; then
    echo "[setup] using system python (no venv found)" >&2
    PYTHON="python3"
    PIP="pip"
    # Install deps only if not already present (container already has them)
    if [ -f "$ROOT/requirements.txt" ]; then
      "$PIP" install -U pip || true
      "$PIP" install -r "$ROOT/requirements.txt" || true
    fi
    if [ -f "$ROOT/requirements-optional.txt" ]; then
      "$PIP" install -r "$ROOT/requirements-optional.txt" || true
    fi
  else
    echo "[error] No python interpreter found" >&2
    exit 1
  fi
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

# Configurable model list (OSS first). You can add more models as needed.
MODELS=(
  "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
  # "meta-llama/Llama-2-7b-hf"  # uncomment if you have access
)

OUTDIR_BASE="$ROOT/out_braille_tokens"
mkdir -p "$OUTDIR_BASE"

GROUP_SIZE=${GROUP_SIZE:-128}
NCELL=${NCELL:-8}
DEVICE=${DEVICE:-cpu}

for MID in "${MODELS[@]}"; do
  SAFE_NAME=$(echo "$MID" | tr '/:' '__')
  OUTDIR="$OUTDIR_BASE/$SAFE_NAME"
  echo "[quantize] $MID -> $OUTDIR"
  "$PYTHON" "$ROOT/tools/quantize_hf_to_braille.py" \
    --model "$MID" \
    --outdir "$OUTDIR" \
    --group-size "$GROUP_SIZE" \
    --n "$NCELL" \
    --device "$DEVICE" \
    --exclude-regex '(^|\.)lm_head(\.weight)?$' || true
done

# Optional: Quantize GGUF models if GGUF_DIR env is set (iterate *.gguf files)
if [ -n "${GGUF_DIR:-}" ] && [ -d "$GGUF_DIR" ]; then
  echo "[gguf] scanning $GGUF_DIR for .gguf files"
  mapfile -t GGUF_FILES < <(find "$GGUF_DIR" -maxdepth 1 -type f -name "*.gguf" | sort)
  for G in "${GGUF_FILES[@]}"; do
    BASE=$(basename "$G")
    SAFE_NAME=$(echo "$BASE" | tr '/:' '__')
    OUTDIR="$OUTDIR_BASE/gguf__$SAFE_NAME"
    echo "[quantize-gguf] $G -> $OUTDIR"
    "$PYTHON" "$ROOT/tools/quantize_gguf_to_braille.py" \
      --gguf "$G" \
      --outdir "$OUTDIR" \
      --group-size "$GROUP_SIZE" \
      --n "$NCELL" || true
  done
fi

# Optional: Evaluate quantized PPL for first HF model (if manifest exists)
if [ ${#MODELS[@]} -gt 0 ]; then
  MID0="${MODELS[0]}"
  SAFE_NAME0=$(echo "$MID0" | tr '/:' '__')
  TOK_DIR="$OUTDIR_BASE/$SAFE_NAME0"
  if [ -f "$TOK_DIR/manifest.json" ]; then
    echo "[eval] quantized PPL for $MID0 using tokens in $TOK_DIR"
    "$PYTHON" "$ROOT/eval/ppl_quantized.py" --model "$MID0" --tokens-dir "$TOK_DIR" --device "$DEVICE" --max-samples 128 || true
  fi
fi

# Placeholder: Build a combined SCL distribution index from produced tokens
# In future, gather moments (μ,Σ) across layers and models, write a manifest and CRCs.
echo "[scl] building semantic distribution index (placeholder)"

echo "[done] tokens in $OUTDIR_BASE"
