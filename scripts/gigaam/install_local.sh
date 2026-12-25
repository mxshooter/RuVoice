#!/usr/bin/env bash
# Install the exported GigaAM-v4 ONNX bundle into RuVoice's app-data models dir.
#
# Usage: scripts/gigaam/install_local.sh [path/to/gigaam-v4-onnx] \
#          [path/to/gigaam-v4-streaming-160] [path/to/gigaam-multilingual-v2-onnx]
# Default sources: models/gigaam-v4-onnx, models/gigaam-v4-streaming-160 and
# models/gigaam-multilingual-v2-onnx (see scripts/gigaam/README.md)
set -euo pipefail

SRC="${1:-models/gigaam-v4-onnx}"
if [ ! -f "$SRC/v4_rnnt_encoder.onnx" ] || [ ! -f "$SRC/v4_rnnt_advance.onnx" ]; then
  echo "error: $SRC does not look like an exported GigaAM-v4 bundle." >&2
  echo "       Run scripts/gigaam/export_onnx.py first (see scripts/gigaam/README.md)." >&2
  exit 1
fi

case "$(uname -s)" in
  Darwin) DEST="$HOME/Library/Application Support/com.ruvoice.app/models" ;;
  Linux)  DEST="${XDG_DATA_HOME:-$HOME/.local/share}/com.ruvoice.app/models" ;;
  MINGW*|MSYS*|CYGWIN*) DEST="${APPDATA:-$HOME/AppData/Roaming}/com.ruvoice.app/models" ;;
  *)
    echo "unsupported OS: copy $SRC to <app data>/com.ruvoice.app/models/gigaam-v4-onnx manually" >&2
    exit 1
    ;;
esac

mkdir -p "$DEST/gigaam-v4-onnx"
cp -R "$SRC/." "$DEST/gigaam-v4-onnx/"

STREAM_SRC="${2:-models/gigaam-v4-streaming-160}"
if [ -f "$STREAM_SRC/streaming.json" ]; then
  mkdir -p "$DEST/gigaam-v4-onnx/streaming-160"
  for name in streaming.json \
    v4_rnnt_dynamic_stream_frontend.onnx v4_rnnt_dynamic_stream_step.onnx \
    v4_rnnt_dynamic_e2e_decoder.onnx v4_rnnt_dynamic_e2e_joint.onnx \
    v4_rnnt_dynamic_e2e_tokenizer.model; do
    cp "$STREAM_SRC/$name" "$DEST/gigaam-v4-onnx/streaming-160/$name"
  done
  echo "Installed GigaAM-v4 streaming bundle (160 ms): $DEST/gigaam-v4-onnx/streaming-160"
else
  echo "note: $STREAM_SRC/streaming.json not found; live preview will fall back to batch"
fi

MULTI_SRC="${3:-models/gigaam-multilingual-v2-onnx}"
if [ -f "$MULTI_SRC/multilingual_v2_rnnt_encoder.onnx" ]; then
  mkdir -p "$DEST/gigaam-multilingual-v2-onnx"
  cp -R "$MULTI_SRC/." "$DEST/gigaam-multilingual-v2-onnx/"
  echo "Installed GIGAAM Multilingual v2 bundle (21 languages): $DEST/gigaam-multilingual-v2-onnx"
else
  echo "note: $MULTI_SRC not found; GigaAM Multilingual v2 will not appear in the model list"
fi

echo "Installed GigaAM-v4 bundle: $DEST/gigaam-v4-onnx"
echo "Restart RuVoice (or press Rescan in Settings -> Models) and select 'GigaAM v4 (RU/EN)'."
