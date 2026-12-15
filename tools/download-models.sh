#!/bin/sh
# Download the Whisper models this service uses (one-time, ~216 MB total).
# Models are NOT in git. After this, transcription is fully offline/local.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
for m in ggml-tiny.en.bin ggml-base.en.bin; do
  if [ -f "models/$m" ]; then echo "have models/$m"; continue; fi
  echo "downloading $m ..."
  curl -L --fail -o "models/$m.part" \
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$m"
  mv "models/$m.part" "models/$m"
done
ls -lh models/
