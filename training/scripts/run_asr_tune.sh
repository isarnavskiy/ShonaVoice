#!/usr/bin/env bash
# Быстрый (~2 мин) подбор оптимального веса словаря CtcDecoder (weight) и защиты цифр для sna-v2.onnx.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAINING_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$TRAINING_DIR/.." && pwd)"

ASR_DIR="${ASR_DIR:-/mnt/e/shona-asr}"
export HF_HOME="/mnt/e/hf_cache"
unset TMPDIR
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false

VENV_TRAIN="${VENV_TRAIN:-$HOME/venvs/train}"
VENV_EXPORT="${VENV_EXPORT:-$HOME/venvs/export}"

CAR_WAV="$ASR_DIR/tmp/car_audio_16k.wav"
REF_JSON="$TRAINING_DIR/asr_benchmark_ref.json"
PRIOR_JSON="$REPO_ROOT/app/src/main/resources/asr_language/sna.json"
QUALITY_JSON="$REPO_ROOT/docs/quality/shona-asr.json"

echo "=== [1/2] Кеширование logprobs sna-v2.onnx (ORT 1.22.0, ~40 сек) ==="
"$VENV_EXPORT/bin/python" "$SCRIPT_DIR/asr_05_tune_decoder.py" \
  --phase dump \
  --work-dir "$ASR_DIR" \
  --car-audio "$CAR_WAV" \
  --ref-json "$REF_JSON" \
  --quality-json "$QUALITY_JSON" "$@"

echo
echo "=== [2/2] Перебор weight 0.00..0.40 + сквозной перевод NLLB v4 (~30 сек) ==="
"$VENV_TRAIN/bin/python" "$SCRIPT_DIR/asr_05_tune_decoder.py" \
  --phase sweep \
  --work-dir "$ASR_DIR" \
  --prior "$PRIOR_JSON" "$@"

DEST_OUT="$TRAINING_DIR/out/asr-v2"
mkdir -p "$DEST_OUT"
cp -f "$ASR_DIR/out/asr-v2-tune.md" \
      "$ASR_DIR/out/asr-v2-tune.json" \
      "$ASR_DIR/out/asr-v2-tune-best-samples.txt" \
      "$DEST_OUT/"

echo
echo "=== ГОТОВО! Итоги скопированы в $DEST_OUT/asr-v2-tune.md ==="
