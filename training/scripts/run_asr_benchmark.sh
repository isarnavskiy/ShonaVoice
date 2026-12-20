#!/usr/bin/env bash
# Запуск сравнительного бенчмарка ASR-моделей на реальном аудио в WSL2 (RTX 5070 12 ГБ).
#
# Примеры (из ~/shona-mt):
#   bash scripts/run_asr_benchmark.sh
#   bash scripts/run_asr_benchmark.sh --include-e4b
#   bash scripts/run_asr_benchmark.sh --models mms,w2v-bert-shona,gemma4-e2b
#   bash scripts/run_asr_benchmark.sh --audio "/mnt/f/.../other.m4a"
set -euo pipefail

export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false

VENV_TRAIN="${VENV_TRAIN:-$HOME/venvs/train}"
TRAIN_PY="$VENV_TRAIN/bin/python"
TRAIN_PIP="$VENV_TRAIN/bin/pip"

if [ ! -x "$TRAIN_PY" ]; then
  echo "ОШИБКА: не найдено окружение $VENV_TRAIN. Сначала выполните scripts/setup_wsl.sh"
  exit 1
fi

mkdir -p out
LOG="out/asr-bench-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "=== Старт бенчмарка ASR для ShonaVoice ($(date)) ==="
"$TRAIN_PY" scripts/00_check_gpu.py

# Доустанавливаем лёгкие аудио-библиотеки при необходимости (PyAV несёт встроенный FFmpeg).
MISSING_PKGS=()
for pair in "av:av" "scipy:scipy" "soundfile:soundfile" "librosa:librosa" "PIL:pillow"; do
  mod="${pair%%:*}"
  pkg="${pair##*:}"
  "$TRAIN_PY" -c "import $mod" 2>/dev/null || MISSING_PKGS+=("$pkg")
done

if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
  echo ">>> Доустанавливаю аудио-зависимости в $VENV_TRAIN: ${MISSING_PKGS[*]} ..."
  "$TRAIN_PIP" install -q "${MISSING_PKGS[@]}"
fi

# Gemma4Processor в transformers 5.x требует torchvision (даже для чистого аудио).
# Фиксируем текущую версию torch через constraint-файл, чтобы pip не менял torch 2.15.0+cu132.
if ! "$TRAIN_PY" -c "import torchvision" 2>/dev/null; then
  TORCH_VER=$("$TRAIN_PY" -c "import torch; print(torch.__version__)")
  echo ">>> Доустанавливаю torchvision (фиксирую torch==$TORCH_VER)..."
  echo "torch==$TORCH_VER" > /tmp/shona-torch-pin.txt
  "$TRAIN_PIP" install -q -c /tmp/shona-torch-pin.txt torchvision || \
    "$TRAIN_PIP" install -q --no-deps torchvision
  rm -f /tmp/shona-torch-pin.txt
fi

"$TRAIN_PY" scripts/10_benchmark_asr.py "$@"

if [ -f .source_training_dir ]; then
  SRC_TRAINING="$(cat .source_training_dir)"
  if [ -d "$SRC_TRAINING" ] && [ "$(realpath .)" != "$(realpath "$SRC_TRAINING")" ]; then
    echo
    echo ">>> Копирую отчёты ASR-бенчмарка в $SRC_TRAINING/out/ ..."
    mkdir -p "$SRC_TRAINING/out"
    cp -f out/asr-bench-report.md out/asr-bench-results.json out/asr-bench-samples.txt "$SRC_TRAINING/out/" 2>/dev/null || true
  fi
fi

echo
echo "=== ГОТОВО! ($(date)) ==="
echo "Сводный отчёт (Markdown): out/asr-bench-report.md"
echo "Сравнение по фразам:      out/asr-bench-samples.txt"
echo "Полный JSON:              out/asr-bench-results.json"
