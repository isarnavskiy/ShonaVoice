#!/usr/bin/env bash
# Запуск сравнительного замера моделей-кандидатов на RTX 5070 с логированием и копированием отчётов на диск F:.
#
# Примеры (из ~/shona-mt):
#   bash scripts/run_benchmark.sh
#   bash scripts/run_benchmark.sh --limit 300 --models nllb-3.3b,madlad-3b,gemma4-e4b,translategemma-4b
#   bash scripts/run_benchmark.sh --models translategemma-4b
set -euo pipefail

VENV_TRAIN="${VENV_TRAIN:-$HOME/venvs/train}"
TRAIN_PY="$VENV_TRAIN/bin/python"
if [ ! -x "$TRAIN_PY" ]; then
  echo "ОШИБКА: не найдено окружение $VENV_TRAIN. Сначала выполните scripts/setup_wsl.sh"
  exit 1
fi

mkdir -p out
LOG="out/bench-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "=== Старт сравнительного бенчмарка ($(date)) ==="
"$TRAIN_PY" scripts/00_check_gpu.py
"$TRAIN_PY" -c "import PIL" 2>/dev/null || "$VENV_TRAIN/bin/pip" install -q pillow
"$TRAIN_PY" scripts/09_benchmark_candidates.py "$@"

if [ -f .source_training_dir ]; then
  SRC_TRAINING="$(cat .source_training_dir)"
  if [ -d "$SRC_TRAINING" ] && [ "$(realpath .)" != "$(realpath "$SRC_TRAINING")" ]; then
    echo
    echo ">>> Копирую результаты бенчмарка в $SRC_TRAINING/out/ ..."
    mkdir -p "$SRC_TRAINING/out"
    cp -f out/bench-*.json out/bench-summary.txt out/bench-samples.txt "$SRC_TRAINING/out/" 2>/dev/null || true
  fi
fi

echo
echo "=== ГОТОВО! ($(date)) ==="
echo "Сводная таблица: out/bench-summary.txt"
echo "Примеры глазами: out/bench-samples.txt"
