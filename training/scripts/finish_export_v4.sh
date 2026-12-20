#!/usr/bin/env bash
# Завершение экспорта v4 после уже пройденного обучения и слияния (models/merged-1.3b).
# Не перезапускает обучение и оценку — только обрезка словаря, экспорт ONNX INT8,
# сравнение с текущей моделью приложения, генерация отчёта статистики и копирование на диск F:.
#
# Запуск из ~/shona-mt:
#   bash scripts/finish_export_v4.sh
#   bash scripts/finish_export_v4.sh --int4    # дополнительно собрать версию INT4
set -euo pipefail

export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false

VENV_TRAIN="${VENV_TRAIN:-$HOME/venvs/train}"
VENV_EXPORT="${VENV_EXPORT:-$HOME/venvs/export}"
MODEL_NAME="${MODEL_NAME:-nllb-1.3b-snru}"
EXPORT_INT4=""

while [ $# -gt 0 ]; do
  case "$1" in
    --int4) EXPORT_INT4="int4"; shift ;;
    --name) MODEL_NAME="$2"; shift 2 ;;
    *) echo "Неизвестный аргумент: $1"; exit 1 ;;
  esac
done

mkdir -p out
LOG="out/finish-v4-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

stage() {
  local idx="$1" total="$2" pct="$3" title="$4"
  local width=20 filled=$(( pct * 20 / 100 )) empty bar=""
  empty=$(( width - filled ))
  for ((i=0; i<filled; i++)); do bar+="█"; done
  for ((i=0; i<empty; i++)); do bar+="░"; done
  echo
  printf "========================================================================\n"
  printf "[%d/%d | %3d%%] [%s] %s (%s)\n" "$idx" "$total" "$pct" "$bar" "$title" "$(date +%H:%M:%S)"
  printf "========================================================================\n"
}

TRAIN_PY="$VENV_TRAIN/bin/python"
if [ ! -x "$TRAIN_PY" ]; then
  echo "ОШИБКА: не найдено окружение $VENV_TRAIN."
  exit 1
fi
if [ ! -f "models/merged-1.3b/config.json" ]; then
  echo "ОШИБКА: не найдена слитая модель models/merged-1.3b."
  echo "Проверьте, что вы находитесь в папке ~/shona-mt (cd ~/shona-mt)."
  exit 1
fi

stage 1 5 10 "Итоговые таблицы качества v4 (NTREX-128 и FLEURS)"
if [ -f out/eval-base.json ] && [ -f out/eval-lora.json ]; then
  "$TRAIN_PY" scripts/compare_evals.py out/eval-base.json out/eval-lora.json
fi
if [ -f out/eval-base-fleurs.json ] && [ -f out/eval-lora-fleurs.json ]; then
  echo
  "$TRAIN_PY" scripts/compare_evals.py out/eval-base-fleurs.json out/eval-lora-fleurs.json
fi

stage 2 5 30 "Обрезка словаря NLLB-200 и проверка переводов (07b_prune_vocab.py)"
rm -rf models/merged-1.3b-pruned
"$TRAIN_PY" scripts/07b_prune_vocab.py \
  --model models/merged-1.3b \
  --out models/merged-1.3b-pruned

stage 3 5 75 "Экспорт ONNX INT8$( [ -n "$EXPORT_INT4" ] && echo ' + INT4' ) и сравнение с моделью приложения (~15 мин)"
if [ ! -f "$VENV_EXPORT/bin/activate" ]; then
  echo "ОШИБКА: не найдено окружение экспорта $VENV_EXPORT."
  exit 1
fi
(
  # shellcheck disable=SC1091
  source "$VENV_EXPORT/bin/activate"
  bash scripts/08_export_for_app.sh models/merged-1.3b-pruned "$MODEL_NAME" "$EXPORT_INT4"
)

stage 4 5 90 "Сбор итоговой статистики и отчёта для руководства (generate_report.py)"
"$TRAIN_PY" scripts/generate_report.py

stage 5 5 100 "Копирование готовой модели и отчётов обратно в проект на диск F:"
if [ -f .source_training_dir ]; then
  SRC_TRAINING="$(cat .source_training_dir)"
  if [ -d "$SRC_TRAINING" ] && [ "$(realpath .)" != "$(realpath "$SRC_TRAINING")" ]; then
    mkdir -p "$SRC_TRAINING/out"
    rm -rf "$SRC_TRAINING/out/$MODEL_NAME"
    cp -r "out/$MODEL_NAME" "$SRC_TRAINING/out/"
    if [ -n "$EXPORT_INT4" ] && [ -d "out/$MODEL_NAME-int4" ]; then
      rm -rf "$SRC_TRAINING/out/$MODEL_NAME-int4"
      cp -r "out/$MODEL_NAME-int4" "$SRC_TRAINING/out/"
    fi
    cp -f out/eval-*.json out/compare-*.txt out/EXECUTIVE_SUMMARY.md out/run_stats.json "$SRC_TRAINING/out/" 2>/dev/null || true
    echo "Скопировано в $SRC_TRAINING/out/"
  fi
fi

echo
echo "=== ВСЁ ГОТОВО! ($(date)) ==="
echo "Готовая модель для Android: out/$MODEL_NAME/"
echo "Отчёт для руководства:      out/EXECUTIVE_SUMMARY.md"
echo "Статистика (JSON):          out/run_stats.json"
echo "Полный лог:                 $LOG"
