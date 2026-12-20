#!/usr/bin/env bash
# Полный возобновляемый конвейер дообучения NLLB-200 1.3B (шона → русский) и экспорта в ONNX.
#
# Запуск из рабочей папки (~/shona-mt или training/):
#   bash scripts/run_pipeline.sh                # полный прогон v4 (master_pool + mt560 + Belebele + обрезка словаря + INT8)
#   bash scripts/run_pipeline.sh --fresh        # очистить прошлые результаты и начать начисто
#   bash scripts/run_pipeline.sh --no-prune     # без обрезки словаря (оставить все 256k токенов)
#   bash scripts/run_pipeline.sh --int4         # то же + версия INT4
#   bash scripts/run_pipeline.sh --smoke-test   # быстрая проверка всех шагов за 10–15 мин (отдельные файлы)
#
# Рекомендуется запускать внутри tmux:
#   tmux new -s train 'cd ~/shona-mt && bash scripts/run_pipeline.sh --fresh; exec bash'
set -euo pipefail

export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false

stage() {
  local idx="$1" total="$2" pct="$3" title="$4"
  local width=20 filled=$(( pct * 20 / 100 )) empty bar=""
  empty=$(( width - filled ))
  for ((i=0; i<filled; i++)); do bar+="█"; done
  for ((i=0; i<empty; i++)); do bar+="░"; done
  echo
  printf "========================================================================\n"
  printf "[%2d/%d | %3d%%] [%s] %s (%s)\n" "$idx" "$total" "$pct" "$bar" "$title" "$(date +%H:%M:%S)"
  printf "========================================================================\n"
}

VENV_TRAIN="${VENV_TRAIN:-$HOME/venvs/train}"
VENV_EXPORT="${VENV_EXPORT:-$HOME/venvs/export}"
SYNTH_LIMIT=120000
EVAL_LIMIT=0
MAX_STEPS=-1
EVAL_STEPS=1000
EXPORT_INT4=""
MODEL_NAME="nllb-1.3b-snru"
SMOKE=0
FRESH=0
PRUNE=1

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke-test)
      SMOKE=1
      SYNTH_LIMIT=2000
      EVAL_LIMIT=100
      MAX_STEPS=100
      EVAL_STEPS=50
      MODEL_NAME="nllb-1.3b-smoke"
      shift
      ;;
    --fresh)
      FRESH=1
      shift
      ;;
    --int4)
      EXPORT_INT4="int4"
      shift
      ;;
    --no-prune)
      PRUNE=0
      shift
      ;;
    --synth-limit)
      SYNTH_LIMIT="$2"
      shift 2
      ;;
    --name)
      MODEL_NAME="$2"
      shift 2
      ;;
    *)
      echo "Неизвестный аргумент: $1"
      exit 1
      ;;
  esac
done

mkdir -p out models
LOG="out/pipeline-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "=== Старт конвейера ($(date)) | smoke=$SMOKE | fresh=$FRESH | prune=$PRUNE | synth_limit=$SYNTH_LIMIT | int4=${EXPORT_INT4:-no} ==="

TRAIN_PY="$VENV_TRAIN/bin/python"
if [ ! -x "$TRAIN_PY" ]; then
  echo "ОШИБКА: не найдено окружение $VENV_TRAIN. Сначала выполните scripts/setup_wsl.sh"
  exit 1
fi

if [ "$FRESH" -eq 1 ] && [ "$SMOKE" -eq 0 ]; then
  echo
  echo ">>> [--fresh] Очищаю прошлые артефакты (синтетика, мастер-пул, смесь, LoRA, слияние, eval-отчёты)..."
  rm -rf \
    data/clean/bible.filtered.tsv \
    data/clean/gold.part.tsv \
    data/clean/gold.synth.* \
    data/clean/mt560.part.tsv \
    data/clean/ft.part.tsv \
    data/clean/nllb.part.tsv \
    data/clean/cc.part.tsv \
    data/clean/master_pool.scored.tsv \
    data/clean/synth.part.tsv \
    data/clean/synth.sna-rus.tsv \
    data/clean/synth.sna-rus.eng-rus.tsv \
    data/clean/synth.sna-rus.scored.tsv \
    data/clean/synth.scored.tsv \
    data/train/train.jsonl \
    data/train/dev.jsonl \
    models/lora-1.3b \
    models/merged-1.3b \
    models/merged-1.3b-pruned \
    out/eval-base.json \
    out/eval-lora.json \
    out/eval-base-ntrex.json \
    out/eval-lora-ntrex.json \
    out/eval-base-fleurs.json \
    out/eval-lora-fleurs.json
fi

# Разделяем файлы smoke-test и полного прогона, чтобы тест никогда не портил полный запуск.
if [ "$SMOKE" -eq 1 ]; then
  SYNTH_OUT="data/clean/synth.smoke.tsv"
  SYNTH_PART="data/clean/synth.smoke.part.tsv"
  TRAIN_JSONL="data/train/train.smoke.jsonl"
  DEV_JSONL="data/train/dev.smoke.jsonl"
  BASE_NAME="base-smoke"
  LORA_NAME="lora-smoke"
  LORA_OUT="models/lora-smoke"
else
  SYNTH_OUT="data/clean/synth.sna-rus.tsv"
  SYNTH_PART="data/clean/synth.part.tsv"
  TRAIN_JSONL="data/train/train.jsonl"
  DEV_JSONL="data/train/dev.jsonl"
  BASE_NAME="base"
  LORA_NAME="lora"
  LORA_OUT="models/lora-1.3b"
fi

stage 1 10 5 "Проверка GPU"
"$TRAIN_PY" scripts/00_check_gpu.py

stage 2 10 10 "Проверка данных и очистка (02_clean.py)"
if [ ! -f data/raw/flores/devtest.sna_Latn.txt ]; then
  echo "Пробую скачать FLORES+ (если вы уже выполнили hf auth login)..."
  if "$TRAIN_PY" scripts/01_download.py; then
    echo "FLORES+ скачан, перепрогоняю очистку для исключения пересечений..."
    "$TRAIN_PY" scripts/02_clean.py
  else
    echo "FLORES+ недоступен без входа в Hugging Face — продолжаем на готовом NTREX-128!"
  fi
fi
if [ "$FRESH" -eq 1 ] || [ ! -f data/clean/bible.sna-rus.tsv ] || [ ! -f data/clean/nllb.eng-sna.tsv ] || [ ! -f data/clean/gold.eng-sna.tsv ] || [ ! -f data/clean/direct_human.sna-rus.tsv ]; then
  "$TRAIN_PY" scripts/02_clean.py
fi

stage 3 10 25 "Перевод en→ru учителем + единое сито LaBSE (03_synthetic.py)"
if [ "$SMOKE" -eq 1 ]; then
  "$TRAIN_PY" scripts/03_synthetic.py --limit "$SYNTH_LIMIT" --out "$SYNTH_OUT" --part "$SYNTH_PART" --skip-gold
else
  MASTER_OUT="data/clean/master_pool.scored.tsv"
  MASTER_LINES=0
  [ -f "$MASTER_OUT" ] && MASTER_LINES="$(wc -l < "$MASTER_OUT")"
  if [ "$MASTER_LINES" -ge 30000 ]; then
    echo "Уже есть $MASTER_OUT ($MASTER_LINES строк), пропускаю (для пересборки запустите с --fresh)."
  else
    "$TRAIN_PY" scripts/03_synthetic.py --out "$SYNTH_OUT" --part "$SYNTH_PART" --master-out "$MASTER_OUT"
  fi
fi

stage 4 10 35 "Сборка обучающей смеси v4 (04_make_dataset.py)"
if [ "$SMOKE" -eq 1 ]; then
  "$TRAIN_PY" scripts/04_make_dataset.py \
    --no-master --synth "$SYNTH_OUT" --gold-synth /nonexistent --train-out "$TRAIN_JSONL" --dev-out "$DEV_JSONL" \
    --english-pairs 1000 --en-ru-pairs 500 --bible-max 500 --dev-size 100 --fleurs-dev-size 0
else
  "$TRAIN_PY" scripts/04_make_dataset.py \
    --master data/clean/master_pool.scored.tsv --synth "$SYNTH_OUT" --train-out "$TRAIN_JSONL" --dev-out "$DEV_JSONL"
fi

stage 5 10 45 "Базовый замер качества исходной модели"
BASE_JSON="out/eval-$BASE_NAME.json"
EVAL_ARGS=()
[ "$EVAL_LIMIT" -gt 0 ] && EVAL_ARGS+=(--limit "$EVAL_LIMIT")
NEED_BASE_EVAL=0
if [ "$SMOKE" -eq 1 ] || [ ! -s "$BASE_JSON" ]; then
  NEED_BASE_EVAL=1
elif ! "$TRAIN_PY" -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); sys.exit(0 if d.get("n", 0) >= 500 else 1)' "$BASE_JSON"; then
  echo "ВНИМАНИЕ: в $BASE_JSON неполный замер (n < 500, вероятно от smoke-test). Пересчитываю полный базовый замер..."
  NEED_BASE_EVAL=1
fi
if [ "$NEED_BASE_EVAL" -eq 1 ]; then
  "$TRAIN_PY" scripts/06_evaluate.py --name "$BASE_NAME" "${EVAL_ARGS[@]}"
else
  echo "Уже есть полный $BASE_JSON, пропускаю."
fi

stage 6 10 65 "Дообучение LoRA (NLLB-200 1.3B)"
if [ "$SMOKE" -eq 0 ] && [ -f "$LORA_OUT/final/adapter_config.json" ]; then
  echo "Уже есть $LORA_OUT/final, пропускаю обучение."
else
  TRAIN_ARGS=(--out "$LORA_OUT" --train "$TRAIN_JSONL" --dev "$DEV_JSONL" --eval-steps "$EVAL_STEPS")
  [ "$MAX_STEPS" -gt 0 ] && TRAIN_ARGS+=(--max-steps "$MAX_STEPS")
  if [ "$SMOKE" -eq 0 ] && [ -d "$LORA_OUT/checkpoints" ] && ls "$LORA_OUT/checkpoints"/checkpoint-* >/dev/null 2>&1; then
    echo "Найдены контрольные точки — продолжаю с --resume"
    TRAIN_ARGS+=(--resume)
  fi
  "$TRAIN_PY" scripts/05_train.py "${TRAIN_ARGS[@]}"
fi

stage 7 10 75 "Финальная оценка качества (NTREX-128 + FLEURS)"
"$TRAIN_PY" scripts/06_evaluate.py --name "$LORA_NAME" --adapter "$LORA_OUT/final" "${EVAL_ARGS[@]}"
"$TRAIN_PY" scripts/compare_evals.py "out/eval-$BASE_NAME.json" "out/eval-$LORA_NAME.json"

# Если доступен FLORES+, оценим также на NTREX-128 (независимый новостной тест)
if [ "$SMOKE" -eq 0 ] && [ -f data/raw/flores/devtest.sna_Latn.txt ] && [ -f data/raw/ntrex/devtest.sna_Latn.txt ]; then
  echo
  echo ">>> [Доп. тест] Независимая проверка на NTREX-128 (новости, 1697 фраз)"
  [ -s out/eval-base-ntrex.json ] || "$TRAIN_PY" scripts/06_evaluate.py --name base-ntrex --benchmark ntrex
  "$TRAIN_PY" scripts/06_evaluate.py --name lora-ntrex --benchmark ntrex --adapter "$LORA_OUT/final"
  "$TRAIN_PY" scripts/compare_evals.py out/eval-base-ntrex.json out/eval-lora-ntrex.json
fi

# Независимая оценка на живой устной речи FLEURS (devtest, 342 фразы)
if [ "$SMOKE" -eq 0 ] && [ -f data/raw/fleurs/devtest.sna_Latn.txt ]; then
  echo
  echo ">>> [Доп. тест] Независимая проверка на FLEURS (устная речь, 342 фразы)"
  [ -s out/eval-base-fleurs.json ] || "$TRAIN_PY" scripts/06_evaluate.py --name base-fleurs --benchmark fleurs
  "$TRAIN_PY" scripts/06_evaluate.py --name lora-fleurs --benchmark fleurs --adapter "$LORA_OUT/final"
  "$TRAIN_PY" scripts/compare_evals.py out/eval-base-fleurs.json out/eval-lora-fleurs.json
fi

if [ "$SMOKE" -eq 1 ]; then
  echo
  echo "=== SMOKE-TEST ПРОЙДЕН УСПЕШНО! ==="
  echo "Теперь можно запускать полный прогон в tmux:"
  echo "  tmux new -s train 'cd $(pwd) && bash scripts/run_pipeline.sh; exec bash'"
  exit 0
fi

stage 8 10 82 "Слияние LoRA и обрезка словаря NLLB-200"
MERGED="models/merged-1.3b"
if [ -f "$MERGED/config.json" ] && [ -f "$MERGED/sentencepiece.bpe.model" ]; then
  echo "Уже есть $MERGED, пропускаю слияние."
else
  "$TRAIN_PY" scripts/07_merge.py --adapter "$LORA_OUT/final" --out "$MERGED"
fi

EXPORT_SRC="$MERGED"
if [ "$PRUNE" -eq 1 ]; then
  echo
  echo ">>> [Шаг 8б] Обрезка словаря NLLB-200 до шона + русский + английский (~35–45k токенов)"
  PRUNED="models/merged-1.3b-pruned"
  if [ -f "$PRUNED/app_config.json" ] && [ -f "$PRUNED/sentencepiece.bpe.model" ]; then
    echo "Уже есть $PRUNED, пропускаю обрезку словаря."
  else
    "$TRAIN_PY" scripts/07b_prune_vocab.py --model "$MERGED" --out "$PRUNED"
  fi
  EXPORT_SRC="$PRUNED"
fi

stage 9 10 92 "Экспорт ONNX INT8$( [ -n "$EXPORT_INT4" ] && echo ' + INT4' ) и сравнение с моделью приложения"
if [ ! -f "$VENV_EXPORT/bin/activate" ]; then
  echo "ОШИБКА: не найдено окружение экспорта $VENV_EXPORT. Выполните scripts/setup_wsl.sh"
  exit 1
fi
(
  # shellcheck disable=SC1091
  source "$VENV_EXPORT/bin/activate"
  bash scripts/08_export_for_app.sh "$EXPORT_SRC" "$MODEL_NAME" "$EXPORT_INT4"
)

stage 10 10 100 "Генерация отчёта статистики и копирование артефактов"
"$TRAIN_PY" scripts/generate_report.py || true

# Копируем итоговые артефакты обратно в папку проекта на Windows (если работали из ~/shona-mt)
if [ -f .source_training_dir ]; then
  SRC_TRAINING="$(cat .source_training_dir)"
  if [ -d "$SRC_TRAINING" ] && [ "$(realpath .)" != "$(realpath "$SRC_TRAINING")" ]; then
    echo "Копирую итоговые файлы и отчёты в $SRC_TRAINING/out/ ..."
    mkdir -p "$SRC_TRAINING/out"
    rm -rf "$SRC_TRAINING/out/$MODEL_NAME"
    cp -r "out/$MODEL_NAME" "$SRC_TRAINING/out/"
    if [ -n "$EXPORT_INT4" ] && [ -d "out/$MODEL_NAME-int4" ]; then
      rm -rf "$SRC_TRAINING/out/$MODEL_NAME-int4"
      cp -r "out/$MODEL_NAME-int4" "$SRC_TRAINING/out/"
    fi
    cp -f out/eval-*.json out/compare-*.txt out/EXECUTIVE_SUMMARY.md out/run_stats.json "$SRC_TRAINING/out/" 2>/dev/null || true
  fi
fi

echo
echo "=== ГОТОВО! ($(date)) ==="
echo "Файлы для приложения: out/$MODEL_NAME/"
echo "Отчёт сравнения:      out/compare-$MODEL_NAME.txt"
echo "Итоговый отчёт:       out/EXECUTIVE_SUMMARY.md"
