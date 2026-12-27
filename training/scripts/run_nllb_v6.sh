#!/usr/bin/env bash
# Полный возобновляемый конвейер дообучения контекстной модели NLLB-200 1.3B v6 ($0, дома на RTX 5070).
#
# Что нового в v6 относительно v5:
#   - 04b_build_context_pairs.py бесплатно извлекает настоящие соседние пары предложений
#     из локальных упорядоченных корпусов (YouTube custom, LAFAND/учебники gold, проза mt560,
#     многофразные строки master_pool) без утечки FLORES/NTREX/FLEURS.
#   - 04_make_dataset.py сохраняет ВСЕ данные v5 (реальные пары OmniASR ×3 + 15% склеек)
#     и добавляет контекстные пары формата `prev_ru ||| cur_sn → cur_ru` (и `prev_sn ||| cur_ru → cur_sn`),
#     включая 40% ASR-регистра и 12% случайного несвязанного контекста (защита от галлюцинаций).
#   - 05_train.py учит LoRA с --max-len 192 (--batch-size 8 --accum 4, эфф. батч 32).
#   - Автоматический A/B-тест: plain vs --context на NTREX-128 и 12-сегментной автозаписи WhatsApp
#     против v5, слияние, обрезка словаря, экспорт ONNX INT8 и автосинхронизация на диск F:.
#
# Запуск из ~/shona-mt внутри tmux:
#   tmux new -s v6 'cd ~/shona-mt && bash scripts/run_nllb_v6.sh; exec bash'
set -euo pipefail

# Критично для WSL2 + PyTorch DataLoader: TMPDIR не должен указывать на /mnt/* (NTFS -> AF_UNIX error)
unset TMPDIR
export HF_HOME="${HF_HOME:-/mnt/e/hf_cache}"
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
ASR_WORK_DIR="${ASR_WORK_DIR:-/mnt/e/shona-asr}"
OMNI_REPEAT=3
CONCAT_SHARE=0.15
CONTEXT_MAX=60000
CONTEXT_REV_MAX=15000
EVAL_STEPS=1000
FRESH=0
SKIP_EXPORT=0
MODEL_NAME="nllb-1.3b-v6"

while [ $# -gt 0 ]; do
  case "$1" in
    --fresh) FRESH=1; shift ;;
    --context-max) CONTEXT_MAX="$2"; shift 2 ;;
    --context-rev-max) CONTEXT_REV_MAX="$2"; shift 2 ;;
    --skip-export) SKIP_EXPORT=1; shift ;;
    *) echo "Неизвестный аргумент: $1"; exit 1 ;;
  esac
done

mkdir -p out models data/train data/clean
LOG="out/pipeline-v6-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

TRAIN_PY="$VENV_TRAIN/bin/python"
if [ ! -x "$TRAIN_PY" ]; then
  echo "ОШИБКА: не найдено окружение $VENV_TRAIN."
  exit 1
fi

echo "=== Старт конвейера NLLB-1.3B v6 (контекст, \$0) ($(date)) | ctx_max=$CONTEXT_MAX | fresh=$FRESH ==="

if [ "$FRESH" -eq 1 ]; then
  echo ">>> [--fresh] Очищаю промежуточные артефакты v6..."
  rm -rf \
    data/clean/context_pairs.tsv \
    data/train/train_v6.jsonl \
    data/train/dev_v6.jsonl \
    models/lora-1.3b-v6 \
    models/merged-1.3b-v6 \
    models/merged-1.3b-v6-pruned \
    out/eval-lora-v6*.json \
    "out/$MODEL_NAME"
fi

MASTER="data/clean/master_pool.scored.tsv"
OMNI_TSV="data/clean/omniasr_noise.sna-rus.tsv"
CTX_TSV="data/clean/context_pairs.tsv"
TRAIN_JSONL="data/train/train_v6.jsonl"
DEV_JSONL="data/train/dev_v6.jsonl"
LORA_OUT="models/lora-1.3b-v6"
MERGED="models/merged-1.3b-v6"
PRUNED="models/merged-1.3b-v6-pruned"

stage 1 9 5 "Проверка GPU и готовых данных v4/v5"
"$TRAIN_PY" scripts/00_check_gpu.py
if [ ! -s "$MASTER" ]; then
  echo "ОШИБКА: не найден $MASTER."
  exit 1
fi
echo "Найден $MASTER ($(wc -l < "$MASTER") строк)"
if [ -s "$OMNI_TSV" ]; then
  echo "Переиспользую готовые пары OmniASR из v5: $OMNI_TSV ($(wc -l < "$OMNI_TSV") пар)"
else
  echo "ВНИМАНИЕ: $OMNI_TSV не найден — продолжаю без пар OmniASR."
fi

stage 2 9 12 "Извлечение последовательных контекстных пар с диска (04b_build_context_pairs.py)"
if [ -s "$CTX_TSV" ]; then
  echo "Уже есть $CTX_TSV ($(wc -l < "$CTX_TSV") пар), пропускаю."
else
  "$TRAIN_PY" scripts/04b_build_context_pairs.py --master "$MASTER" --out "$CTX_TSV"
fi

stage 3 9 20 "Сборка обучающей смеси v6 с контекстом (04_make_dataset.py)"
MAKE_ARGS=(
  --master "$MASTER"
  --concat-share "$CONCAT_SHARE"
  --context-pairs "$CTX_TSV"
  --context-max "$CONTEXT_MAX"
  --context-rev-max "$CONTEXT_REV_MAX"
  --context-dev
  --train-out "$TRAIN_JSONL"
  --dev-out "$DEV_JSONL"
)
[ -s "$OMNI_TSV" ] && MAKE_ARGS+=(--omniasr-pairs "$OMNI_TSV" --omniasr-repeat "$OMNI_REPEAT")
"$TRAIN_PY" scripts/04_make_dataset.py "${MAKE_ARGS[@]}"

stage 4 9 55 "Дообучение LoRA NLLB-200 1.3B v6 (max_len=192, batch=8×4)"
if [ -f "$LORA_OUT/final/adapter_config.json" ]; then
  echo "Уже есть $LORA_OUT/final, пропускаю обучение."
else
  TRAIN_ARGS=(
    --out "$LORA_OUT"
    --train "$TRAIN_JSONL"
    --dev "$DEV_JSONL"
    --batch-size 8
    --accum 4
    --max-len 192
    --eval-steps "$EVAL_STEPS"
  )
  if [ -d "$LORA_OUT/checkpoints" ] && ls "$LORA_OUT/checkpoints"/checkpoint-* >/dev/null 2>&1; then
    echo "Найдены контрольные точки v6 — продолжаю с --resume"
    TRAIN_ARGS+=(--resume)
  fi
  "$TRAIN_PY" scripts/05_train.py "${TRAIN_ARGS[@]}"
fi

stage 5 9 72 "Оценка v6: plain vs --context на NTREX-128 и FLEURS (против v5)"
if [ -f data/raw/ntrex/devtest.sna_Latn.txt ]; then
  [ -s out/eval-lora-v6-ntrex.json ] || "$TRAIN_PY" scripts/06_evaluate.py --name lora-v6-ntrex --benchmark ntrex --adapter "$LORA_OUT/final"
  [ -s out/eval-lora-v6-ntrex-ctx.json ] || "$TRAIN_PY" scripts/06_evaluate.py --name lora-v6-ntrex-ctx --benchmark ntrex --adapter "$LORA_OUT/final" --context --no-pivot
  if [ -s out/eval-lora-v5-ntrex.json ]; then
    echo ">>> NTREX plain: v5 vs v6"
    "$TRAIN_PY" scripts/compare_evals.py out/eval-lora-v5-ntrex.json out/eval-lora-v6-ntrex.json
    echo ">>> NTREX plain(v5) vs context(v6)"
    "$TRAIN_PY" scripts/compare_evals.py out/eval-lora-v5-ntrex.json out/eval-lora-v6-ntrex-ctx.json
  fi
  echo ">>> NTREX v6: plain vs context"
  "$TRAIN_PY" scripts/compare_evals.py out/eval-lora-v6-ntrex.json out/eval-lora-v6-ntrex-ctx.json
fi

if [ -f data/raw/fleurs/devtest.sna_Latn.txt ]; then
  [ -s out/eval-lora-v6-fleurs.json ] || "$TRAIN_PY" scripts/06_evaluate.py --name lora-v6-fleurs --benchmark fleurs --adapter "$LORA_OUT/final"
  if [ -s out/eval-lora-v5-fleurs.json ]; then
    echo ">>> FLEURS plain: v5 vs v6"
    "$TRAIN_PY" scripts/compare_evals.py out/eval-lora-v5-fleurs.json out/eval-lora-v6-fleurs.json
  fi
fi

stage 6 9 80 "Слияние LoRA v6 и обрезка словаря (07_merge.py + 07b_prune_vocab.py)"
if [ -f "$MERGED/config.json" ] && [ -f "$MERGED/sentencepiece.bpe.model" ]; then
  echo "Уже есть $MERGED, пропускаю слияние."
else
  "$TRAIN_PY" scripts/07_merge.py --adapter "$LORA_OUT/final" --out "$MERGED"
fi

if [ -f "$PRUNED/app_config.json" ] && [ -f "$PRUNED/sentencepiece.bpe.model" ]; then
  echo "Уже есть $PRUNED, пропускаю обрезку словаря."
else
  "$TRAIN_PY" scripts/07b_prune_vocab.py --model "$MERGED" --out "$PRUNED"
fi

stage 7 9 88 "Сквозной A/B тест автозаписи WhatsApp: plain vs --context (OmniASR 1B v2 + NLLB v6)"
"$TRAIN_PY" scripts/asr_06_eval_omniasr.py \
  --work-dir "$ASR_WORK_DIR" \
  --models 1b \
  --car-only \
  --skip-mms-v2 \
  --skip-gtcrn \
  --context \
  --threads 4 \
  --nllb-dir "$PRUNED"

stage 8 9 95 "Экспорт ONNX INT8 для Android (08_export_for_app.sh → out/$MODEL_NAME)"
if [ "$SKIP_EXPORT" -eq 0 ]; then
  if [ ! -f "$VENV_EXPORT/bin/activate" ]; then
    echo "ОШИБКА: не найдено окружение экспорта $VENV_EXPORT."
    exit 1
  fi
  (
    # shellcheck disable=SC1091
    source "$VENV_EXPORT/bin/activate"
    bash scripts/08_export_for_app.sh "$PRUNED" "$MODEL_NAME"
  )
else
  echo "Экспорт ONNX пропущен (--skip-export)."
fi

stage 9 9 100 "Копирование артефактов v6 в репозиторий ShonaVoice"
sync_v6_outputs() {
  local dest_training="$1"
  [ -n "$dest_training" ] && [ -d "$dest_training" ] || return 0
  [ "$(realpath .)" != "$(realpath "$dest_training")" ] || return 0
  echo "Копирую $MODEL_NAME и отчёты в $dest_training/out/ ..."
  mkdir -p "$dest_training/out/omniasr-eval-v6"
  if [ -d "out/$MODEL_NAME" ]; then
    rm -rf "$dest_training/out/$MODEL_NAME"
    cp -r "out/$MODEL_NAME" "$dest_training/out/"
  fi
  cp -f out/eval-lora-v6*.json "out/compare-$MODEL_NAME.txt" "$dest_training/out/" 2>/dev/null || true
  cp -f "$ASR_WORK_DIR/out"/omniasr-eval-* "$dest_training/out/omniasr-eval-v6/" 2>/dev/null || true
}

SRC_TRAINING=""
if [ -f .source_training_dir ]; then
  SRC_TRAINING="$(cat .source_training_dir)"
elif [ -d "ShonaVoice/training" ]; then
  SRC_TRAINING="$(realpath ShonaVoice/training)"
fi
sync_v6_outputs "$SRC_TRAINING"

WIN_TRAINING="/mnt/f/Projects/02 Личное/08 Переводчик Шона/training"
if [ -d "$WIN_TRAINING" ]; then
  if [ -z "$SRC_TRAINING" ] || [ "$(realpath "$WIN_TRAINING")" != "$(realpath "$SRC_TRAINING")" ]; then
    sync_v6_outputs "$WIN_TRAINING"
  fi
fi

echo
echo "=== ГОТОВО NLLB-1.3B v6! ($(date)) ==="
echo "ONNX INT8 для приложения: out/$MODEL_NAME/"
echo "Лог запуска:              $LOG"
