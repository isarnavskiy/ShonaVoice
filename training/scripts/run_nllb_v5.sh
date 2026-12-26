#!/usr/bin/env bash
# Полный возобновляемый конвейер дообучения NLLB-200 1.3B v5 под реальный выход OmniASR 1B v2.
#
# Что нового в v5 относительно v4:
#   - 03b_gen_omniasr_pairs.py прогоняет до 5 000 реальных клипов (Kittech + FLEURS + WaxalNLP)
#     через OmniASR-1B-v2 INT8 (с шумом/гулом/ФВЧ) и учит NLLB переводить реальные ошибки ASR
#     напрямую в чистый русский (только sn→ru, чтобы не портить генерацию шона в ru→sn).
#   - 04_make_dataset.py добавляет 15% двухфразовых склеек без пунктуации (длинная живая речь).
#   - Автоматическая оценка на NTREX-128, FLEURS и реальной автозаписи WhatsApp (OmniASR + NLLB v5)
#     против v4 + обрезка словаря + экспорт ONNX INT8 в out/nllb-1.3b-v5/.
#
# Запуск из ~/shona-mt внутри tmux:
#   tmux new -s v5 'cd ~/shona-mt && bash scripts/run_nllb_v5.sh; exec bash'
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
MAX_CLIPS=5000
THREADS=8
BATCH_SIZE=16
OMNI_REPEAT=3
CONCAT_SHARE=0.15
EVAL_STEPS=1000
FRESH=0
SKIP_EXPORT=0
MODEL_NAME="nllb-1.3b-v5"

while [ $# -gt 0 ]; do
  case "$1" in
    --fresh) FRESH=1; shift ;;
    --max-clips) MAX_CLIPS="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --omni-repeat) OMNI_REPEAT="$2"; shift 2 ;;
    --concat-share) CONCAT_SHARE="$2"; shift 2 ;;
    --skip-export) SKIP_EXPORT=1; shift ;;
    *) echo "Неизвестный аргумент: $1"; exit 1 ;;
  esac
done

mkdir -p out models data/train data/clean
LOG="out/pipeline-v5-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

TRAIN_PY="$VENV_TRAIN/bin/python"
if [ ! -x "$TRAIN_PY" ]; then
  echo "ОШИБКА: не найдено окружение $VENV_TRAIN."
  exit 1
fi

echo "=== Старт конвейера NLLB-1.3B v5 ($(date)) | max_clips=$MAX_CLIPS | threads=$THREADS | fresh=$FRESH ==="

if [ "$FRESH" -eq 1 ]; then
  echo ">>> [--fresh] Очищаю промежуточные артефакты v5 (сохраняя кэш OmniASR при желании вручную)..."
  rm -rf \
    data/clean/omniasr_noise.sna-rus.tsv \
    data/train/train_v5.jsonl \
    data/train/dev_v5.jsonl \
    models/lora-1.3b-v5 \
    models/merged-1.3b-v5 \
    models/merged-1.3b-v5-pruned \
    out/eval-lora-v5*.json \
    "out/$MODEL_NAME"
fi

MASTER="data/clean/master_pool.scored.tsv"
OMNI_TSV="data/clean/omniasr_noise.sna-rus.tsv"
TRAIN_JSONL="data/train/train_v5.jsonl"
DEV_JSONL="data/train/dev_v5.jsonl"
LORA_OUT="models/lora-1.3b-v5"
MERGED="models/merged-1.3b-v5"
PRUNED="models/merged-1.3b-v5-pruned"

stage 1 9 5 "Проверка GPU и готового мастер-пула v4"
"$TRAIN_PY" scripts/00_check_gpu.py
if [ ! -s "$MASTER" ]; then
  echo "ОШИБКА: не найден $MASTER. Сначала выполните базовый конвейер (03_synthetic.py)."
  exit 1
fi
echo "Найден $MASTER ($(wc -l < "$MASTER") строк)"

stage 2 9 20 "Генерация реальных пар OmniASR-1B-v2 → чистый русский (03b_gen_omniasr_pairs.py)"
OMNI_LINES=0
[ -f "$OMNI_TSV" ] && OMNI_LINES="$(wc -l < "$OMNI_TSV")"
if [ "$OMNI_LINES" -ge 1000 ]; then
  echo "Уже есть $OMNI_TSV ($OMNI_LINES пар), пропускаю."
else
  "$TRAIN_PY" scripts/03b_gen_omniasr_pairs.py \
    --manifest "$ASR_WORK_DIR/data/manifests/train.jsonl" \
    --max-clips "$MAX_CLIPS" \
    --threads "$THREADS" \
    --batch-size "$BATCH_SIZE" \
    --out "$OMNI_TSV"
fi

stage 3 9 30 "Сборка обучающей смеси v5 (04_make_dataset.py)"
"$TRAIN_PY" scripts/04_make_dataset.py \
  --master "$MASTER" \
  --omniasr-pairs "$OMNI_TSV" \
  --omniasr-repeat "$OMNI_REPEAT" \
  --concat-share "$CONCAT_SHARE" \
  --train-out "$TRAIN_JSONL" \
  --dev-out "$DEV_JSONL"

stage 4 9 55 "Дообучение LoRA NLLB-200 1.3B v5 (05_train.py)"
if [ -f "$LORA_OUT/final/adapter_config.json" ]; then
  echo "Уже есть $LORA_OUT/final, пропускаю обучение."
else
  TRAIN_ARGS=(--out "$LORA_OUT" --train "$TRAIN_JSONL" --dev "$DEV_JSONL" --eval-steps "$EVAL_STEPS")
  if [ -d "$LORA_OUT/checkpoints" ] && ls "$LORA_OUT/checkpoints"/checkpoint-* >/dev/null 2>&1; then
    echo "Найдены контрольные точки v5 — продолжаю с --resume"
    TRAIN_ARGS+=(--resume)
  fi
  "$TRAIN_PY" scripts/05_train.py "${TRAIN_ARGS[@]}"
fi

stage 5 9 70 "Оценка качества v5 на NTREX-128 и FLEURS (против v4)"
if [ -f data/raw/ntrex/devtest.sna_Latn.txt ]; then
  [ -s out/eval-lora-v5-ntrex.json ] || "$TRAIN_PY" scripts/06_evaluate.py --name lora-v5-ntrex --benchmark ntrex --adapter "$LORA_OUT/final"
  if [ -s out/eval-lora-ntrex.json ]; then
    "$TRAIN_PY" scripts/compare_evals.py out/eval-lora-ntrex.json out/eval-lora-v5-ntrex.json
  elif [ -s out/eval-lora.json ]; then
    "$TRAIN_PY" scripts/compare_evals.py out/eval-lora.json out/eval-lora-v5-ntrex.json
  fi
fi

if [ -f data/raw/fleurs/devtest.sna_Latn.txt ]; then
  [ -s out/eval-lora-v5-fleurs.json ] || "$TRAIN_PY" scripts/06_evaluate.py --name lora-v5-fleurs --benchmark fleurs --adapter "$LORA_OUT/final"
  if [ -s out/eval-lora-fleurs.json ]; then
    "$TRAIN_PY" scripts/compare_evals.py out/eval-lora-fleurs.json out/eval-lora-v5-fleurs.json
  fi
fi

stage 6 9 80 "Слияние LoRA v5 и обрезка словаря (07_merge.py + 07b_prune_vocab.py)"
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

stage 7 9 88 "Сквозной тест реальной автозаписи WhatsApp (OmniASR 1B v2 + NLLB v5)"
"$TRAIN_PY" scripts/asr_06_eval_omniasr.py \
  --work-dir "$ASR_WORK_DIR" \
  --models 1b \
  --car-only \
  --skip-mms-v2 \
  --skip-gtcrn \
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

stage 9 9 100 "Копирование артефактов v5 в репозиторий ShonaVoice"
sync_v5_outputs() {
  local dest_training="$1"
  [ -n "$dest_training" ] && [ -d "$dest_training" ] || return 0
  [ "$(realpath .)" != "$(realpath "$dest_training")" ] || return 0
  echo "Копирую $MODEL_NAME и отчёты в $dest_training/out/ ..."
  mkdir -p "$dest_training/out/omniasr-eval"
  if [ -d "out/$MODEL_NAME" ]; then
    rm -rf "$dest_training/out/$MODEL_NAME"
    cp -r "out/$MODEL_NAME" "$dest_training/out/"
  fi
  cp -f out/eval-lora-v5*.json "out/compare-$MODEL_NAME.txt" "$dest_training/out/" 2>/dev/null || true
  cp -f "$ASR_WORK_DIR/out"/omniasr-eval-* "$dest_training/out/omniasr-eval/" 2>/dev/null || true
}

SRC_TRAINING=""
if [ -f .source_training_dir ]; then
  SRC_TRAINING="$(cat .source_training_dir)"
elif [ -d "ShonaVoice/training" ]; then
  SRC_TRAINING="$(realpath ShonaVoice/training)"
fi
sync_v5_outputs "$SRC_TRAINING"

WIN_TRAINING="/mnt/f/Projects/02 Личное/08 Переводчик Шона/training"
if [ -d "$WIN_TRAINING" ]; then
  if [ -z "$SRC_TRAINING" ] || [ "$(realpath "$WIN_TRAINING")" != "$(realpath "$SRC_TRAINING")" ]; then
    sync_v5_outputs "$WIN_TRAINING"
  fi
fi

echo
echo "=== ГОТОВО NLLB-1.3B v5! ($(date)) ==="
echo "ONNX INT8 для приложения: out/$MODEL_NAME/"
echo "Лог запуска:              $LOG"
