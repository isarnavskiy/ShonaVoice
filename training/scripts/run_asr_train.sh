#!/usr/bin/env bash
# Полный цикл дообучения Shona-адаптера MMS-1B-all (sna-v2) и экспорта в ~11 МБ sna-v2.onnx.
# Все данные, кеши Hugging Face, чекпоинты и временные файлы хранятся строго на диске E:
# (/mnt/e/shona-asr и /mnt/e/hf_cache) — диск C: не затрагивается.
#
# Примеры запуска (в tmux, WSL2):
#   bash "/mnt/f/Projects/02 Личное/08 Переводчик Шона/training/scripts/run_asr_train.sh"
#   bash ".../run_asr_train.sh" --epochs 4 --resume
#   bash ".../run_asr_train.sh" --skip-prepare --epochs 6
#   bash ".../run_asr_train.sh" --skip-prepare --skip-train
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAINING_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$TRAINING_DIR/.." && pwd)"

ASR_DIR="${ASR_DIR:-/mnt/e/shona-asr}"
CUSTOM_WORK_DIR=0
EPOCHS=4
RESUME=0
SKIP_PREPARE=0
SKIP_TRAIN=0
SKIP_KITTECH=0
CAR_AUDIO=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --work-dir)
      ASR_DIR="$2"; CUSTOM_WORK_DIR=1; shift 2 ;;
    --epochs)
      EPOCHS="$2"; shift 2 ;;
    --resume)
      RESUME=1; shift ;;
    --skip-prepare)
      SKIP_PREPARE=1; shift ;;
    --skip-train)
      SKIP_TRAIN=1; shift ;;
    --skip-kittech)
      SKIP_KITTECH=1; shift ;;
    --audio)
      CAR_AUDIO="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0 ;;
    *)
      echo "Неизвестный параметр: $1"
      exit 1 ;;
  esac
done

# Проверка наличия диска E: (или указанного --work-dir) и свободного места >= 25 ГБ
if [ "$CUSTOM_WORK_DIR" -eq 0 ] && [ ! -d /mnt/e ]; then
  echo "ОШИБКА: /mnt/e не найден! Запускать обучение ASR на диске C: небезопасно."
  echo "Смонтируйте диск E: или явно укажите --work-dir /путь/на/свободном/диске"
  exit 1
fi

mkdir -p "$ASR_DIR" "$ASR_DIR/tmp" "$ASR_DIR/out"

if [[ "$ASR_DIR" == /mnt/e* ]]; then
  export HF_HOME="/mnt/e/hf_cache"
else
  export HF_HOME="$ASR_DIR/hf_cache"
fi
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$HF_HOME/torch"
# Важно: не направляем TMPDIR на /mnt/e (Windows NTFS через 9p не поддерживает AF_UNIX-сокеты
# для PyTorch DataLoader multiprocessing → Errno 95). Все крупные данные и кеши идут в ASR_DIR и HF_HOME.
unset TMPDIR
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false

mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_HOME"

FREE_GB=$(df -BG "$ASR_DIR" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')
if [ -n "$FREE_GB" ] && [ "$FREE_GB" -lt 25 ]; then
  echo "ОШИБКА: на диске для $ASR_DIR свободно только ${FREE_GB} ГБ (нужно минимум 25 ГБ)."
  exit 1
fi

VENV_TRAIN="${VENV_TRAIN:-$HOME/venvs/train}"
VENV_EXPORT="${VENV_EXPORT:-$HOME/venvs/export}"
TRAIN_PY="$VENV_TRAIN/bin/python"
TRAIN_PIP="$VENV_TRAIN/bin/pip"
EXPORT_PY="$VENV_EXPORT/bin/python"
EXPORT_PIP="$VENV_EXPORT/bin/pip"

if [ ! -x "$TRAIN_PY" ]; then
  echo "ОШИБКА: не найдено окружение $VENV_TRAIN."
  exit 1
fi
if [ ! -x "$EXPORT_PY" ]; then
  echo "ОШИБКА: не найдено окружение $VENV_EXPORT."
  exit 1
fi

LOG="$ASR_DIR/out/asr-train-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "=========================================================================="
echo "  ShonaVoice ASR v2 — дообучение MMS-1B-all (адаптер sna → sna-v2.onnx)"
echo "  Старт:     $(date)"
echo "  Диск ASR:  $ASR_DIR (свободно ${FREE_GB} ГБ)"
echo "  HF_HOME:   $HF_HOME"
echo "  Эпохи:     $EPOCHS | resume=$RESUME | skip_prepare=$SKIP_PREPARE | skip_train=$SKIP_TRAIN"
echo "  Лог:       $LOG"
echo "=========================================================================="

if [ -f "$SCRIPT_DIR/00_check_gpu.py" ]; then
  "$TRAIN_PY" "$SCRIPT_DIR/00_check_gpu.py" || true
fi

# Доустановка лёгких пакетов в ~/venvs/train (с фиксацией версии torch!)
MISSING_TRAIN=()
for pair in "pyarrow:pyarrow" "soundfile:soundfile" "scipy:scipy" "safetensors:safetensors" "sacrebleu:sacrebleu" "av:av"; do
  mod="${pair%%:*}"
  pkg="${pair##*:}"
  "$TRAIN_PY" -c "import $mod" 2>/dev/null || MISSING_TRAIN+=("$pkg")
done
if [ "${#MISSING_TRAIN[@]}" -gt 0 ]; then
  echo ">>> Доустанавливаю пакеты в $VENV_TRAIN: ${MISSING_TRAIN[*]} ..."
  TORCH_VER=$("$TRAIN_PY" -c "import torch; print(torch.__version__)")
  PIN_FILE="$ASR_DIR/tmp/torch-pin.txt"
  echo "torch==$TORCH_VER" > "$PIN_FILE"
  "$TRAIN_PIP" install -q -c "$PIN_FILE" "${MISSING_TRAIN[@]}"
  rm -f "$PIN_FILE"
fi

# Доустановка лёгких пакетов в ~/venvs/export (с фиксацией onnxruntime==1.22.0!)
MISSING_EXPORT=()
for pair in "onnx:onnx" "soundfile:soundfile" "scipy:scipy"; do
  mod="${pair%%:*}"
  pkg="${pair##*:}"
  "$EXPORT_PY" -c "import $mod" 2>/dev/null || MISSING_EXPORT+=("$pkg")
done
if [ "${#MISSING_EXPORT[@]}" -gt 0 ]; then
  echo ">>> Доустанавливаю пакеты в $VENV_EXPORT: ${MISSING_EXPORT[*]} ..."
  ORT_VER=$("$EXPORT_PY" -c "import onnxruntime; print(onnxruntime.__version__)")
  PIN_FILE="$ASR_DIR/tmp/ort-pin.txt"
  echo "onnxruntime==$ORT_VER" > "$PIN_FILE"
  "$EXPORT_PIP" install -q -c "$PIN_FILE" "${MISSING_EXPORT[@]}"
  rm -f "$PIN_FILE"
fi

# Автопоиск реальной автозаписи и однократное декодирование в 16 кГц WAV (для export-окружения)
if [ -z "$CAR_AUDIO" ]; then
  DEFAULT_CAR="$REPO_ROOT/Примеры/WhatsApp Audio 2026-12-09 at 15.50.45.m4a"
  if [ -f "$DEFAULT_CAR" ]; then
    CAR_AUDIO="$DEFAULT_CAR"
  fi
fi

CAR_WAV="$ASR_DIR/tmp/car_audio_16k.wav"
if [ -n "$CAR_AUDIO" ] && [ -f "$CAR_AUDIO" ]; then
  echo ">>> Подготавливаю 16 кГц WAV копию реальной автозаписи для оценки..."
  "$TRAIN_PY" - "$CAR_AUDIO" "$CAR_WAV" "$SCRIPT_DIR/10_benchmark_asr.py" <<'PY'
import sys
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import soundfile as sf
src, dst, bench_py = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, str(Path(bench_py).resolve().parent))
spec = spec_from_file_location("_loader", bench_py)
mod = module_from_spec(spec)
spec.loader.exec_module(mod)
wav = mod.load_audio_16k(Path(src))
sf.write(dst, wav, 16000, subtype="PCM_16")
print(f"  ✓ Декодировано в {dst} ({wav.size / 16000.0:.2f} сек)", flush=True)
PY
fi

REF_JSON="$TRAINING_DIR/asr_benchmark_ref.json"
PRIOR_JSON="$REPO_ROOT/app/src/main/resources/asr_language/sna.json"
QUALITY_JSON="$REPO_ROOT/docs/quality/shona-asr.json"

# [1/4] Подготовка данных
if [ "$SKIP_PREPARE" -eq 0 ]; then
  echo
  echo "=========================================================================="
  echo "[1/4] Подготовка корпусов WaxalNLP + FLEURS + Kittech → $ASR_DIR/data"
  echo "=========================================================================="
  PREP_ARGS=(--work-dir "$ASR_DIR")
  [ "$SKIP_KITTECH" -eq 1 ] && PREP_ARGS+=(--skip-kittech)
  [ -f "$REF_JSON" ] && PREP_ARGS+=(--ref-json "$REF_JSON")
  "$TRAIN_PY" "$SCRIPT_DIR/asr_01_prepare_data.py" "${PREP_ARGS[@]}"
else
  echo ">>> [1/4] Пропуск подготовки данных (--skip-prepare)"
fi

# [2/4] Дообучение адаптера MMS-1B-all (sna)
if [ "$SKIP_TRAIN" -eq 0 ]; then
  echo
  echo "=========================================================================="
  echo "[2/4] Дообучение адаптера MMS-1B-all (290 тензоров, $EPOCHS эпох)"
  echo "=========================================================================="
  TRAIN_ARGS=(--work-dir "$ASR_DIR" --epochs "$EPOCHS")
  [ "$RESUME" -eq 1 ] && TRAIN_ARGS+=(--resume)
  [ -f "$CAR_WAV" ] && TRAIN_ARGS+=(--car-audio "$CAR_WAV")
  [ -f "$REF_JSON" ] && TRAIN_ARGS+=(--ref-json "$REF_JSON")
  "$TRAIN_PY" "$SCRIPT_DIR/asr_02_train_mms.py" "${TRAIN_ARGS[@]}"
else
  echo ">>> [2/4] Пропуск обучения (--skip-train)"
fi

# [3/4] Запекание sna-v2.onnx (~15 МБ) и проверка в ONNX Runtime 1.22.0
echo
echo "=========================================================================="
echo "[3/4] Экспорт sna-v2.onnx (~15 МБ) и прод-оценка в ONNX Runtime 1.22.0"
echo "=========================================================================="
EXPORT_ARGS=(--work-dir "$ASR_DIR")
[ -f "$CAR_WAV" ] && EXPORT_ARGS+=(--car-audio "$CAR_WAV")
[ -f "$REF_JSON" ] && EXPORT_ARGS+=(--ref-json "$REF_JSON")
[ -f "$PRIOR_JSON" ] && EXPORT_ARGS+=(--prior "$PRIOR_JSON")
[ -f "$QUALITY_JSON" ] && EXPORT_ARGS+=(--quality-json "$QUALITY_JSON")
"$EXPORT_PY" "$SCRIPT_DIR/asr_03_export_onnx.py" "${EXPORT_ARGS[@]}"

# [4/4] Полная GPU-оценка + сквозной перевод NLLB-1.3B v4
echo
echo "=========================================================================="
echo "[4/4] Полный замер (WaxalNLP test + FLEURS test + автозапись → NLLB v4)"
echo "=========================================================================="
EVAL_ARGS=(--work-dir "$ASR_DIR")
[ -f "$CAR_WAV" ] && EVAL_ARGS+=(--car-audio "$CAR_WAV")
[ -f "$REF_JSON" ] && EVAL_ARGS+=(--ref-json "$REF_JSON")
[ -f "$PRIOR_JSON" ] && EVAL_ARGS+=(--prior "$PRIOR_JSON")
"$TRAIN_PY" "$SCRIPT_DIR/asr_04_eval_e2e.py" "${EVAL_ARGS[@]}"

# Копируем итоговые артефакты обратно в репозиторий (training/out/asr-v2/)
DEST_OUT="$TRAINING_DIR/out/asr-v2"
mkdir -p "$DEST_OUT"
echo
echo ">>> Копирую итоговые артефакты в $DEST_OUT ..."
cp -f "$ASR_DIR/out/sna-v2.onnx" \
      "$ASR_DIR/out/sna-v2.meta.json" \
      "$ASR_DIR/out/asr-v2-report.md" \
      "$ASR_DIR/out/asr-v2-samples.txt" \
      "$ASR_DIR/out/asr-v2-results.json" \
      "$ASR_DIR/out/onnx_eval_results.json" \
      "$DEST_OUT/" 2>/dev/null || true
cp -f "$ASR_DIR/models/mms-sna-v2/best/adapter.sna.safetensors" \
      "$ASR_DIR/models/mms-sna-v2/best/adapter.sna.npz" \
      "$ASR_DIR/models/mms-sna-v2/train_stats.json" \
      "$DEST_OUT/" 2>/dev/null || true

echo
echo "=========================================================================="
echo "=== ГОТОВО! ($(date)) ==="
echo "  ONNX модель (~15 МБ): $DEST_OUT/sna-v2.onnx"
echo "  Итоговый отчёт:       $DEST_OUT/asr-v2-report.md"
echo "  Примеры (12 сегм.):   $DEST_OUT/asr-v2-samples.txt"
echo "  JSON-метрики:         $DEST_OUT/asr-v2-results.json"
echo "=========================================================================="
