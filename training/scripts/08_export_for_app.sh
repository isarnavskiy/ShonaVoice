#!/usr/bin/env bash
# Шаг 8. Перевод слитой модели в формат приложения Shona Voice (ONNX INT8 и по желанию INT4)
# и сравнение с моделью, которая сейчас стоит в приложении.
#
# Запускать в ОТДЕЛЬНОМ окружении ~/venvs/export (см. инструкцию, шаг 13): экспорт в приложении
# собирается строго на тех же версиях, что и в сборке на GitHub (torch 2.5.1, transformers 4.46.3,
# optimum 1.23.3, onnxruntime 1.22.0).
#
#   bash scripts/08_export_for_app.sh models/merged-1.3b nllb-1.3b-snru          # только INT8
#   bash scripts/08_export_for_app.sh models/merged-1.3b nllb-1.3b-snru int4     # INT8 и INT4
#
# Нужно: около 32 ГБ памяти (ОЗУ + файл подкачки) и около 25 ГБ свободного места на диске.
set -euo pipefail

MERGED="${1:-models/merged-1.3b}"
NAME="${2:-nllb-1.3b-snru}"
INT4="${3:-}"
if [ -z "${REPO:-}" ]; then
  if [ -f "../tools/variants/build_nllb_large.py" ]; then
    REPO=".."
  else
    REPO="ShonaVoice"
  fi
fi

if [ ! -f "$REPO/tools/variants/build_nllb_large.py" ]; then
  echo "Не найден $REPO/tools/variants/build_nllb_large.py. Укажите REPO=/путь/к/ShonaVoice или запустите из training/."
  exit 1
fi
python -c "import optimum, onnxruntime, transformers; assert onnxruntime.__version__ == '1.22.0', onnxruntime.__version__; print('окружение экспорта: transformers', transformers.__version__, 'onnxruntime', onnxruntime.__version__)"

mkdir -p out
EXPORT="out/onnx-export-$NAME"

echo "1/4 Экспорт в ONNX (10–30 минут)..."
rm -rf "$EXPORT"
optimum-cli export onnx --model "$MERGED" --task text2text-generation-with-past --no-post-process "$EXPORT"
if [ -f "$MERGED/app_config.json" ]; then
  cp "$MERGED/app_config.json" "$EXPORT/app_config.json"
fi

echo "2/4 Сжатие в INT8 и раскладка, которую читает приложение..."
python "$REPO/tools/variants/build_nllb_large.py" "$EXPORT" "out/$NAME"
if [ -f "$MERGED/app_config.json" ]; then
  cp "$MERGED/app_config.json" "out/$NAME/config.json"
fi
if [ "$INT4" = "int4" ]; then
  echo "    и INT4..."
  python "$REPO/tools/variants/build_nllb_large.py" --bits 4 "$EXPORT" "out/$NAME-int4"
  if [ -f "$MERGED/app_config.json" ]; then
    cp "$MERGED/app_config.json" "out/$NAME-int4/config.json"
  fi
fi
rm -rf "$EXPORT"

echo "3/4 Скачиваю модель, которая сейчас в приложении (NLLB 1.3B INT8), для сравнения..."
ORIG="out/nllb-1.3b-app"
mkdir -p "$ORIG"
BASE="https://github.com/isarnavskiy/ShonaVoice/releases/download/test-models"
for f in encoder.onnx decoder.onnx config.json sentencepiece.bpe.model; do
  [ -s "$ORIG/$f" ] || curl -L --fail --retry 5 -o "$ORIG/$f" "$BASE/nllb-1.3b-$f"
done

echo "4/4 Сравнение на 18 бытовых фразах (как в docs/VARIANTS.md)..."
MODELS=("app=$ORIG" "new=out/$NAME")
[ "$INT4" = "int4" ] && MODELS+=("new-int4=out/$NAME-int4")
python "$REPO/tools/variants/check_nllb.py" "${MODELS[@]}" | tee "out/compare-$NAME.txt"

echo
echo "Готово. Файлы для приложения: out/$NAME/ (encoder.onnx, decoder.onnx, config.json, sentencepiece.bpe.model)"
echo "Отчёт сравнения: out/compare-$NAME.txt"
