#!/usr/bin/env bash
# Автоматическая подготовка окружения в WSL2 (Ubuntu 24.04) или Linux на ПК с RTX 5070.
#
# Использование (из WSL2 / Linux):
#   bash "/mnt/f/Projects/02 Личное/08 Переводчик Шона/training/scripts/setup_wsl.sh"
#
# Что делает:
#   1) Проверяет GPU (nvidia-smi), Python, ОЗУ/подкачку и свободное место.
#   2) Создаёт рабочую папку ~/shona-mt на быстром Linux ext4, копирует туда скрипты и данные
#      и подключает заранее скачанные веса (pretrained/, out/nllb-1.3b-app/) симлинками без копирования.
#   3) Создаёт два виртуальных окружения: ~/venvs/train (обучение) и ~/venvs/export (экспорт в ONNX).
#      Если в папке проекта есть заранее скачанные колёса (wheelhouse/), ставит из них почти мгновенно.
#   4) Запускает scripts/00_check_gpu.py для проверки RTX 5070, bf16 и bitsandbytes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_TRAINING="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SRC_TRAINING/.." && pwd)"
WORK="${WORK:-$HOME/shona-mt}"
VENV_TRAIN="${VENV_TRAIN:-$HOME/venvs/train}"
VENV_EXPORT="${VENV_EXPORT:-$HOME/venvs/export}"

echo "================================================================"
echo " Подготовка среды дообучения NLLB шона → русский"
echo "================================================================"
echo "Исходная папка training/: $SRC_TRAINING"
echo "Рабочая папка Linux:      $WORK"
echo

# 1. Проверка видеокарты
echo "[1/6] Проверка видеокарты NVIDIA..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
elif [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "ОШИБКА: nvidia-smi не найден. Убедитесь, что в Windows стоит драйвер NVIDIA 595+ (внутри WSL драйвер НЕ ставить)."
  exit 1
fi

# 2. Проверка базовых инструментов и Python
echo
echo "[2/6] Проверка Python и инструментов..."
PY_BIN=""
for cand in python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PY_BIN="$cand"
    break
  fi
done
if [ -z "$PY_BIN" ]; then
  echo "ОШИБКА: python3 не найден. Выполните: sudo apt update && sudo apt install -y python3-venv python3-pip git curl tmux"
  exit 1
fi
PY_VER="$("$PY_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Python: $PY_BIN ($PY_VER)"
if ! "$PY_BIN" -m venv --help >/dev/null 2>&1; then
  echo "ОШИБКА: отсутствует python3-venv. Выполните: sudo apt update && sudo apt install -y python3-venv python3-pip git curl tmux"
  exit 1
fi
if ! command -v tmux >/dev/null 2>&1; then
  echo "ПРИМЕЧАНИЕ: tmux не установлен (рекомендуется для долгого обучения): sudo apt install -y tmux"
fi

echo "Память и swap:"
free -h
echo "Свободно на $HOME:"
df -h "$HOME"

# 3. Рабочая папка на ext4 + симлинки на тяжёлые предзагруженные материалы
echo
echo "[3/6] Сборка рабочей папки $WORK..."
mkdir -p "$WORK" "$WORK/out" "$WORK/models"
rm -rf "$WORK/scripts"
cp -r "$SRC_TRAINING/scripts" "$WORK/scripts"
chmod +x "$WORK/scripts/"*.sh
cp "$SRC_TRAINING"/requirements-*.txt "$WORK/"
[ -f "$SRC_TRAINING/phrasebook.sna-rus.tsv" ] && cp "$SRC_TRAINING/phrasebook.sna-rus.tsv" "$WORK/"

# Данные (~60 МБ) копируем на ext4 для быстрой работы (не затираем уже сгенерированную синтетику)
mkdir -p "$WORK/data/raw" "$WORK/data/clean" "$WORK/data/train" "$WORK/data/custom"
if [ -d "$SRC_TRAINING/data/raw" ]; then
  cp -rn "$SRC_TRAINING/data/raw/." "$WORK/data/raw/" 2>/dev/null || cp -ru "$SRC_TRAINING/data/raw/." "$WORK/data/raw/"
fi
if [ -d "$SRC_TRAINING/data/clean" ]; then
  cp -rn "$SRC_TRAINING/data/clean/." "$WORK/data/clean/" 2>/dev/null || cp -ru "$SRC_TRAINING/data/clean/." "$WORK/data/clean/"
fi
if [ -d "$SRC_TRAINING/data/custom" ]; then
  cp -rn "$SRC_TRAINING/data/custom/." "$WORK/data/custom/" 2>/dev/null || cp -ru "$SRC_TRAINING/data/custom/." "$WORK/data/custom/"
fi

# Тяжёлые предзагруженные модели подключаем симлинками (без копирования ~10 ГБ)
if [ -d "$SRC_TRAINING/pretrained" ]; then
  ln -sfn "$SRC_TRAINING/pretrained" "$WORK/pretrained"
  echo "  pretrained/ -> $SRC_TRAINING/pretrained"
fi
if [ -d "$SRC_TRAINING/out/nllb-1.3b-app" ]; then
  ln -sfn "$SRC_TRAINING/out/nllb-1.3b-app" "$WORK/out/nllb-1.3b-app"
  echo "  out/nllb-1.3b-app/ -> $SRC_TRAINING/out/nllb-1.3b-app"
fi
ln -sfn "$REPO_ROOT" "$WORK/ShonaVoice"
echo "$SRC_TRAINING" > "$WORK/.source_training_dir"

# 4. Виртуальное окружение обучения (~/venvs/train)
echo
echo "[4/6] Установка окружения обучения ($VENV_TRAIN)..."
mkdir -p "$(dirname "$VENV_TRAIN")"
[ -d "$VENV_TRAIN" ] || "$PY_BIN" -m venv "$VENV_TRAIN"
"$VENV_TRAIN/bin/pip" install --upgrade pip
TRAIN_FIND_LINKS=()
if [ -d "$SRC_TRAINING/wheelhouse/train" ] && ls "$SRC_TRAINING/wheelhouse/train"/*.whl >/dev/null 2>&1; then
  echo "  Использую локальный кеш колёс: $SRC_TRAINING/wheelhouse/train"
  TRAIN_FIND_LINKS=(--find-links "$SRC_TRAINING/wheelhouse/train")
fi
"$VENV_TRAIN/bin/pip" install "${TRAIN_FIND_LINKS[@]}" -r "$WORK/requirements-train.txt"

# 5. Виртуальное окружение экспорта (~/venvs/export)
echo
echo "[5/6] Установка окружения экспорта ($VENV_EXPORT)..."
mkdir -p "$(dirname "$VENV_EXPORT")"
[ -d "$VENV_EXPORT" ] || "$PY_BIN" -m venv "$VENV_EXPORT"
"$VENV_EXPORT/bin/pip" install --upgrade pip
EXPORT_FIND_LINKS=()
if [ -d "$SRC_TRAINING/wheelhouse/export" ] && ls "$SRC_TRAINING/wheelhouse/export"/*.whl >/dev/null 2>&1; then
  echo "  Использую локальный кеш колёс: $SRC_TRAINING/wheelhouse/export"
  EXPORT_FIND_LINKS=(--find-links "$SRC_TRAINING/wheelhouse/export")
fi
"$VENV_EXPORT/bin/pip" install "${EXPORT_FIND_LINKS[@]}" --extra-index-url https://download.pytorch.org/whl/cpu -r "$WORK/requirements-export.txt"

# 6. Проверка GPU в PyTorch
echo
echo "[6/6] Проверка GPU, bf16 и bitsandbytes..."
cd "$WORK"
"$VENV_TRAIN/bin/python" scripts/00_check_gpu.py

echo
echo "================================================================"
echo " ВСЁ ГОТОВО К ЗАПУСКУ!"
echo "================================================================"
if [ ! -f "$WORK/data/raw/flores/devtest.sna_Latn.txt" ]; then
  echo "Опционально (рекомендуется): скачайте тест FLORES+ (требует бесплатный токен Hugging Face):"
  echo "  1) Примите условия: https://huggingface.co/datasets/openlanguagedata/flores_plus"
  echo "  2) Выполните:"
  echo "     cd $WORK && source $VENV_TRAIN/bin/activate"
  echo "     hf auth login"
  echo "     python scripts/01_download.py && python scripts/02_clean.py"
  echo
  echo "Если хотите начать СРАЗУ без Hugging Face — уже готовы эталонные тесты NTREX-128 (1997 фраз) и FLEURS!"
fi
echo
echo "Пробный прогон (10–15 мин, проверить всё целиком):"
echo "  cd $WORK && bash scripts/run_pipeline.sh --smoke-test"
echo
echo "Полное дообучение в tmux (4–8 часов, можно закрыть окно):"
echo "  tmux new -s train 'cd $WORK && bash scripts/run_pipeline.sh; exec bash'"
