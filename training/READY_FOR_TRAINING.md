# Всё готово к дообучению NLLB-200 1.3B v4 (шона ↔ русский)

## Быстрый запуск v4 в WSL2 (если окружение `~/venvs/train` и `~/venvs/export` уже настроено)

В **v4** собрана полная многоуровневая база данных (все открытые корпуса скачаны, очищены, проверены на **0 утечек** с `NTREX-128`/`FLEURS` и дедуплицированы в строгом порядке доверия) + включена автоматическая обрезка словаря (`256k → ~35–45k` токенов, `1.92 ГБ → ~1.1–1.2 ГБ` INT8):

* **Новые чистые человеческие данные:**
  * `mt560_general.eng-sna.tsv`: **504 807** светских человеческих пар `en ↔ sn` (с Moses-детокенизацией; 206 478 религиозных строк отделены в `mt560_religious.eng-sna.tsv`);
  * `direct_human.sna-rus.tsv`: **4 179** прямых человеческих пар `шона ↔ русский` (`facebook/belebele` Q&A строго без `flores_passage` + `CommonGlot/udhr_plus`);
  * `gold.eng-sna.tsv`: **9 067** золотых пар (`Google SMOL` 4 620 + `LAFAND-MT` 1 483 + `OPUS` 2 344 + `AfriMGSM` 228 + веб-разговорники `Omniglot`/`iLanguages` 211 + `Mozilla Pontoon` 181).
* **Единое сито `LaBSE` → `master_pool.scored.tsv` (`03_synthetic.py`):**
  * Переводит `en→ru` моделью `NLLB-1.3B`: 100% `gold` + `150 000` `mt560_general` + `40 000` `FineTranslations (edu>=3)` + `40 000` `NLLB` + `20 000` `CCAligned`;
  * Оценивает **все** слои моделью `LaBSE` с дифференцированными порогами (`direct_human >= 0.58`, `custom/gold >= 0.62`, `mt560 >= 0.66`, веб-слои `>= 0.72`, Библия `>= 0.65`; ручной разговорник — без отсева).
* **Сбалансированный рецепт v4 (`04_make_dataset.py`):**
  * `шона → русский` (~50% + 30% ASR-аугментации): разговорник ×5, `custom`/веб-разговорники ×4, `direct_human`/`gold` ×3, `mt560_general` до 80k лучших, веб-слои (`LaBSE >= 0.72`) до 30k, Библия ≤ 3 000;
  * **Защита `русский → шона` (~30%):** в обратное направление попадают **ТОЛЬКО** чистые человеческие слои (`phrasebook`, `custom`, `direct_human`, `gold`, `mt560 >= 0.74`, Библия ≤ 2 000) — **НОЛЬ** веб-краула (`NLLB`/`FineTranslations`/`CCAligned`);
  * Контрольный `dev.jsonl` объединяет `NTREX dev` (300) + `FLEURS dev` (100, устная речь), а после обучения прогоняется оценка сразу на **`NTREX-128`** и **`FLEURS`**.

### Команда запуска v4 в Ubuntu WSL2 (`tmux`, ~5–7 часов на RTX 5070)

*(Перед запуском закройте AGY/Chrome, чтобы освободить ОЗУ для WSL2.)*

```bash
SRC="/mnt/f/Projects/02 Личное/08 Переводчик Шона/training"
cp -r "$SRC/scripts/"* ~/shona-mt/scripts/ && chmod +x ~/shona-mt/scripts/*.sh
cp "$SRC/phrasebook.sna-rus.tsv" ~/shona-mt/
mkdir -p ~/shona-mt/data/raw ~/shona-mt/data/clean ~/shona-mt/data/custom
cp -r "$SRC/data/raw/"* ~/shona-mt/data/raw/
cp -f "$SRC/data/clean/"*.tsv "$SRC/data/clean/"*.txt ~/shona-mt/data/clean/
cp -r "$SRC/data/custom/"* ~/shona-mt/data/custom/ 2>/dev/null || true

# Опционально (10 мин, если установлен yt-dlp): собрать ручные субтитры с 10 YouTube-каналов
# (cd ~/shona-mt && ~/venvs/train/bin/python scripts/01b_youtube_subs.py --max-videos 50 && ~/venvs/train/bin/python scripts/02_clean.py)

# Запуск полного цикла v4 в tmux (перевод + LaBSE + LoRA + NTREX/FLEURS + обрезка словаря + ONNX INT8):
tmux new -s train 'cd ~/shona-mt && bash scripts/run_pipeline.sh --fresh; exec bash'
```

*(Отключиться от `tmux`, оставив обучение работать: `Ctrl + B`, затем `D`. Вернуться: `tmux attach -t train`. Если нужна также компактная версия INT4 — добавьте `--int4`.)*

---

## Сводка подготовленных чистых данных (`training/data/clean/`)

| Файл в `data/clean/` | Сырых | Чистых уникальных | Назначение в v4 |
| --- | ---: | ---: | --- |
| `phrasebook.sna-rus.tsv` | 54 | **54** | Ручной разговорник (×5 в `sn→ru`, ×4 в `ru→sn`, без отсева LaBSE) |
| `direct_human.sna-rus.tsv` | 4 582 | **4 179** | Прямые человеческие `sn↔ru` (`Belebele Q&A` без `flores_passage` + `UDHR+`) |
| `gold.eng-sna.tsv` | 10 148 | **9 067** | `SMOL` (4 620) + `LAFAND` (1 483) + `OPUS` (2 344) + `AfriMGSM` (228) + веб-разговорники (211) + `Pontoon` (181) |
| `mt560_general.eng-sna.tsv` | 763 546 | **504 807** | Светская человеческая проза MT560 (после Moses-детокенизации) |
| `mt560_religious.eng-sna.tsv` | *(из MT560)* | **206 478** | Отделено, чтобы не перекашивать бытовой стиль |
| `finetranslations.eng-sna.tsv` | 38 932 *(из 83.5k док.)* | **33 344** | Только `edu_score >= 3` и `og_language_score >= 0.99` (под жёсткий LaBSE `>= 0.72`) |
| `nllb.eng-sna.tsv` | 500 000 | **283 247** | Топ NLLB после глобальной дедупликации с высшими слоями |
| `ccaligned.eng-sna.tsv` | 86 869 | **43 680** | OPUS CCAligned после анти-спама (под жёсткий LaBSE `>= 0.72`) |
| `bible.sna-rus.tsv` | 41 900 | **27 943** | Библия eBible (защита Септуагинты, потолок ≤ 3 000 в смеси) |

*Полный отчёт с примерами строк лежит в `training/data/clean/cleaning_report.txt`, аудит веб-разговорников и PDF — в `training/data/clean/extraction_report.txt`, каталог всех 59 найденных источников — в `training/sources/SOURCES_CATALOG.md`.*

> **Примечание по 4 скачанным PDF (`data/raw/pdfs/`):** аудит `01c_extract_web_and_pdfs.py` показал, что англоязычная Конституция Зимбабве (`constitution_zimbabwe_en.pdf`) является сканом без текстового слоя (`0` символов), а `FSI` (1965) и `Fivaz` (1980-е) содержат машинописный OCR с артефактами тонов — мусор из них в обучение намеренно не добавлялся. При желании позже их можно разобрать через Vision-модель или NotebookLM.

---

## Предобученные модели (`training/pretrained/`, проверены по SHA-256)

| Модель | Папка | Размер | Назначение |
| --- | --- | --- | --- |
| `facebook/nllb-200-distilled-1.3B` | `pretrained/nllb-200-distilled-1.3B/` | 5,51 ГБ | Базовая модель, учитель `en→ru`, LoRA-обучение |
| `sentence-transformers/LaBSE` | `pretrained/LaBSE/` | 1,90 ГБ | Единое семантическое сито качества для всех слоёв |
| `Helsinki-NLP/opus-mt-en-ru` | `pretrained/opus-mt-en-ru/` | 0,31 ГБ | Резервный переводчик EN→RU |
| Текущая модель приложения (`nllb-1.3b` INT8 ONNX) | `out/nllb-1.3b-app/` | 1,92 ГБ | Эталон для сравнения при экспорте |

---

## Если настраиваете WSL2 с нуля (первый раз)

1. Драйвер NVIDIA **595+** в Windows, `.wslconfig` с `memory=12GB`, `swap=40GB` (шаблон: `training/wslconfig.example`), затем `wsl --shutdown`.
2. В Ubuntu 24.04:
   ```bash
   sudo apt update && sudo apt install -y python3-venv python3-pip git curl tmux
   bash "/mnt/f/Projects/02 Личное/08 Переводчик Шона/training/scripts/setup_wsl.sh"
   ```
3. Пробная быстрая проверка всех шагов на GPU (10–15 мин):
   ```bash
   cd ~/shona-mt && bash scripts/run_pipeline.sh --smoke-test
   ```
4. Полный прогон v4 в `tmux`:
   ```bash
   tmux new -s train 'cd ~/shona-mt && bash scripts/run_pipeline.sh --fresh; exec bash'
   ```
