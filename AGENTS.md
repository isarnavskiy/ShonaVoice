---
description: Полный контекст проекта ShonaVoice (оффлайн-переводчик шона ⇄ русский для Android), среда обучения на RTX 5070/WSL2, архитектура v1.19.0, проверенные метрики, инварианты и план следующих шагов.
---

# ShonaVoice — Контекст проекта для агента

## 1. Обзор и текущий статус (`v1.19.0`)

- **Проект:** **ShonaVoice** — оффлайн голосовой/текстовый/аудио-переводчик **шона ⇄ русский** для Android (ARM64, Android 8.0+) с опциональным онлайн-усилением через Gemini API (`gemini-helium`, выкл. по умолчанию).
- **Репозиторий:** `https://github.com/isarnavskiy/ShonaVoice`
- **Ветки:** `main` и `claude/project-thread-et84m9` — всегда держать синхронизированными (`git branch -f claude/project-thread-et84m9 main && git push origin claude/project-thread-et84m9`).
- **Автор коммитов:** `git -c user.name="isarnavskiy" -c user.email="ilya.sarnavskiy@gmail.com"`.
- **Актуальный релиз:** **`v1.19.0`** (`Latest`):
  - Ссылка в 1 клик: `https://github.com/isarnavskiy/ShonaVoice/releases/latest/download/ShonaVoice.apk`
  - Размер APK: `~851,7 МБ` (`versionCode = 38`)

---

## 2. Окружение и железо

### ПК пользователя (локальное обучение и бенчмарки)
- **Железо:** Windows 11, **NVIDIA RTX 5070 12 ГБ**, **16 ГБ ОЗУ**.
- **Диски:**
  - `C:` и `E:` — разделы одного быстрого NVMe SSD 1 ТБ. Тяжёлые кэши и чекпойнты складывать на **`E:`** (`/mnt/e/hf_cache`, `/mnt/e/shona-asr`), **не** на `C:`.
  - `D:` — медленный HDD (не использовать).
  - `F:` — SATA SSD с репозиторием: Windows `F:\Projects\02 Личное\08 Переводчик Шона`, WSL `/mnt/f/Projects/02 Личное/08 Переводчик Шона`, VM `/f/Projects/02 Личное/08 Переводчик Шона`.
- **WSL2 Ubuntu 24.04:** перенесена на быстрый NVMe **`E:\WSL\Ubuntu-24.04`**, `.wslconfig` (`memory=26GB`, `swap=32GB`, `swapFile=E:\\wsl-swap.vhdx`), рабочая папка `~/shona-mt` (отдельный клон `~/shona-mt/ShonaVoice`; после `git pull` копировать `training/scripts/*` в `~/shona-mt/scripts/`).
- **Окружения Python в WSL2:**
  - `~/venvs/train` — PyTorch CUDA (`cu132`, `sm_120`), `transformers 5.x`, `bitsandbytes` (обучение GPU).
  - `~/venvs/export` — `torch 2.5.1+cpu`, `transformers 4.46.3`, `optimum 1.23.3`, `onnxruntime 1.22.0` (экспорт и проверка ONNX).
- Перед тяжёлыми запусками в WSL2 пользователь закрывает Antigravity/Cage (~4,2 ГБ ОЗУ) и Chrome.

### VM агента
- Нет GPU и нет локальных `kotlinc`/`gradle` — сборку APK делает GitHub Actions workflow **`Test APK`** (~4–5 мин при пуше в `main`, затрагивающем `app/**`, `CHANGELOG.md`, `tools/release-pack.json`, `*.gradle.kts`).
- `/f/Projects` смонтирован по `fuse.sshfs` (тяжёлые операции с файлами делать последовательно).
- `gh` CLI авторизован под `isarnavskiy`; локально доступны `python3`, `node`, `git`, `curl`.

---

## 3. Боевая архитектура приложения (`v1.19.0`)

Приложение работает полностью оффлайн (плюс опциональное онлайн-усиление через Gemini Interactions API `v1`, `gemini-helium`, `store: false`, если пользователь сам ввёл API-ключ в настройках). Чистый шона переводится напрямую, а фразы со вставками шонглиша (`SpeechFilter.isShonglish`) при включённой настройке автоматически идут через английский (`sn → en → ru`).

### Состав моделей (`app/src/main/assets/standard-models.json` — 7 пакетов, релиз `test-models`)
1. **`nllb-1.3b`** (`1,25 ГиБ`, ассеты `nllb-1.3b-v5-*`) — дообученная `NLLB-200 1.3B v5` INT8 (под живую речь и выход `OmniASR`) со сжатым словарём (`67 829` токенов).
2. **`omniasr-sna-v2`** (`984,5 МиБ`, ассеты `omniasr-1b-v2-*`, Apache 2.0) — основная модель распознавания речи шона `Meta omniASR-CTC-1B-v2 INT8` через встроенный `sherpa-onnx v1.12.29`.
3. **`mms-sna-v2`** (`15,2 МБ`, SHA-256 `deaf8c26...`) — резервный дообученный адаптер шона `sna-v2.onnx` (используется до докачки `OmniASR` и как «второе мнение» в `rehear`).
4. **`gigaam-ru`** (`225 МБ`) — распознавание русской речи `GigaAM v3`.
5. **`piper-ru-irina`** (`72,2 МБ`, вкл. `espeak-ng-data.zip`) и **`piper-ru-dmitri`** (`63,1 МБ`) — русский TTS.
6. **`whisper-tiny`** (`104 МБ`) — детектор языка речи (русский / шона).
- **Встроено в APK:** ствол `MMS-1B` (`model.int8.onnx_data`, 1,00 ГБ), синтез шона `EveryVoice OpenBible`, светский частотный словарь шона+шонглиша `app/src/main/resources/asr_language/sna_words.tsv` (`43 159` слов, 564 КБ).
- **Автоочистка:** `ModelDownloads.kt` (`pruneRetired()`) в фоне удаляет папки снятых с поддержки пакетов (`nllb-600m-int4`, `nllb-600m-int8`, `nllb-1.3b-int4`, `gemma-4-e2b`, `piper-ru-denis`, `piper-ru-ruslan`) из `extra/`.

### Ключевые файлы Android (`app/src/main/java/dev/nikita/voice/`)
- `MainActivity.kt` — перевод (прямой + умный авто-`pivot` для шонглиша + опциональный `GeminiOnline`), импорт аудиофайлов (`.m4a/.ogg/.mp3/.wav/...` + `ACTION_SEND` из WhatsApp), нарезка записей в окне 6–12 с по 240-мс паузе после ФВЧ 100 Гц с 450-мс перекрытием, 2-проходное голосование `AsrRover` (`raw + HP100`) для записей, пользовательский глоссарий (`filesDir/glossary.txt`).
- `SherpaModels.kt` — `GigaAM`, `Piper`, `Whisper tiny` и `OmniASR 1B v2` (с выгрузкой `ModelCache /asr/` перед загрузкой `OmniASR`, чтобы две 1-ГБ ASR-модели не сидели в ОЗУ одновременно, и адаптивным ФВЧ `SpeechTrim.shouldHighPass`).
- `ShonaLexicon.kt` + `AsrRover.kt` — расклейка слипшихся OOV-слов `OmniASR` (`0,17%` на чистом шона, `WER 56,99% → 46,11%`) и выравнивание/голосование `ROVER ×2` (`WER → 44,56%`).
- `SpeechFilter.kt` — `fixShona` (бесколлизионные фонетические правки шонглиша + топонимы + `ShonaLexicon.splitGlued`), `isShonglish`, `dedupeOverlap`, пользовательский глоссарий (`setGlossary`/`applyGlossary`).
- `GeminiOnline.kt` — опциональный клиент Gemini Interactions API (`v1`, `gemini-helium`, `store: false`, текст и inline-аудио до 14 МБ).
- `MmsAsr.kt`, `CtcDecoder.kt`, `SpeechTrim.kt`, `Nllb.kt`, `Variants.kt`, `ModelDownloads.kt`, `app/src/main/assets/{index.html,device.js,standard-models.json}`.

---

## 4. Доказанные экспериментальные результаты

### Отвергнутые кандидаты (не возвращаться без новых оснований)
- **NLLB-200 3.3B:** `sn→ru 38.15`, `pivot 38.92`, `ru→sn 37.68` — вес в 2,5× больше при минимальном приросте.
- **MADLAD-400 3B:** `sn→ru 36.37`, `ru→sn 28.71` — слабая генерация шона.
- **Gemma 4 E4B (4-bit):** `sn→ru 27.69`, `ru→sn 22.37` — сильные галлюцинации на шона.
- **Gemma 4 E2B Audio (ASR / S2T):** `WER 515%`, зацикливания на английском / эхо промпта.

### Переводчик `NLLB-1.3B v4` (`v1.11.0`, словарь `256 000 → 67 829`)
- **Размер и скорость (ONNX INT8):** `1,79 ГБ → 1,25 ГБ` (**−30,3%** / `−555 МБ`), загрузка в **2,3× быстрее** (`13,5 → 5,8 с`), генерация **`43,6 → 37,3 мс/токен` (+14%)**.
- **FLEURS devtest (`n=342`, `chrF++` ↑):** `sn→ru 36.09 → 37.75 (+1.66)`, `ru→sn 38.37 → 39.81 (+1.44)`, `sn→en 48.36 → 50.64 (+2.28)`. Прямой `sn→ru` обогнал исходный `pivot` (`36.60`) на `+1.15`.
- **NTREX-128 devtest (`n=1697`, `chrF++` ↑):** `sn→ru 40.57 → 41.63 (+1.06)`, `ru→sn 39.53 → 40.61 (+1.08)`.
- **18 бытовых ASR-фраз (ONNX INT8):** прямой `sn→ru` **`65.6 → 69.7 (+4.1)`**, `sn→en` `69.3 → 80.5 (+11.2)`.

### Распознавание речи `MMS-1B · Шона (v2)` (`v1.13.0`, `weight = 0.15`)
- Обучено `290` тензоров адаптера (`2,23M` параметров, 4 эпохи на ~70+ ч: `WaxalNLP` 14 109 + `FLEURS` 2 463 ×2 + `Kittech`, 0 утечек + аугментации: гул авто, шум помещения, темп, канал, ФВЧ 100 Гц). Паритет PyTorch ↔ INT8 ONNX: cosine `0.99767`.
- **WaxalNLP test (`1 749` клипов):** `WER 34.60% → 29.13% (−5.47 п.п.)`, `CER 8.01% → 6.65% (−1.36 п.п.)`.
- **Официальный FLEURS test (`32` клипа):** `CER 4.41% → 4.38%`.
- **Реальная автозапись WhatsApp (12 сегм. + `NLLB v4` напрямую):** `CER 25.53% → 25.24%`, `Ru chrF++ 30.39 → 32.78 (+2.39)`, `Doc chrF++ 39.15 → 41.71 (+2.56)`, `BLEU 6.56 → 9.92 (+3.36, +51%)`.
- **Зафиксировано экспериментально:** `prior_floor = -3.5 + guard` в `CtcDecoder` проиграл схеме `w=0.15 (no-floor, skip)` по всем метрикам — не возвращать `prior_floor`.

---

## 5. Критические правила и подводные камни (Invariants & Gotchas)

1. **НЕ коммитить** папку `Примеры/` (приватное тестовое аудио `WhatsApp Audio 2026-12-09 at 15.50.45.m4a`) и тяжёлые каталоги `training/{data,models,out,pretrained,wheelhouse}/`.
2. **НЕ трогать `tools/release-pack.json`** — CI сверяет встроенные модели по нему с подписанным APK `v1.0.4`.
3. **НЕ перезаписывать** существующие ассеты на релизе `test-models` — новые модели заливать под новыми версионированными именами (например `nllb-1.3b-v5-*`, `mms-sna-v3.onnx`).
4. **WSL2 + `DataLoader`:** если `TMPDIR` указывает на Windows NTFS (`/mnt/e`, `/mnt/f`), PyTorch `multiprocessing` падает с `OSError: [Errno 95] Operation not supported` (`AF_UNIX`). Всегда делать `unset TMPDIR` / использовать Linux `/tmp`.
5. **ONNX-экспорт `MMS-1B`:** обязательно прогонять `_convert_conv_integer_s8_to_u8` (`INT8 → UINT8 +128`, `zp=128` в `training/scripts/asr_03_export_onnx.py`), иначе ORT 1.22.0 CPU падает с `NOT_IMPLEMENTED: ConvInteger(10)`.
6. **Проверка UI/ассетов перед пушем:** при любых правках `app/src/main/assets/` обязательно проверить `standard-models.json` через `python3 -m json.tool`, прогнать `node --check` на `device.js` и каждом `<script>` блоке `index.html`, и проверить, что 100% вызовов `$('id')` присутствуют в HTML как `id="..."`.
7. **GitHub Actions `Test APK`:** иногда ловит временный `HTTP 429` от Maven Central — лечится одним `gh run rerun <id>`. Пуш только документации (`AGENTS.md`, `docs/**`) не запускает `Test APK`.
8. **Стиль общения:** кратко по-русски, кликабельные `file://` ссылки (пробелы как `%20`), понятные copy-paste команды для WSL2 при локальных запусках на GPU.

---

## 6. Карта ключевых файлов и пайплайнов

- **Отчёты и документация:**
  - `docs/REPORT_SHONAVOICE.md` — итоговый отчёт для руководства (`v1.10 → v1.14.0`, все таблицы и до/после).
  - `training/PROJECT_REPORT.md` — подробный отчёт по дообучению `NLLB v4`.
  - `training/sources/SOURCES_CATALOG.md` — каталог 59 проверенных источников данных.
  - `CHANGELOG.md` — история всех версий (используется CI как текст релиза).
- **MT-пайплайн (`training/scripts/`):** `01_download.py`, `01b_youtube_subs.py`, `01c_extract_web_and_pdfs.py`, `02_clean.py`, `03_synthetic.py`, `04_make_dataset.py`, `05_train.py`, `06_evaluate.py`, `07_merge.py`, `07b_prune_vocab.py`, `08_export_for_app.sh`, `09_benchmark_candidates.py`, `run_pipeline.sh`.
- **ASR-пайплайн (`training/scripts/`):** `10_benchmark_asr.py`, `asr_01_prepare_data.py` .. `asr_05_tune_decoder.py`, `build_shona_prior_v2.py`, `run_asr_train.sh`, `run_asr_tune.sh`, эталон автозаписи `training/asr_benchmark_ref.json`.

---

## 7. Следующие шаги (Backlog на текущих возможностях RTX 5070 + Android)

1. **Расширить `SpeechFilter.fixShona` (быстро, только Kotlin):** склейка разорванных чисел (`1 e 0 km → 10 km`, `grad 5 → grade 5`), типовые искажения шонглиша из реальных записей (`bhuru rwangu / bhuru ruvangu → bhururu wangu`, `kuopic → kuOPC`, `kuchakare → kuChakari`, `kubhodhi siku → ku boarding school`, `tumanzi → two months`).
2. **Словный словарь шона + шонглиша (~300 КБ) в `CtcDecoder.kt`:** небольшой бонус за целые слова шона и ~2 000 частых английских вставок (`grade`, `school`, `months`, `company`, `bakery`, `kilometres`, `boarding`, `different`) поверх 4-граммного `sna.json`.
3. **Дообучение `NLLB 1.3B v5` в режиме `ASR-ошибки → чистый русский` (RTX 5070, ~4–5 ч):** прогнать 20–30k реальных клипов через `sna-v2.onnx` и научить `NLLB` переводить реальный шумный выход `MMS` и фонетический шонглиш.
4. **Дообучение `MMS-1B · Шона (v3)` (RTX 5070, ~4–5 ч):** добавить высокоуверенный `shona-waxal-pseudo-labeled` (+50–100 ч), реальный кодек WhatsApp (`ffmpeg libopus 16–24 kbps`), реальные шумы `MUSAN`/`DEMAND` и увеличить батч под 12 ГБ VRAM (~1,5–2× быстрее).
5. **Микро-шумоподавитель ONNX (`GTCRN` / `RNNoise`, `<2 МБ`) перед `MmsAsr`:** чистит шум салона/ветра/эха за `<10 мс` на CPU телефона.
6. **Пользовательский мини-глоссарий в настройках:** 20–50 имён, городов и аббревиатур для автоисправления после ASR и защиты при переводе.
- *(Облачный вариант при необходимости: аренда 1× H100 80 ГБ для full fine-tune `MMS-1B`/`w2v-BERT 2.0` + псевдоразметка 300–500 ч + дистилляция `NLLB-3.3B → 1.3B`.)*
