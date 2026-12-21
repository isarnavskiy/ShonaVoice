# План качественного рывка ShonaVoice дома (RTX 5070 12 ГБ + WSL2)

**Актуальная база:** `v1.15.0` (`MMS-1B · Шона v2` + `NLLB-1.3B v4` INT8 + обновлённая нарезка пауз, `fixShona` и глоссарий).

---

## Почему реальное качество сейчас «не очень» (честный разбор причин)

По замерам на реальной шумной автозаписи WhatsApp есть разрыв в **+13,3 `chrF++`** между идеальной расшифровкой (`oracle-ref → NLLB v4`: `46,12 chrF++`, `52,64 Doc chrF++`) и текущим `MMS v2 → NLLB v4` (`32,78 / 41,71`). Главные причины:

1. **65% смысловых провалов — английские вставки (шонглиш), которые моноязычный `MMS-1B` не умеет писать.**
   `MMS-1B (sna)` — это символьный CTC-распознаватель из 65 букв, обученный на чистом шона. Любой английский оборот он транскрибирует по-шонски на слух:
   - `ku boarding school St John's` → `kubhodhi sku sani jonzi`
   - `ku Perfect Bakery` → `kupfekiti mbekare`
   - `zve two months` → `zvetumanzi` (переводчик читает корень `tuma` = «посылать»)
   - `Zimbabwe Military Academy` → `kuzimba bepirita rakadhemi`
   - `ten kilometres` / `two years` → `t 0 komita` / `twis`
   - `Can you imagine?` → `kene machin`
2. **В `MMS v2` обучалось лишь 0,22% весов (`2,23M` параметров адаптера)** при замороженном 1B-стволе, а корпус шонглиша (`Kittech`) был искусственно ограничен **5%**, и не было реального кодека WhatsApp (`libopus 16–24 kbps`) и реального шума/реверберации. При этом RTX 5070 использовала лишь `3,68 ГБ` из `12 ГБ` VRAM.
3. **`NLLB-1.3B v4` никогда не видел реальных ошибок ASR и слитных многосоставных фраз.**
   В `v4` «ASR-аугментация» сводилась к `lower()` + удалению запятых на чистом тексте. Реальных опечаток распознавателя, разговорного шонглиша (`bhururu`, `kambani`, `roora/roorwa`, английские вставки) и длинных беспунктуационных реплик в обучении не было.

> **Главный архитектурный козырь уже внутри APK:** встроенная библиотека `sherpa-onnx v1.12.29` **уже умеет запускать без новых библиотек** и **Whisper INT8** (`OfflineWhisperModelConfig`), и **Meta Omnilingual ASR CTC v2 INT8** (`OfflineOmnilingualAsrCtcModelConfig`), и лёгкий шумоподавитель **GTCRN** (`523 КБ`).

---

## Этап 1 (15 минут, ПЕРВЫМ ДЕЛОМ): честный бенчмарк всех сильных ASR-архитектур + GTCRN

Прежде чем снова тратить 4–7 часов на обучение, нужно за 10–15 минут сравнить на нашей реальной автозаписи (+ сквозной перевод `NLLB v4`) все сильные открытые кандидаты, которые раньше **не замерялись**:

- **`mms-v2`** — наша текущая боевая модель `v1.15.0` (точка отсчёта);
- **`mms-v2-gtcrn`** — A/B-проверка микро-шумоподавителя `GTCRN` (`523 КБ`) против простого ФВЧ 100 Гц;
- **`manassehzw/sna-whisper-asr`** — готовый `whisper-large-v3-turbo`, дообученный именно на **Shona + English** (`sn + en`, Apache-2.0)!
- **`sherpa-onnx/omniASR-CTC-1B-v2-int8`** — новая модель Meta Omnilingual ASR 1B v2 INT8 (уже совместима с нашим APK!);
- **`badrex/w2v-bert-2.0-shona-asr`** и **`manassehzw/sna-w2v-bert-2.0-asr`** (Wav2Vec2-BERT 2.0);
- **`Starsm91/whisper-small-shona`**, **`steja/whisper-small-shona`**, **`openai/whisper-large-v3-turbo`**.

### Команда запуска дома (WSL2, `tmux`)

```bash
cd ~/shona-mt/ShonaVoice && git pull
cd ~/shona-mt
unset TMPDIR
export HF_HOME=/mnt/e/hf_cache
~/venvs/train/bin/pip install -q sherpa-onnx safetensors
bash "/mnt/f/Projects/02 Личное/08 Переводчик Шона/training/scripts/run_asr_benchmark.sh" --gtcrn
```

После завершения посмотрите сводную таблицу и примеры:
- `training/out/asr-bench-report.md`
- `training/out/asr-bench-samples.txt`

---

## Этап 2 (2–4 часа на RTX 5070): рывок по ASR по итогам Этапа 1

Выбираем ветку строго по победителю Этапа 1 (без угадывания):

### Ветка A (главный кандидат для шонглиша): дообучение **Whisper (`small` 244M → ~240 МБ INT8, или `manassehzw/sna-whisper-asr` / `large-v3-turbo` → ~800 МБ INT8)**
Почему это сильнее `MMS-1B` на живой речи Зимбабве:
- Whisper **изначально знает 100% английского**, числа, названия и пунктуацию, а его трансформерный декодер работает как встроенная языковая модель;
- В INT8 для `sherpa-onnx` он весит **240–800 МБ** (меньше 1-ГБ ствола MMS!) и запускается штатно через `OfflineWhisperModelConfig` в нашем APK.
- Рецепт дообучения (bf16 + LoRA, RTX 5070 12 ГБ, ~2–3 часа):
  - `google/WaxalNLP` (`sna_asr` train, ~65 ч)
  - `google/fleurs` (`sn_zw` train, ×2)
  - `Kittech/mixed_shona_dataset` (**без 5%-го потолка**, вес ×4–5 — главный источник шонглиша!)
  - Доп. открытые корпуса шона (`gated=False`): `badrex/shona-speech`, `Beijuka/DigitalUmuganda_AfriVoice_shona`, `manassehzw/sna-dataset`
  - **10–15% английского replay** (`FLEURS en_us` / `en_za`), чтобы не стереть английский при дообучении
  - Реальные аугментации: **WhatsApp Opus (`16–24 kbps` через PyAV/ffmpeg)**, реальные шумы (`MUSAN`/`DEMAND`), реверберация салона, темп `0,88–1,22×`.

### Ветка B (если в Этапе 1 победит `omniASR-1B-v2` или `MMS`):
- Если `omniASR-CTC-1B-v2` INT8 уже бьёт `mms-v2` по `Ru chrF++` — подключаем его в приложение напрямую через `OfflineOmnilingualAsrCtcModelConfig` (`sherpa-onnx` уже в APK) без многочасового обучения!
- Если остаётся `MMS`: обучаем `mms-sna-v3` в **2–3× быстрее** (`--max-batch-sec 96 --max-batch-size 12 --num-workers 4`), снимаем 5%-й лимит с `Kittech`, добавляем `badrex/shona-speech` + `AfriVoice_shona` + реальный Opus 16–24 kbps + `MUSAN`, и тестируем словный бонус в `asr_05_tune_decoder.py`.
- Если `--gtcrn` в Этапе 1 улучшит `Car CER` и `Ru chrF++` без просадки на `FLEURS` — добавляем `gtcrn_simple.onnx` (`523 КБ`) перед ASR в Android.

---

## Этап 3 (3–4 часа на RTX 5070): дообучение `NLLB-1.3B v5` на реальных ошибках ASR и шонглише

Даже с лучшим ASR, `NLLB v4` теряет качество на шумных и длинных фразах. Для `v5` добавляем три новых слоя в `04_make_dataset.py`:
1. **Реальные пары `ASR-выход → чистый русский` (~20–30 тыс. пар):** прогоняем обучающие клипы `WaxalNLP` + `FLEURS` + `Kittech` через победивший ASR из Этапа 2 и учим `NLLB` переводить реальный «грязный» вывод распознавателя сразу в чистый русский.
2. **Склейка 2–3 коротких фраз без пунктуации (~15% батча):** учит `NLLB` не обрезать концовку длинных слитных реплик (как потеря `atokura akutogona kuti baba` в сегменте №10).
3. **Живой разговорный шона и шонглиш:** подключить диалоги из PDF-учебников (`FSI Shona`, `Fivaz & Ratzlaff` через NotebookLM — ссылки и промпты уже в `training/sources/SOURCES_CATALOG.md`) и разговорный сленг (`HappymoreMasoka/Working_with_shona-slang`, точные пары `roora` = жениться / `roorwa` = выйти замуж, `bhururu` = брат и т.д.).

---

## Этап 4 (опционально, если локальной RTX 5070 не хватит)

Аренда 1× **H100 80 ГБ** на 6–10 часов (~**\$20–\$40** на Vast.ai / RunPod) для:
- полного дообучения (full fine-tune, не LoRA) `whisper-large-v3-turbo` на 100+ часах шона + шонглиша + африканского английского;
- дистилляции чистых разговорных диалогов через сильную LLM-учителя в `NLLB-1.3B v5`.
