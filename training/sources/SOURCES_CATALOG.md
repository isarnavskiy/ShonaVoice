# Каталог проверенных источников для дообучения ShonaVoice (шона ↔ русский)

> **Дата ревизии:** 19 декабря 2026  
> **Статус ссылок:** все основные URL проверены напрямую (HTTP 200 / Hugging Face API / OPUS API / GitHub API). Закрытые датасеты с ручным доступом не обходятся и отмечены отдельно.  
> **Машиночитаемая версия:** [`sources.json`](sources.json)  
> **Готовые списки URL:** [`youtube_urls.txt`](youtube_urls.txt) (продублирован в `../data/custom/youtube_urls.txt` для `01b_youtube_subs.py`) и [`notebooklm_urls.txt`](notebooklm_urls.txt).

---

## ТОП-5 источников по отдаче для `v3` / `v4`

| Приоритет | Источник | Объём и языки | Почему это главный резерв роста |
| --- | --- | --- | --- |
| **1 (P0)** | [`michsethowusu/english-shona_sentence-pairs_mt560`](https://huggingface.co/datasets/michsethowusu/english-shona_sentence-pairs_mt560) | **763 546** пар `en ↔ sn` (`gated=False`) | Профессиональные человеческие переводы (MT560 / JW300): современная семейная, социальная, медицинская, историческая и бытовая проза — намного чище веб-краула NLLB. Требуется простая детокенизация Moses-пробелов перед пунктуацией (` , ` → `, `) и по желанию отсев ссылок на библейские стихи. |
| **2 (P0)** | [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele) (`sna_Latn` + `rus_Cyrl` + `eng_Latn`) | **4 500 прямых человеческих пар `sn ↔ ru`** (`900` вопросов + `3 600` вариантов ответа, `gated=False`) | Прямое выравнивание 1-в-1 по `(link, question_number)` между шона, русским и английским. **КРИТИЧНО (утечка тестов):** поле `flores_passage` брать в обучение **НЕЛЬЗЯ** (совпадает с FLORES-200) — использовать только `question` и `mc_answer1..4` (либо оставить весь Belebele как 3-й независимый тест `sn↔ru`). |
| **3 (P0)** | Открытые PDF-учебники для **NotebookLM**: **FSI Shona Basic Course** (534 стр.) + **Fivaz & Ratzlaff** (*Shona Language Lessons*) | Тысячи живых бытовых диалогов, дриллов и разговорных фраз `en ↔ sn` | Закрывают главный пробел текущих корпусов (живая устная речь и повседневные диалоги), дают вес **×3…×4** в `04_make_dataset.py`. |
| **4 (P1)** | [`HuggingFaceFW/finetranslations`](https://huggingface.co/datasets/HuggingFaceFW/finetranslations) (`sna_Latn`) | **83 574** документа аутентичного шона с английским переводом (`gated=False`) | Реальные статьи/вики/веб-тексты на шона с оценками `og_language_score` и `edu_score`. Английская сторона переведена LLM — **обязательно** фильтровать через LaBSE перед добавлением в обучение. |
| **5 (P1)** | Прямые официальные/разговорные источники + YouTube (`CommonGlot/udhr_plus`, `ayymen/Pontoon-Translations`, `masakhane/afrimgsm`, Конституция Зимбабве 2013 EN+SN, 10 YouTube-каналов, веб-разговорники, African Storybook / Bloom Library) | Суммарно ещё несколько тысяч чистых фраз разных доменов | Расширяют юридический, UI, учебный, детский и разговорный домены без опоры на веб-спам. |

---

## Раздел 1. Открытые параллельные датасеты (Hugging Face / OPUS / GitHub)

### 1.1. Новые источники (ещё НЕ подключены в `scripts/01_download.py`)

| ID / Ссылка | Языки | Объём | Доступ | Качество и примечания |
| --- | --- | --- | --- | --- |
| [`michsethowusu/english-shona_sentence-pairs_mt560`](https://huggingface.co/datasets/michsethowusu/english-shona_sentence-pairs_mt560) | `en ↔ sn` | **763 546** пар | `gated=False` (Parquet) | Человеческий перевод (MT560 / JW300). Нужна детокенизация Moses-пробелов (`" , "` → `", "`, `" ."` → `"."`), дедупликация и проверка на утечку с тестами. Лучший кандидат для защиты `ru→sn` от просадки. |
| [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele) (`sna_Latn`, `rus_Cyrl`, `eng_Latn`) | `sn ↔ ru ↔ en` | **900** вопросов + **3 600** ответов = **4 500** пар | `gated=False` | Профессиональный человеческий перевод, прямое `sn↔ru` выравнивание по `(link, question_number)`. **НЕ использовать `flores_passage`** (утечка FLORES-200)! |
| [`HuggingFaceFW/finetranslations`](https://huggingface.co/datasets/HuggingFaceFW/finetranslations) (`sna_Latn`) | `sn → en` | **83 574** документа | `gated=False` | Аутентичный шона с метаданными `og_language_score` (брать `>= 0.99`) и `edu_score` (брать `>= 2`). Перевод на английский машинный (LLM) — обязательна жёсткая фильтрация LaBSE. |
| [`CommonGlot/udhr_plus`](https://huggingface.co/datasets/CommonGlot/udhr_plus) (`sna_Latn`, `rus_Cyrl`, `eng_Latn`) | `sn ↔ ru ↔ en` | **~90** абзацев | `gated=False` | Всеобщая декларация прав человека, прямое выравнивание по ключу `unit` (`title`, `preamble.title`, статьи). Чистый человеческий перевод. |
| [`ayymen/Pontoon-Translations`](https://huggingface.co/datasets/ayymen/Pontoon-Translations) (`en-sn`) | `en ↔ sn` | **266** строк | `gated=False` | Человеческие переводы интерфейсов Mozilla Pontoon. При очистке отфильтровывать плейсхолдеры `%1$s`, `%1$d`. |
| [`masakhane/afrimgsm`](https://huggingface.co/datasets/masakhane/afrimgsm) (`sna`) | `en ↔ sn` | `train` + `test` | `gated=False` | Человеческий перевод математических/бытовых текстовых задач (параллельно английскому GSM8K). |
| [OPUS `CCAligned en-sn`](https://object.pouta.csc.fi/OPUS-CCAligned/v1/moses/en-sn.txt.zip) | `en ↔ sn` | **86 869** пар | Открытый ZIP | Веб-краул. Много шума (как в `MultiCCAligned`), поэтому использовать только после жёсткого фильтра LaBSE (`>= 0.75`) или как резерв после `mt560`. |
| [OPUS `Ubuntu v14.10`](https://opus.nlpl.eu/) (`en-sn`, `ru-sn`) | `en/ru ↔ sn` | Очень малый | Открытый ZIP | Короткие UI-строки локализации Ubuntu (`https://object.pouta.csc.fi/OPUS-Ubuntu/v14.10/moses/en-sn.txt.zip` и `ru-sn.txt.zip`). |
| [`CohereLabs/Global-MMLU`](https://huggingface.co/datasets/CohereLabs/Global-MMLU) (`sn`, `ru`, `en`) | `sn ↔ ru ↔ en` | **14 327** строк | `gated=False` | **Осторожно:** в подавляющем большинстве строк `is_annotated=False` (машинный перевод с английскими вкраплениями). Брать только проверенные строки или пропустить при наличии `mt560`. |

### 1.2. Что уже скачано в `01_download.py` (для учёта, чтобы не дублировать)

- **eBible** (`BibleNLP/ebible`: `sna-sna.txt` + `rus-russyn.txt`) → `27 936` чистых стихов.
- **NLLB** (`allenai/nllb`, топ-500k) → `304 226` чистых пар `en–sn`.
- **Google SMOL** (`google/smol`): `smolsent/en_sn.jsonl` и `smoldoc/en_sn.jsonl` уже скачаны полностью (`4 700` пар). *Проверено:* `sn_en.jsonl` — это зеркальная копия тех же `id` с `is_src_orig: false`, а в `gatitos/` файлов для `sn` нет.
- **Masakhane LAFAND-MT** (`masakhane-io/lafand-mt`, `en-sna`): в репозитории есть только `dev` и `test` (`1 561` пара) — уже скачаны полностью.
- **OPUS `en-sn`**: `wikimedia` (1 374), `translatewiki` (1 678), `Tatoeba` (42) — уже скачаны.
- **OPUS `MultiCCAligned ru-sn`** (48 976) — намеренно исключён ранее из-за машинного SEO-спама и сдвигов.
- **Эталонные тесты (НЕ включать в обучение!):** `NTREX-128`, `FLEURS` (все сплиты), `FLORES+` (`gated=auto`).

---

## Раздел 2. PDF-учебники, курсы и официальные документы (для NotebookLM)

### 2.1. Прямые открытые PDF (можно скачать и сразу загрузить в NotebookLM)

1. **FSI Shona Basic Course — Student Text (534 стр., 17.87 МБ, Public Domain)**
   - **Прямой PDF:** `https://fsi-languages.yojik.eu/languages/FSI/Shona/Basic/FSI%20-%20Shona%20Basic%20Course%20-%20Student%20Text.pdf`
   - **Страница курса (PDF + 35 аудиоуроков MP3):** https://fsi-languages.yojik.eu/languages/FSI/fsi-shona.html
   - **Полный архив (PDF + все MP3):** `https://fsi-languages.yojik.eu/archives/FSI-Shona.zip`
   - **Карточка ERIC:** https://eric.ed.gov/?id=ED012023
   - *Ценность:* эталонный диалоговый курс Госдепа США — сотни бытовых диалогов, реплик и грамматических подстановочных упражнений `en ↔ sn`.

2. **Derek Fivaz & Jeanette Ratzlaff — *Shona Language Lessons (New Edition)* (22.15 МБ, открытый PDF)**
   - **Прямой PDF (Archive.org):** `https://archive.org/download/fivaz-ratzlaff-shona-language-lessons-new-edition/Fivaz%20%26%20Ratzlaff%20-%20Shona%20Language%20Lessons%2C%20New%20Edition.pdf`
   - **Страница издания:** https://archive.org/details/fivaz-ratzlaff-shona-language-lessons-new-edition
   - *Ценность:* один из лучших практических самоучителей шона с живыми примерами, диалогами и словарём.

3. **Конституция Зимбабве 2013 года — официальные параллельные тексты (Veritas Zimbabwe)**
   - **Английский PDF:** `https://www.veritaszim.net/sites/veritas_d/files/Constitution%20of%20Zimbabwe%20Amendment%20%28No.%2020%29.pdf` (страница: https://www.veritaszim.net/node/315)
   - **Шона PDF (*Bumbiro reMitemo*):** `https://www.veritaszim.net/sites/veritas_d/files/Constitution%20of%20Zimbabwe%202013%20%28PDF%20Format%29%20SHONA.pdf` (страница: https://www.veritaszim.net/node/5738)
   - *Ценность:* чистый официальный и юридический параллельный текст, выровненный по главам и статьям.

### 2.2. Дополнительные академические учебники и словари (онлайн-чтение / заимствование)

- **Hazel Carter & G.P. Kahari — *Shona Language Course, Books I, II, & III*** (Univ. of Wisconsin–Madison, 1981): карточка ERIC https://eric.ed.gov/?id=ED358697, зеркало для чтения на Scribd https://www.scribd.com/document/516258652/Shona-Language-Course.
- **Aquilina Mawadza — *Shona-English, English-Shona (ChiShona) Dictionary and Phrasebook*** (Archive.org, заимствование): https://archive.org/details/shonaenglishengl00aqui.
- **M. Hannan — *Standard Shona Dictionary*** (Archive.org, заимствование): https://archive.org/details/standardshonadic0000hann.
- **Desmond Dale — *Shona Companion*** (Archive.org, заимствование): https://archive.org/details/shonacompanion0000dale.

### 2.3. Быстрая загрузка 4 открытых PDF на ПК (для загрузки в NotebookLM)

```bash
mkdir -p "training/data/custom/pdfs"
curl -L --fail -o "training/data/custom/pdfs/fsi_shona_basic_course.pdf" \
  "https://fsi-languages.yojik.eu/languages/FSI/Shona/Basic/FSI%20-%20Shona%20Basic%20Course%20-%20Student%20Text.pdf"
curl -L --fail -o "training/data/custom/pdfs/fivaz_ratzlaff_shona_lessons.pdf" \
  "https://archive.org/download/fivaz-ratzlaff-shona-language-lessons-new-edition/Fivaz%20%26%20Ratzlaff%20-%20Shona%20Language%20Lessons%2C%20New%20Edition.pdf"
curl -L --fail -o "training/data/custom/pdfs/constitution_zimbabwe_en.pdf" \
  "https://www.veritaszim.net/sites/veritas_d/files/Constitution%20of%20Zimbabwe%20Amendment%20%28No.%2020%29.pdf"
curl -L --fail -o "training/data/custom/pdfs/constitution_zimbabwe_sn.pdf" \
  "https://www.veritaszim.net/sites/veritas_d/files/Constitution%20of%20Zimbabwe%202013%20%28PDF%20Format%29%20SHONA.pdf"
```

### 2.4. Готовые промпты для NotebookLM

> **Золотое правило:** LLM склонны галлюцинировать грамматику шона. Во всех промптах **жёстко запрещайте придумывать фразы на шона** — брать только то, что дословно есть в источниках.

**Промпт А — извлечение из англо-шонских учебников и сайтов (самый безопасный путь → `data/custom/nl_*.eng-sna.tsv`, затем автоперевод + фильтр LaBSE):**
```text
Извлеки из загруженных источников (главы/уроки X–Y) ВСЕ полные фразы, диалоги и примеры предложений на языке шона вместе с их точным английским переводом из текста.
Строгие правила:
1. НЕ придумывай новые фразы на шона и НЕ меняй орфографию шона из источника.
2. Убирай тоновые диакритики и фонетические пометки (если в учебнике стоят знаки тонов или слэши), оставляя нормальное написание.
3. Пропускай одиночные слова без контекста (кроме приветствий и формул вежливости).
4. Выведи строго в формате TSV (два столбца через знак табуляции, без нумерации, без заголовков, без пояснений и без markdown-таблиц):
английский	шона
```

**Промпт Б — прямое извлечение с переводом на русский (→ `data/custom/nl_*.sna-rus.tsv`):**
```text
Извлеки из загруженных источников ВСЕ бытовые фразы, диалоги и примеры предложений на шона и переведи их английское значение на естественный разговорный русский язык.
Строгие правила:
1. Фразу на шона бери ДОСЛОВНО из источника — ничего не дописывай и не придумывай на шона.
2. Перевод на русский делай точным по смыслу (без домысливания), ориентируясь на перевод/объяснение в источнике.
3. Выведи строго в формате TSV без заголовка, нумерации и пояснений:
шона	русский
```

**Промпт В — выравнивание параллельных PDF (Конституция Зимбабве EN + SN → `data/custom/constitution.eng-sna.tsv`):**
```text
Сопоставь раздел/главу N из англоязычного и шоноязычного PDF Конституции Зимбабве 2013 года построчно/по предложениям.
Бери только полностью совпадающие по смыслу статьи и пункты. Не придумывай текст.
Формат вывода — строго TSV без заголовка и нумерации:
английский	шона
```

**Промпт Г — разбор обучающих YouTube-роликов в NotebookLM:**
```text
Извлеки из транскриптов загруженных YouTube-уроков все фразы и предложения на шона, которые преподаватель разбирает и переводит на английский.
Пропускай болтовню, вступления, просьбы подписаться и отдельные буквы.
Если в автотранскрипте слово на шона явно искажено и непонятно — пропусти строку.
Выведи строго в формате TSV без нумерации:
английский	шона
```

---

## Раздел 3. YouTube-каналы и подкасты

Все 10 каналов ниже проверены (HTTP 200) и уже добавлены в [`youtube_urls.txt`](youtube_urls.txt) и `training/data/custom/youtube_urls.txt`.

### 3.1. Обучающие каналы (лучше всего для NotebookLM и сбора субтитров)

| Канал | URL | Тематика и как использовать |
| --- | --- | --- |
| **Speak Shona** (Tsitsi) | https://www.youtube.com/@speak-shona | Главный структурированный канал по шона: *Basic Shona Course*, *Shona 101 Grammar*, бытовые фразы и диалоги. Идеально для NotebookLM (ссылки на уроки) и проверки субтитров. |
| **Shonaland** | https://www.youtube.com/@Shonaland | Плейлисты *Common Shona Language Phrases*, направления, покупки, повседневные диалоги `EN → SN`. |
| **Shona 4 All** | https://www.youtube.com/@Shona4Allofficial | Короткие уроки фраз на каждый день, грамматика, произношение. |
| **SARURA KIDS** | https://www.youtube.com/@SARURAKIDS | Простая живая речь, сказки, мультфильмы и семейные диалоги на шона. |
| **Learn Zimbabwe** | https://www.youtube.com/@learnshona-ds4yh | Базовая лексика, алфавит, числа, песни и лирика на шона. |
| **Zimerica** | https://www.youtube.com/@Zimerica | Культурные диалоги и базовые фразы Зимбабве/шона. |
| **learnshona** | https://www.youtube.com/@LearnShona | Обучающие ролики и базовые уроки шона. |

### 3.2. Живая зимбабвийская речь, новости, сатира и скетчи (для `01b_youtube_subs.py` / будущего ASR)

| Канал | URL | Тематика и примечания |
| --- | --- | --- |
| **VOAZimbabwe** (Studio 7) | https://www.youtube.com/@voazimbabwe | Новости и ток-шоу *Livetalk* на живом зимбабвийском шона и английском. |
| **BUSTOP TV** | https://www.youtube.com/@BustopTV | Молодёжные зимбабвийские комедийные скетчи на разговорном шона (у многих роликов есть английские субтитры). |
| **Magamba TV** | https://www.youtube.com/@MagambaTV | Политическая сатира, интервью и репортажи из Зимбабве. |

### 3.3. Подкасты

- **Speak Shona Podcast** (Tsitsi):
  - Сайт (также истории *Ngano* и уроки): https://www.speakshona.com/
  - Apple Podcasts: https://podcasts.apple.com/us/podcast/speak-shona/id1759826420
  - Spotify: https://open.spotify.com/show/0o0BniKcbewakP1yL04Mmw

> **Важно для `01b_youtube_subs.py`:** запускайте сначала без `--allow-auto` (только ручные субтитры) и с `--max-videos 50`, чтобы быстро проверить, какие каналы отдают двойные дорожки `sn + en` / `sn + ru`. Если использовать `--allow-auto`, **обязательно** проверяйте `youtube.sna-rus.tsv` (или добавьте фильтр LaBSE), т.к. `custom.sna-rus.tsv` сейчас идёт в обучение с весом **×4** без LaBSE.

---

## Раздел 4. Сайты-разговорники, словари, открытые книги и медиа

### 4.1. Онлайн-разговорники и учебные сайты (удобно добавлять в NotebookLM или парсить)

- **Omniglot — Useful Shona phrases** (52+ строки основных фраз, чистая HTML-таблица): https://omniglot.com/language/phrases/shona.php
- **Omniglot — Shona alphabet & sample text:** https://omniglot.com/writing/shona.php
- **iLanguages — Shona phrases & lessons:** https://ilanguages.org/shona_phrases.php и https://ilanguages.org/shona.php
- **Learn101 — Shona phrases & lessons:** https://learn101.org/shona_phrases.php и https://learn101.org/shona.php
- **Lugha Yangu — Shona dictionary & phrases:** https://lughayangu.com/shona
- **Speak Shona (уроки, сказки *Ngano*, материалы):** https://www.speakshona.com/
- **Wikivoyage — Shona phrasebook (CC BY-SA):** https://en.wikivoyage.org/wiki/Shona_phrasebook *(в скриптах Wikimedia может отдавать `429` без User-Agent/API — открывать в браузере или через API)*
- **Wikibooks — Shona (CC BY-SA):** https://en.wikibooks.org/wiki/Shona

### 4.2. Открытые двуязычные книги и гуманитарные глоссарии

- **African Storybook** (детские рассказы с лицензией **CC BY 4.0** на шона и английском — отличная простая повествовательная речь): https://www.africanstorybook.org/
- **Bloom Library (фильтр `language:sn`)** (открытые книги на шона, часто с английским исходником): https://bloomlibrary.org/#!/language:sn
- **CLEAR Global Glossaries** (бывш. Translators without Borders — медицинские, гуманитарные и бытовые термины на шона и английском): https://glossaries.clearglobal.org/

### 4.3. Словари, базы примеров и медиа (ручной/браузерный доступ)

- **Glosbe — Шона ↔ Русский** (словарь + память переводов): https://glosbe.com/sn/ru *(ботов блокирует 403, работает в браузере)*
- **Glosbe — Шона ↔ Английский:** https://glosbe.com/sn/en
- **Tatoeba (шона ↔ английский / русский):** https://tatoeba.org/en/sentences/search?from=sna&to=eng и https://tatoeba.org/en/sentences/search?from=sna&to=rus *(экспорт OPUS Tatoeba `en-sn` уже в `01_download.py`, но на сайте появляются новые фразы)*
- **Forvo — произношения шона** (слова и короткие фразы с переводами, включая русский): https://forvo.com/languages/sn/
- **VOA Shona** (ежедневные новости на современном шона): https://www.voashona.com/
- **JW.org** (шона: https://www.jw.org/sn/, русский: https://www.jw.org/ru/ — огромная база человеческих параллельных статей/брошюр, однако значительная часть уже представлена в `michsethowusu/english-shona_sentence-pairs_mt560`).

---

## Раздел 5. Приложения для изучения языков (аналоги Duolingo) и карточки

| Платформа | Есть ли шона? | Русский интерфейс | Полезность для дообучения / сбора фраз |
| --- | --- | --- | --- |
| **Duolingo** | **Нет** | — | Курса шона не существует. |
| **Qlango** | **Да (A1–A2)** | **Да** | https://qlango.com/learn-shona/ — ближайший аналог Duolingo по формату (короткие бытовые предложения, глаголы, базовая грамматика с переводом на русский). |
| **uTalk** | **Да** | **Да** | https://utalk.com/en/store/shona — тематические бытовые фразы с озвучкой носителей (мужской и женский голоса). Платный; полезен как эталонный список тем и живых формулировок. |
| **Bluebird Languages** | **Да** | **Да** | https://bluebirdlanguages.com/ — аудиокурс шона с озвучкой и диктором на русском языке (разговорные шаблоны и фразы). |
| **AnkiWeb / Quizlet** | **Пользовательские колоды** | Частично | https://ankiweb.net/shared/decks (искать `shona` во внутреннем поиске — внешние поисковики не индексируют колоды). Скачанные `.apkg` (это SQLite-базы внутри ZIP) легко конвертируются Python-скриптом прямо в `.tsv`. |
| **50languages / Loecsen / Memrise (официальные)** | **Нет** | — | Официальных курсов шона нет (сообщество Memrise закрыто). |

---

## Раздел 6. Русскоязычные площадки (VK Видео, Rutube, Дзен, книги)

Проведена целевая проверка русскоязычных видеоплатформ и ресурсов:

- **VK Видео и Rutube:** профильных видеокурсов, уроков с субтитрами или разговорников по языку шона **не обнаружено** (поиск по слову «шона» выдаёт почти исключительно контент про актёров/бойцов по имени Шон).
- **Яндекс.Дзен:** встречаются только научно-популярные заметки о Зимбабве и значении имён народа шона — материала для обучения MT нет.
- **Книги на русском (коммерческие, для личного использования / ручного пополнения `phrasebook.sna-rus.tsv`):**
  - Юрий Ржевский — *«Русский-Шона разговорник»* (ЛитРес / Ridero);
  - Юрий Ржевский — *«Учебник языка Шона»* (Ridero / Яндекс Книги).
- **MasterAnyLanguage (раздел Russian → Shona):** на сайте были базовые русско-шонские списки, но **SSL-сертификат домена просрочен** — использовать осторожно и не включать в автоматические скрипты.
- **Лучшие открытые русско-шонские точки:** **Glosbe** (`glosbe.com/sn/ru`), **Forvo** (`forvo.com/languages/sn/`), а для машинного обучения — прямые многоязычные корпуса **`facebook/belebele` (4 500 Q&A пар)** и **`CommonGlot/udhr_plus` (~90 абзацев)**.

---

## Раздел 7. Бонус: открытые речевые (ASR) корпуса и NLP-репозитории

Пригодится, если в будущем понадобится улучшать распознавание речи шона (сейчас в ShonaVoice используется `MMS-1B`) или словарь разговорного сленга:

### 7.1. Речевые корпуса шона (Hugging Face, `gated=False`)

- [`google/WaxalNLP`](https://huggingface.co/datasets/google/WaxalNLP) (`sna_asr`) — **102 969** аудиозаписей с транскрипциями живой зимбабвийской речи (описания бытовых сцен носителями).
- [`manassehzw/shona-bible-bdsc-aligned`](https://huggingface.co/datasets/manassehzw/shona-bible-bdsc-aligned) — **62 568** выровненных аудио-текст фрагментов.
- [`badrex/shona-speech`](https://huggingface.co/datasets/badrex/shona-speech) — **~17 600** записей ASR.
- [`manassehzw/sna-dataset`](https://huggingface.co/datasets/manassehzw/sna-dataset) — **16 980** очищенных записей с оценками `snr_db` и `quality_score`.
- [`realtime-speech/shona1`](https://huggingface.co/datasets/realtime-speech/shona1) — **~16 800** записей речи `sn_ZW`.
- [`Beijuka/DigitalUmuganda_AfriVoice_shona`](https://huggingface.co/datasets/Beijuka/DigitalUmuganda_AfriVoice_shona) — африканский речевой корпус AfriVoice для шона.

### 7.2. Сленг, монолингвальные корпуса и NLP-инструменты (GitHub / HF)

- [`HappymoreMasoka/Working_with_shona-slang`](https://github.com/HappymoreMasoka/Working_with_shona-slang) — ~34 000 сообщений WhatsApp с кодовым переключением `shona+english` и аннотациями сленга/намерений (монолингвальный, не параллельный — полезен для извлечения словаря современного сленга).
- [`HappymoreMasoka/shona-spacy`](https://github.com/HappymoreMasoka/shona-spacy) — морфологический анализатор и JSON-лексикон шона (классы существительных *Mupanda 1–18*).
- [`dzinampini/shona-nlp-tools-mapping`](https://github.com/dzinampini/shona-nlp-tools-mapping) — поддерживаемый каталог NLP-ресурсов и датасетов по шона (`data.json`).
- [`AfriSpeech/africa-corpus-builder`](https://github.com/AfriSpeech/africa-corpus-builder) — сборщик корпусов для африканских языков с поддержкой `sna`.
- [`scaleszw/scales_shona_ai`](https://huggingface.co/datasets/scaleszw/scales_shona_ai) (671 строка — короткие диалоговые приветствия/инструкции).
- [`saillab/alpaca-shona-cleaned`](https://huggingface.co/datasets/saillab/alpaca-shona-cleaned) (52 002 строки — машинный перевод Alpaca на шона, много английских вставок, низкий приоритет для MT).
- [`michsethowusu/Code-170k-shona`](https://huggingface.co/datasets/michsethowusu/Code-170k-shona) (~177 000 диалогов о программировании на шона, узкоспециализированный).

---

## Раздел 8. Пошаговая стратегия интеграции в конвейер ShonaVoice

1. **Этап 1 — максимальный автоматический прирост (без ручной работы):**
   - Добавить в `01_download.py` и `02_clean.py`:
     - **`mt560`** (`michsethowusu/english-shona_sentence-pairs_mt560`) с детокенизацией Moses-пунктуации → использовать как основной чистый источник `en–sn` (вместе с SMOL/LAFAND/OPUS и взамен части шумного веб-краула NLLB — это должно убрать просадку `ru→sn`!).
     - **`facebook/belebele`** (ТОЛЬКО `question` + `mc_answer1..4`, строго исключая `flores_passage`!) + **`CommonGlot/udhr_plus`** → прямые человеческие пары `sn ↔ ru` в отдельный чистый файл (с проверкой на 0 пересечений с `NTREX` / `FLEURS` / `FLORES+`).
     - **`ayymen/Pontoon-Translations`** (после очистки от `%s`/`%d`) и **`masakhane/afrimgsm`** → в `gold.eng-sna.tsv`.
   - Опционально: выборка `edu_score >= 3` из `HuggingFaceFW/finetranslations` (`sna_Latn`) с обязательной фильтрацией LaBSE (`>= 0.72`).
2. **Этап 2 — NotebookLM (живые разговорные фразы и диалоги):**
   - Скачать 4 PDF командой из раздела 2.3 и загрузить по блокам из [`notebooklm_urls.txt`](notebooklm_urls.txt).
   - Выгрузить TSV по промптам А/Б/В/Г:
     - пары `английский<TAB>шона` класть в `training/data/custom/nl_*.eng-sna.tsv` (автоматически попадут в `gold`, пройдут перевод `en→ru` и фильтр LaBSE, вес **×3**);
     - пары `шона<TAB>русский` класть в `training/data/custom/nl_*.sna-rus.tsv` (попадут в `custom`, вес **×4**).
   - **Рекомендуемая доработка `03_synthetic.py`:** добавить LaBSE-проверку (например `>= 0.65`) для автособранных `data/custom/*.sna-rus.tsv` (оставив ручной `phrasebook.sna-rus.tsv` без фильтра), чтобы исключить случайные сдвиги из `ru→sn`.
3. **Этап 3 — YouTube субтитры (`01b_youtube_subs.py`):**
   - Список каналов уже положен в `training/data/custom/youtube_urls.txt`.
   - В WSL2 (`~/venvs/train`, после `pip install yt-dlp`) запустить:
     ```bash
     python scripts/01b_youtube_subs.py --max-videos 50
     ```
   - Затем выполнить `python scripts/02_clean.py`, проверить статистику и запустить `bash scripts/run_pipeline.sh --fresh`.
