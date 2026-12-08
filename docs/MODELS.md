# Офлайн-модели Shona Voice

Текст, запись с микрофона и синтез речи обрабатываются на телефоне. В APK входят распознавание шона и голос шона EveryVoice (6 файлов, 1,15 ГБ). Переводчик NLLB 1.3B, распознавание русской речи GigaAM и русские голоса Piper (2,41 ГБ) приложение скачивает один раз при первом запуске: вместе они не помещаются в один файл на GitHub. После этого интернет не нужен.

| Функция | Модель и особенности | Источники |
| --- | --- | --- |
| Перевод между русским и шона | NLLB-200 distilled 1.3B, графы INT8 и токенизатор SentencePiece. С шона на русский по умолчанию через английский (chrF 68,6 против 62,2 напрямую). При переводе на шона декодер сравнивает три продолжения. До 2000 символов за запрос. Скачивается при первом запуске. | [Meta AI](https://huggingface.co/facebook/nllb-200-distilled-1.3B) · [Экспорт](../tools/variants/build_nllb_large.py) |
| Распознавание русской речи | GigaAM v3 CTC от Сбера через sherpa-onnx. Скачивается при первом запуске. | [Salute Developers](https://github.com/salute-developers/GigaAM) |
| Распознавание шона | MMS-1B-all, общие веса INT8 и адаптер шона. Запись до 30 секунд приводится к моно, 16 кГц. При распознавании шона дополнительно учитываются частоты сочетаний букв. | [Meta AI](https://huggingface.co/facebook/mms-1b-all) · [ONNX-экспорт OpenVoiceOS](https://huggingface.co/OpenVoiceOS/mms-1b-all-onnx/tree/6007394849e9b73c001ed688be99f5b6ad3f464c) |
| Озвучивание шона | EveryVoice: FastSpeech2 и HiFi-GAN, 22,05 кГц. Отдельная модель шона обучена на корпусе OpenBibleTTS, обе её части работают на CPU. Буквы, которых голос не знает (l, q, x, буквы с диакритикой, кириллица, другие алфавиты), приложение заменяет похожими по звучанию (`EveryVoiceText.kt`), поэтому голос читает любой текст. | [multilingual-tts](https://huggingface.co/multilingual-tts/EveryVoice-OpenBible-Shona/tree/76dd224de0f4f05034b6f4e561f21dd83dd6c102) · [Воспроизводимый экспорт](../tools/everyvoice/README.md) |
| ИИ-помощник (по желанию) | Gemma 4 E2B instruction-tuned в формате LiteRT-LM (`gemma-4-E2B-it.litertlm`, 2,59 ГБ, SHA-256 1819…a63c), работает через Google LiteRT-LM 0.20.0 на видеокарте или процессоре телефона. Правит английский промежуточный перевод и выбирает лучший из вариантов. NLLB переводит результат. Скачивается только по кнопке в настройках, прямо с Hugging Face. | [litert-community](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) · [Карточка модели](https://ai.google.dev/gemma/docs/core/model_card_4) |
| Озвучивание русского | Голоса Piper ru_RU (Ирина по умолчанию, Денис, Дмитрий, Руслан) через sherpa-onnx и espeak-ng. Скачиваются при первом запуске. | [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU) |

## Лицензии

Веса моделей Meta AI распространяются по **CC BY-NC 4.0**. Лицензия разрешает копирование, распространение и адаптацию для некоммерческих целей. При передаче весов или их производных указывайте авторство, ссылку на лицензию и внесённые изменения, сохраняя предоставленные уведомления. Для коммерческого использования этих весов требуется отдельное разрешение правообладателя. [Условия CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

Адаптация EveryVoice OpenBible Shona и её исходные веса доступны по [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Для распознавания шона таблица сочетаний букв построена на текстах Leipzig Corpora Collection (CC BY-NC 4.0) и обучающих транскрипциях FLEURS (CC BY 4.0). Лицензия адаптированной таблицы — CC BY-NC 4.0. [Исходные данные, авторы и описание обработки](../app/src/main/resources/asr_language/NOTICE.txt)

Gemma 4 E2B и среда LiteRT-LM от Google распространяются по Apache License 2.0. [Gemma 4](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) · [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)

Лицензия среды вычисления Microsoft ONNX Runtime 1.22.0 — MIT. Для библиотеки токенизации Google SentencePiece 0.2.1 действует Apache License 2.0. [ONNX Runtime 1.22.0](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.pom) · [SentencePiece 0.2.1](https://github.com/google/sentencepiece/blob/v0.2.1/LICENSE)

## Ограничения

Модели ошибаются, особенно на шона: в распознавании редких слов и в переводе дат, имён и чисел. Важное стоит сверять с собеседником. Сравнение качества и скорости моделей перевода описано в [VARIANTS.md](VARIANTS.md).
