# Авторы, исходные модели и изменения

Модели NLLB и MMS происходят из исследовательских проектов Meta AI. На них действует [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Имена авторов конвертаций, идентификаторы версий и сведения о модификациях приведены ниже. Условия распространяются и на подготовленные для этого приложения производные веса.

| Компонент | Происхождение | Изменения в этой сборке |
| --- | --- | --- |
| MMS ASR | [Meta AI, MMS-1B-all](https://huggingface.co/facebook/mms-1b-all), [Pratap и др., Scaling Speech Technology to 1,000+ Languages](https://arxiv.org/abs/2305.13516). Экспорт [OpenVoiceOS](https://huggingface.co/OpenVoiceOS/mms-1b-all-onnx/tree/6007394849e9b73c001ed688be99f5b6ad3f464c) | Зафиксирован адаптер шона, подготовлены словарь CTC и совместимое представление весов ConvInteger. Граф читает внешний файл весов |
| EveryVoice OpenBible Shona | [multilingual-tts и OpenBibleTTS, исходная ревизия](https://huggingface.co/multilingual-tts/EveryVoice-OpenBible-Shona/tree/76dd224de0f4f05034b6f4e561f21dd83dd6c102) · [статья](https://arxiv.org/abs/2606.09553) | Для работы на CPU акустическая модель и генератор звука экспортированы в два динамических графа ONNX. Веса, голосовой словарь и их адаптации распространяются по [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). |

Для декодирования шона по текстам Leipzig Corpora Collection и обучающим транскрипциям Google FLEURS рассчитана таблица частот сочетаний букв. Источник и лицензия таблицы указаны в `app/src/main/resources/asr_language/NOTICE.txt`.

Среда инференса [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime) распространяется под лицензией MIT. Токенизатор [Google SentencePiece](https://github.com/google/sentencepiece) и [Gradle](https://gradle.org/) используют Apache License 2.0. Соответствующие тексты и уведомления для исполняемых компонентов находятся в каталоге `licenses/`.

## Модели, которые приложение скачивает при первом запуске

Эти модели не помещаются в APK вместе со встроенными (файл на GitHub ограничен 2 ГБ). Приложение скачивает их один раз с пре-релиза [test-models](https://github.com/isarnavskiy/ShonaVoice/releases/tag/test-models) и проверяет SHA-256 каждого файла по списку внутри APK (`app/src/main/assets/standard-models.json`).

| Компонент | Происхождение | Изменения |
| --- | --- | --- |
| MMS-1B · Шона (v2) | [Meta AI, MMS-1B-all](https://huggingface.co/facebook/mms-1b-all) (CC BY-NC 4.0), [OpenVoiceOS](https://huggingface.co/OpenVoiceOS/mms-1b-all-onnx/tree/6007394849e9b73c001ed688be99f5b6ad3f464c), [Google WaxalNLP](https://huggingface.co/datasets/google/WaxalNLP) и [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0) | Дообученный адаптер шона (`2,23M` параметров, `sna-v2.onnx`, 15,2 МБ) на живой речи и шумовых аугментациях; переиспользует встроенный файл весов `model.int8.onnx_data` |
| NLLB-200 distilled 1.3B (v4) | [Meta AI](https://huggingface.co/facebook/nllb-200-distilled-1.3B), CC BY-NC 4.0 | Дообучена LoRA (v4) на корпусах шона ⇄ русский, словарь сжат до 67 829 токенов (`sna/rus/eng`), экспорт в ONNX через Optimum и динамическое INT8-квантование ([tools/variants/build_nllb_large.py](tools/variants/build_nllb_large.py)) |
| Голоса Piper ru_RU: Ирина, Дмитрий | [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU) в упаковке [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models), данные espeak-ng (GPL-3.0) | Без изменений. Лицензия каждого голоса указана в его карточке модели |
| Whisper tiny (определение языка речи) | [OpenAI Whisper](https://github.com/openai/whisper), MIT, в упаковке [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) (sherpa-onnx-whisper-tiny, INT8) | Без изменений. Используется только как «русская речь или нет» |
| GigaAM v3 CTC | [Salute Developers, GigaAM](https://github.com/salute-developers/GigaAM), MIT, в упаковке [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) | Без изменений |
| sherpa-onnx v1.12.29 | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), Apache License 2.0 | Kotlin API в `app/src/main/java/com/k2fsa/sherpa/onnx` без изменений, нативная библиотека со статически связанной ONNX Runtime 1.17.1 входит в APK |
