# Авторы, исходные модели и изменения

Модели NLLB и MMS происходят из исследовательских проектов Meta AI. На них действует [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Имена авторов конвертаций, идентификаторы версий и сведения о модификациях приведены ниже. Условия распространяются и на подготовленные для этого приложения производные веса.

| Компонент | Происхождение | Изменения в этой сборке |
| --- | --- | --- |
| MMS ASR | [Meta AI, MMS-1B-all](https://huggingface.co/facebook/mms-1b-all), [Pratap и др., Scaling Speech Technology to 1,000+ Languages](https://arxiv.org/abs/2305.13516). Экспорт [OpenVoiceOS](https://huggingface.co/OpenVoiceOS/mms-1b-all-onnx/tree/6007394849e9b73c001ed688be99f5b6ad3f464c) | Зафиксированы адаптеры русского и шона, подготовлены словари CTC и совместимое представление весов ConvInteger. Оба графа читают один внешний файл весов |
| NLLB-200 distilled 600M | [Meta AI, NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M), квантованный [экспорт Xenova](https://huggingface.co/Xenova/nllb-200-distilled-600M/tree/261c31d1a5732c67cdd16d80e8d6088507c7ccea) | Использованы INT8-графы. Приложение использует выбор выходного токена для одного направления, а для другого собирает из фиксированного графа локальную версию, возвращающую оценки нескольких продолжений. Исходный словарь SentencePiece сохранён |
| MMS-TTS-SNA | [Meta AI, голос шона](https://huggingface.co/facebook/mms-tts-sna), ONNX-пакет [willwade](https://huggingface.co/willwade/mms-tts-multilingual-models-onnx/tree/4f49fc254f11ddb0e35fbf25b6e48b04463a6779/sna) | Выбрана модель шона. Постоянные ядра Conv прошли статическое INT8-квантование и калибровку на фразах шона. Добавлено описание словаря |
| EveryVoice OpenBible Shona | [multilingual-tts и OpenBibleTTS, исходная ревизия](https://huggingface.co/multilingual-tts/EveryVoice-OpenBible-Shona/tree/76dd224de0f4f05034b6f4e561f21dd83dd6c102) · [статья](https://arxiv.org/abs/2606.09553) | Для работы на CPU акустическая модель и генератор звука экспортированы в два динамических графа ONNX. Веса, голосовой словарь и их адаптации распространяются по [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). |
| MMS-TTS-RUS | [Meta AI, голос русского языка](https://huggingface.co/facebook/mms-tts-rus), ONNX-пакет [Will Wade и соавторов](https://huggingface.co/willwade/mms-tts-multilingual-models-onnx/tree/4f49fc254f11ddb0e35fbf25b6e48b04463a6779/rus) | Граф ONNX включён в исходном виде. Словарь преобразован в JSON, а приложение нормализует русский текст перед синтезом |

Для декодирования шона по текстам Leipzig Corpora Collection и обучающим транскрипциям Google FLEURS рассчитана таблица частот сочетаний букв. Источник и лицензия таблицы указаны в `app/src/main/resources/asr_language/NOTICE.txt`.

Среда инференса [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime) распространяется под лицензией MIT. Токенизатор [Google SentencePiece](https://github.com/google/sentencepiece) и [Gradle](https://gradle.org/) используют Apache License 2.0. Соответствующие тексты и уведомления для исполняемых компонентов находятся в каталоге `licenses/`.

## Тестовая сборка: модели для сравнения

Тестовая сборка может скачать дополнительные модели с пре-релиза [test-models](https://github.com/isarnavskiy/ShonaVoice/releases/tag/test-models). Они не входят в APK и в основную версию.

| Компонент | Происхождение | Изменения |
| --- | --- | --- |
| NLLB-200 distilled 1.3B | [Meta AI](https://huggingface.co/facebook/nllb-200-distilled-1.3B), CC BY-NC 4.0 | Экспорт в ONNX через Optimum, динамическое INT8-квантование, выходы для выбора нескольких продолжений ([tools/variants/build_nllb_large.py](tools/variants/build_nllb_large.py)) |
| Голоса Piper ru_RU: Денис, Дмитрий, Ирина, Руслан | [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU) в упаковке [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models), данные espeak-ng (GPL-3.0) | Без изменений. Лицензия каждого голоса указана в его карточке модели |
| GigaAM v3 CTC | [Salute Developers, GigaAM](https://github.com/salute-developers/GigaAM), MIT, в упаковке [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) | Без изменений |
| sherpa-onnx v1.12.29 | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), Apache License 2.0 | Kotlin API в `app/src/main/java/com/k2fsa/sherpa/onnx` без изменений, нативная библиотека со статически связанной ONNX Runtime 1.17.1 входит только в тестовую сборку |
