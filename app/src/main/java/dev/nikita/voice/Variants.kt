package dev.nikita.voice

import org.json.JSONObject

/**
 * The production model set: direct NLLB-200 1.3B v5 (INT8) translation, Meta OmniASR 1B v2 Shona ASR
 * (with MMS-1B v2 fallback), GigaAM v3 Russian ASR, Whisper tiny language ID, Piper Russian voices
 * (Irina / Dmitri), and EveryVoice Shona speech output.
 */
internal object Variants {
    /** Packs of this kind hold the NLLB translator in the layout Nllb.kt reads. */
    const val TRANSLATOR_KIND = "translation"
    const val DEFAULT_TRANSLATOR = "nllb-1.3b"
    const val SHONA_ASR_OMNI = "omniasr-sna-v2"
    const val RUSSIAN_ASR = "gigaam-ru"
    /** Whisper tiny, used only to tell Russian speech from Shona. */
    const val LANGUAGE_ID = "whisper-tiny"
    const val RUSSIAN_VOICE_KIND = "voice-ru"
    const val DEFAULT_RUSSIAN_VOICE = "piper-ru-irina"
    private val RUSSIAN_VOICES = setOf("piper-ru-irina", "piper-ru-dmitri")

    @Volatile var russianVoice = DEFAULT_RUSSIAN_VOICE
    @Volatile var autoPivotShonglish = true
    val translator: String = DEFAULT_TRANSLATOR

    fun update(settings: JSONObject) {
        russianVoice = settings.optString("ruVoice", DEFAULT_RUSSIAN_VOICE)
            .takeIf { it in RUSSIAN_VOICES } ?: DEFAULT_RUSSIAN_VOICE
    }

    /**
     * Direct translation is used by default on pure Shona (faster and stronger on FLEURS/NTREX).
     * When [autoPivotShonglish] is enabled and [fast] is off, Shona -> Russian phrases with clear
     * English Shonglish insertions route through English (sn -> en -> ru).
     */
    fun viaEnglish(src: String, dst: String, text: String = "", fast: Boolean = false): Boolean =
        src == "sna" && dst == "rus" && !fast && autoPivotShonglish && text.isNotEmpty() && SpeechFilter.isShonglish(text)

    fun routeLabel(src: String, dst: String, viaEnglish: Boolean = false): String =
        if (viaEnglish) "через англ." else "напрямую"
}
