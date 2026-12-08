package dev.nikita.voice

import org.json.JSONObject

/**
 * The standard model set and the few choices left in settings. Translation is NLLB-200 1.3B,
 * Russian speech is recognized by GigaAM and spoken by Piper, Shona is spoken by EveryVoice.
 */
internal object Variants {
    const val TRANSLATOR = "nllb-1.3b"
    const val TRANSLATOR_LABEL = "NLLB 1.3B"
    const val RUSSIAN_ASR = "gigaam-ru"
    /** Whisper tiny, used only to tell Russian speech from Shona. */
    const val LANGUAGE_ID = "whisper-tiny"
    /** Optional on-device language model that edits the English pivot and picks the best variant. */
    const val AI_EDITOR = "gemma-4-e2b"
    const val AI_EDITOR_FILE = "gemma-4-E2B-it.litertlm"
    const val AI_EDITOR_LABEL = "Gemma 4 E2B"
    const val RUSSIAN_VOICE_KIND = "voice-ru"
    const val DEFAULT_RUSSIAN_VOICE = "piper-ru-irina"

    /** NLLB learned mostly from pairs with English: Shona to Russian via English scored chrF 68.6 against 62.2. */
    @Volatile var shonaToRussianViaEnglish = true
    @Volatile var russianToShonaViaEnglish = false
    @Volatile var russianVoice = DEFAULT_RUSSIAN_VOICE

    fun update(settings: JSONObject) {
        shonaToRussianViaEnglish = settings.optString("routeSnRu", "pivot") != "direct"
        russianToShonaViaEnglish = settings.optString("routeRuSn", "direct") == "pivot"
        russianVoice = settings.optString("ruVoice", DEFAULT_RUSSIAN_VOICE)
            .takeIf { it.startsWith("piper-ru-") } ?: DEFAULT_RUSSIAN_VOICE
    }

    fun viaEnglish(src: String, dst: String): Boolean = when {
        src == "sna" && dst == "rus" -> shonaToRussianViaEnglish
        src == "rus" && dst == "sna" -> russianToShonaViaEnglish
        else -> false
    }

    fun routeLabel(src: String, dst: String, viaEnglish: Boolean = viaEnglish(src, dst)): String =
        if (viaEnglish) "через английский" else "напрямую"
}
