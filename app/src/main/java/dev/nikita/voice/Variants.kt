package dev.nikita.voice

import org.json.JSONObject
import java.io.File

/**
 * Model and route choices for comparing variants in the test build. The settings screen sends them
 * with [update]; every translation, recording and spoken reply reads the current values.
 */
internal object Variants {
    const val BUILTIN_TRANSLATOR = "nllb-600m"
    const val BUILTIN_RUSSIAN_VOICE = "mms"
    const val BUILTIN_RUSSIAN_ASR = "mms"

    /** NLLB learned mostly from pairs with English: Shona to Russian via English scored chrF 62.5 against 57. */
    @Volatile var shonaToRussianViaEnglish = true
    @Volatile var russianToShonaViaEnglish = false
    @Volatile var translator = BUILTIN_TRANSLATOR
    @Volatile var russianVoice = BUILTIN_RUSSIAN_VOICE
    @Volatile var russianAsr = BUILTIN_RUSSIAN_ASR

    fun update(settings: JSONObject) {
        shonaToRussianViaEnglish = settings.optString("routeSnRu", "pivot") != "direct"
        russianToShonaViaEnglish = settings.optString("routeRuSn", "direct") == "pivot"
        translator = settings.optString("translator", BUILTIN_TRANSLATOR).ifBlank { BUILTIN_TRANSLATOR }
        russianVoice = settings.optString("ruVoice", BUILTIN_RUSSIAN_VOICE).ifBlank { BUILTIN_RUSSIAN_VOICE }
        russianAsr = settings.optString("ruAsr", BUILTIN_RUSSIAN_ASR).ifBlank { BUILTIN_RUSSIAN_ASR }
    }

    fun viaEnglish(src: String, dst: String): Boolean = when {
        src == "sna" && dst == "rus" -> shonaToRussianViaEnglish
        src == "rus" && dst == "sna" -> russianToShonaViaEnglish
        else -> false
    }

    /** One translator: the built-in NLLB 600M or a downloaded pack with the same file layout. */
    data class Translator(val id: String, val label: String, val directory: File)

    fun translators(models: File, downloads: ModelDownloads?): List<Translator> {
        val list = mutableListOf(Translator(BUILTIN_TRANSLATOR, "NLLB 600M", File(models, "nllb")))
        if (downloads != null) for (pack in downloads.ready("translation")) {
            list.add(Translator(pack.id, pack.title, downloads.directory(pack.id)))
        }
        return list
    }

    /** The selected translator, or the built-in one when the selected pack is not downloaded. */
    fun translator(models: File, downloads: ModelDownloads?): Translator {
        val all = translators(models, downloads)
        return all.find { it.id == translator } ?: all.first()
    }

    fun routeLabel(src: String, dst: String, viaEnglish: Boolean = viaEnglish(src, dst)): String =
        if (viaEnglish) "через английский" else "напрямую"
}
