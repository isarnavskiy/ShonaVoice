package dev.nikita.voice

import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * Optional online translation and audio transcription via the Gemini Interactions REST API
 * (`POST /v1/interactions`, model `gemini-helium`, `store: false`).
 *
 * Uses only Android's built-in [HttpURLConnection] and `org.json` — zero extra APK dependencies.
 * Never called unless the user explicitly enters an API key in Settings.
 */
internal object GeminiOnline {
    const val MODEL = "gemini-helium"
    private const val ENDPOINT = "https://generativelanguage.googleapis.com/v1/interactions"
    private const val MAX_AUDIO_BYTES = 14L * 1024L * 1024L

    data class Phrase(val offsetMs: Long, val lengthMs: Long, val source: String, val translation: String)

    private fun langName(code: String): String = when (code) {
        "rus", "ru" -> "Russian"
        "sna", "sn" -> "Shona (including Zimbabwean Shonglish with English code-switching)"
        else -> code
    }

    private fun glossaryNote(glossary: String): String {
        val clean = glossary.trim()
        return if (clean.isEmpty()) "" else "\nUser glossary (preserve exact names/replacements):\n$clean"
    }

    private fun mimeTypeFor(file: File): String = when (file.extension.lowercase()) {
        "wav" -> "audio/wav"
        "mp3" -> "audio/mp3"
        "ogg", "opus" -> "audio/ogg"
        "aac" -> "audio/aac"
        "flac" -> "audio/flac"
        else -> "audio/mp4"
    }

    fun translateText(apiKey: String, text: String, src: String, dst: String, glossary: String): String {
        val sys = "You are an expert ${langName(src)} to ${langName(dst)} translator. " +
            "The input may come from noisy speech recognition with missing punctuation, fused words, or phonetic Shonglish spellings. " +
            "Preserve all names, places, numbers, and meaning accurately. Output ONLY the natural ${langName(dst)} translation with no quotes, notes, or explanations." +
            glossaryNote(glossary)
        val body = JSONObject()
            .put("model", MODEL)
            .put("store", false)
            .put("system_instruction", sys)
            .put("input", JSONArray().put(JSONObject().put("type", "text").put("text", text)))
        val out = callInteractions(apiKey, body, timeoutMs = 35_000).trim()
        check(out.isNotEmpty()) { "Gemini вернул пустой перевод." }
        return out
    }

    fun enhanceAudio(
        apiKey: String,
        audioFile: File,
        draftSource: String,
        src: String,
        dst: String,
        glossary: String,
    ): Pair<String, String> {
        require(audioFile.isFile && audioFile.length() > 0L) { "Файл аудио не найден." }
        require(audioFile.length() <= MAX_AUDIO_BYTES) {
            "Аудиофайл слишком большой для онлайн-отправки (максимум 14 МБ)."
        }
        val b64 = Base64.encodeToString(audioFile.readBytes(), Base64.NO_WRAP)
        val prompt = buildString {
            append("Listen carefully to this ${langName(src)} audio clip. ")
            append("Transcribe accurately what was spoken (keeping proper names, places, numbers, and English code-switching) ")
            append("and translate it into natural ${langName(dst)}.")
            if (draftSource.isNotBlank()) {
                append("\nOffline draft (may contain ASR errors): ").append(draftSource)
            }
            append(glossaryNote(glossary))
        }
        val schema = JSONObject()
            .put("type", "object")
            .put("properties", JSONObject()
                .put("source", JSONObject().put("type", "string"))
                .put("translation", JSONObject().put("type", "string")))
            .put("required", JSONArray().put("source").put("translation"))
        val body = JSONObject()
            .put("model", MODEL)
            .put("store", false)
            .put("input", JSONArray()
                .put(JSONObject().put("type", "text").put("text", prompt))
                .put(JSONObject()
                    .put("type", "audio")
                    .put("data", b64)
                    .put("mime_type", mimeTypeFor(audioFile))))
            .put("response_format", JSONObject()
                .put("type", "text")
                .put("mime_type", "application/json")
                .put("schema", schema))
        val raw = stripCodeFence(callInteractions(apiKey, body, timeoutMs = 60_000))
        val parsed = JSONObject(raw)
        val source = parsed.optString("source").trim().ifEmpty { draftSource.trim() }
        val translation = parsed.optString("translation").trim()
        check(translation.isNotEmpty()) { "Gemini не смог разобрать речь в аудио." }
        return source to translation
    }

    fun transcribeRecording(
        apiKey: String,
        audioFile: File,
        durationMs: Long,
        src: String,
        dst: String,
        glossary: String,
    ): List<Phrase> {
        require(audioFile.isFile && audioFile.length() > 0L) { "Файл записи не найден." }
        require(audioFile.length() <= MAX_AUDIO_BYTES) {
            "Запись больше 14 МБ — для таких длинных файлов используйте оффлайн-перевод."
        }
        val b64 = Base64.encodeToString(audioFile.readBytes(), Base64.NO_WRAP)
        val prompt = buildString {
            append("Listen carefully to the entire ${langName(src)} audio recording from start to end without skipping any speech. ")
            append("Split it into natural sequential phrases (roughly 5-15 seconds each), provide accurate transcription in ${langName(src)} ")
            append("and natural, coherent translation in ${langName(dst)} keeping consistent speaker gender, names, places, and context across phrases.")
            append(glossaryNote(glossary))
        }
        val itemProps = JSONObject()
            .put("start_sec", JSONObject().put("type", "number"))
            .put("end_sec", JSONObject().put("type", "number"))
            .put("source", JSONObject().put("type", "string"))
            .put("translation", JSONObject().put("type", "string"))
        val schema = JSONObject()
            .put("type", "object")
            .put("properties", JSONObject()
                .put("phrases", JSONObject()
                    .put("type", "array")
                    .put("items", JSONObject()
                        .put("type", "object")
                        .put("properties", itemProps)
                        .put("required", JSONArray().put("source").put("translation")))))
            .put("required", JSONArray().put("phrases"))
        val body = JSONObject()
            .put("model", MODEL)
            .put("store", false)
            .put("input", JSONArray()
                .put(JSONObject().put("type", "text").put("text", prompt))
                .put(JSONObject()
                    .put("type", "audio")
                    .put("data", b64)
                    .put("mime_type", mimeTypeFor(audioFile))))
            .put("response_format", JSONObject()
                .put("type", "text")
                .put("mime_type", "application/json")
                .put("schema", schema))
        val raw = stripCodeFence(callInteractions(apiKey, body, timeoutMs = 120_000))
        val parsed = JSONObject(raw)
        val arr = parsed.optJSONArray("phrases") ?: JSONArray()
        val rawItems = mutableListOf<JSONObject>()
        for (i in 0 until arr.length()) {
            val item = arr.optJSONObject(i) ?: continue
            if (item.optString("source").isNotBlank() && item.optString("translation").isNotBlank()) {
                rawItems.add(item)
            }
        }
        check(rawItems.isNotEmpty()) { "Gemini не нашёл речи в этой записи." }
        val totalMs = durationMs.coerceAtLeast(1000L)
        val step = totalMs / rawItems.size.coerceAtLeast(1)
        return rawItems.mapIndexed { idx, item ->
            val startSec = item.optDouble("start_sec", Double.NaN)
            val endSec = item.optDouble("end_sec", Double.NaN)
            val offset = if (!startSec.isNaN() && startSec >= 0.0) {
                (startSec * 1000.0).toLong().coerceIn(0L, totalMs)
            } else {
                idx * step
            }
            val length = if (!endSec.isNaN() && endSec * 1000.0 > offset) {
                ((endSec * 1000.0).toLong() - offset).coerceAtMost(totalMs - offset).coerceAtLeast(500L)
            } else {
                step.coerceAtLeast(500L)
            }
            Phrase(offset, length, item.getString("source").trim(), item.getString("translation").trim())
        }
    }

    private fun stripCodeFence(text: String): String {
        val t = text.trim()
        if (!t.startsWith("```")) return t
        val firstNewline = t.indexOf('\n')
        val endFence = t.lastIndexOf("```")
        return if (firstNewline > 0 && endFence > firstNewline) t.substring(firstNewline + 1, endFence).trim() else t
    }

    private fun callInteractions(apiKey: String, body: JSONObject, timeoutMs: Int): String {
        val conn = URL(ENDPOINT).openConnection() as HttpURLConnection
        try {
            conn.requestMethod = "POST"
            conn.connectTimeout = 20_000
            conn.readTimeout = timeoutMs
            conn.doOutput = true
            conn.setRequestProperty("x-goog-api-key", apiKey.trim())
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            conn.setRequestProperty("User-Agent", "ShonaVoice")
            val payload = body.toString().toByteArray(Charsets.UTF_8)
            conn.outputStream.use { it.write(payload) }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else (conn.errorStream ?: conn.inputStream)
            val responseText = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                val apiMsg = runCatching {
                    val j = JSONObject(responseText)
                    j.optJSONObject("error")?.optString("message").orEmpty()
                }.getOrDefault("")
                val friendly = when (code) {
                    400, 401, 403 -> "Неверный API-ключ Gemini. Проверьте ключ в настройках."
                    429 -> "Превышен лимит запросов Gemini. Подождите минуту или используйте оффлайн-перевод."
                    in 500..599 -> "Сервер Gemini временно недоступен ($code)."
                    else -> if (apiMsg.isNotBlank()) "Ошибка Gemini ($code): ${apiMsg.take(140)}" else "Ошибка Gemini ($code)."
                }
                error(friendly)
            }
            return extractOutputText(JSONObject(responseText))
        } catch (e: java.net.UnknownHostException) {
            error("Нет подключения к интернету. Используйте оффлайн-перевод.")
        } catch (e: java.net.SocketTimeoutException) {
            error("Gemini не ответил вовремя. Попробуйте ещё раз или используйте оффлайн-перевод.")
        } finally {
            conn.disconnect()
        }
    }

    private fun extractOutputText(json: JSONObject): String {
        // Interactions API v1 steps schema: last consecutive model_output step(s) -> content[type=="text"].text
        val steps = json.optJSONArray("steps")
        if (steps != null && steps.length() > 0) {
            val collected = mutableListOf<String>()
            for (i in steps.length() - 1 downTo 0) {
                val step = steps.optJSONObject(i) ?: continue
                if (step.optString("type") != "model_output") {
                    if (collected.isNotEmpty()) break else continue
                }
                val content = step.optJSONArray("content") ?: continue
                val parts = mutableListOf<String>()
                for (j in 0 until content.length()) {
                    val block = content.optJSONObject(j) ?: continue
                    if (block.optString("type") == "text") {
                        block.optString("text").takeIf { it.isNotEmpty() }?.let(parts::add)
                    }
                }
                if (parts.isNotEmpty()) collected.add(0, parts.joinToString(""))
            }
            if (collected.isNotEmpty()) return collected.joinToString("")
        }
        // Defensive fallback for legacy outputs array if ever returned.
        val outputs = json.optJSONArray("outputs")
        if (outputs != null) {
            val parts = mutableListOf<String>()
            for (i in 0 until outputs.length()) {
                val item = outputs.optJSONObject(i) ?: continue
                if (item.optString("type") == "text" || item.has("text")) {
                    item.optString("text").takeIf { it.isNotEmpty() }?.let(parts::add)
                }
            }
            if (parts.isNotEmpty()) return parts.joinToString("")
        }
        error("Неожиданный ответ Gemini.")
    }
}
