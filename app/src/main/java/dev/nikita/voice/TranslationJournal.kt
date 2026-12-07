package dev.nikita.voice

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Every translated phrase with its time, direction and source (typed, voice or continuous),
 * one JSON object per line in app storage. It survives updates and is cleared on uninstall.
 */
internal class TranslationJournal(private val file: File) {
    @Synchronized
    fun add(at: Long, from: String, to: String, source: String, translation: String, mode: String, variant: String = "",
            recording: String = "", offsetMs: Long = -1, lengthMs: Long = -1) {
        if (source.isBlank() || translation.isBlank()) return
        val entry = JSONObject().put("at", at).put("from", from).put("to", to)
            .put("source", source.take(4000)).put("translation", translation.take(8000)).put("mode", mode)
        // Which model and route produced the translation, when comparing variants.
        if (variant.isNotBlank()) entry.put("variant", variant.take(200))
        // Where the phrase is in a saved recording, so it can be played again.
        if (recording.isNotBlank()) {
            entry.put("recording", recording.take(64))
            if (offsetMs >= 0) entry.put("offsetMs", offsetMs)
            if (lengthMs > 0) entry.put("lengthMs", lengthMs)
        }
        file.parentFile?.mkdirs()
        file.appendText(entry.toString() + "\n")
    }

    /** An entry made by the page: {from, to, source, translation, mode, variant?, recording?}. */
    fun addJson(json: String) {
        val e = JSONObject(json)
        add(System.currentTimeMillis(), e.optString("from"), e.optString("to"), e.optString("source"),
            e.optString("translation"), e.optString("mode", "text"), e.optString("variant"), e.optString("recording"))
    }

    /**
     * The user picked another variant: the newest entry with the same direction and source gets
     * {translation} instead. {from, to, source, translation, variant?}.
     */
    @Synchronized
    fun choose(choice: JSONObject) {
        if (!file.isFile) return
        val lines = file.readLines().toMutableList()
        for (i in lines.indices.reversed()) {
            val entry = runCatching { JSONObject(lines[i]) }.getOrNull() ?: continue
            if (entry.optString("source") != choice.optString("source") || entry.optString("from") != choice.optString("from") ||
                entry.optString("to") != choice.optString("to")) continue
            entry.put("translation", choice.optString("translation").take(8000))
            choice.optString("variant").takeIf { it.isNotBlank() }?.let { entry.put("variant", it.take(200)) }
            lines[i] = entry.toString()
            val temp = File(file.path + ".tmp")
            temp.writeText(lines.joinToString("") { it + "\n" })
            if (!temp.renameTo(file)) { file.delete(); temp.renameTo(file) }
            return
        }
    }

    /**
     * The user kept another reading or translation of a phrase from a recording: the entry of
     * {recording} at {offsetMs} (or the voice phrase without one) that still has {oldSource} gets
     * {source}, {translation} and {variant}. {from, to, recording, offsetMs?, oldSource, source, translation, variant?}.
     */
    @Synchronized
    fun replacePhrase(choice: JSONObject) {
        if (!file.isFile) return
        val recording = choice.optString("recording")
        if (recording.isBlank() || choice.optString("source").isBlank() || choice.optString("translation").isBlank()) return
        val lines = file.readLines().toMutableList()
        val offset = if (choice.has("offsetMs")) choice.optLong("offsetMs", -1) else -1
        fun matches(entry: JSONObject, strict: Boolean): Boolean {
            if (entry.optString("recording") != recording) return false
            if (offset >= 0 && entry.optLong("offsetMs", -1) != offset) return false
            return !strict || entry.optString("source") == choice.optString("oldSource")
        }
        for (strict in listOf(true, false)) {
            for (i in lines.indices.reversed()) {
                val entry = runCatching { JSONObject(lines[i]) }.getOrNull() ?: continue
                if (!matches(entry, strict)) continue
                entry.put("source", choice.optString("source").take(4000))
                    .put("translation", choice.optString("translation").take(8000))
                choice.optString("variant").takeIf { it.isNotBlank() }?.let { entry.put("variant", it.take(200)) }
                lines[i] = entry.toString()
                val temp = File(file.path + ".tmp")
                temp.writeText(lines.joinToString("") { it + "\n" })
                if (!temp.renameTo(file)) { file.delete(); temp.renameTo(file) }
                return
            }
        }
    }

    /** Newest first. */
    @Synchronized
    fun read(limit: Int = 5000): JSONArray {
        val result = JSONArray()
        if (!file.isFile) return result
        val lines = file.readLines()
        for (line in lines.asReversed()) {
            if (result.length() >= limit) break
            if (line.isBlank()) continue
            runCatching { result.put(JSONObject(line)) }
        }
        return result
    }

    /** Replaces every entry of [recording] with [entries] (JSON objects in the format of [add]). */
    @Synchronized
    fun replaceRecording(recording: String, entries: List<JSONObject>) {
        val kept = if (file.isFile) file.readLines().filter { line ->
            line.isNotBlank() && runCatching { JSONObject(line).optString("recording") != recording }.getOrDefault(true)
        } else emptyList()
        val all = (kept.map { runCatching { JSONObject(it) }.getOrNull() }.filterNotNull() + entries).sortedBy { it.optLong("at") }
        val temp = File(file.path + ".tmp")
        file.parentFile?.mkdirs()
        temp.writeText(all.joinToString("") { it.toString() + "\n" })
        if (!temp.renameTo(file)) { file.delete(); temp.renameTo(file) }
    }

    @Synchronized
    fun clear() {
        file.delete()
    }

    /** Plain text, oldest first, for reading in any editor. */
    fun exportText(): String {
        val entries = read(Int.MAX_VALUE)
        val time = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.ROOT)
        val out = StringBuilder("Журнал переводов Shona Voice\nЗаписей: ${entries.length()}\n\n")
        for (i in entries.length() - 1 downTo 0) {
            val e = entries.getJSONObject(i)
            out.append(time.format(Date(e.optLong("at")))).append(" · ")
                .append(language(e.optString("from"))).append(" → ").append(language(e.optString("to")))
                .append(" · ").append(mode(e.optString("mode")))
                .append(e.optString("variant").takeIf { it.isNotBlank() }?.let { " · $it" } ?: "").append('\n')
                .append(e.optString("source")).append('\n')
                .append(e.optString("translation")).append("\n\n")
        }
        return out.toString()
    }

    companion object {
        fun language(code: String) = when (code) {
            "ru", "rus" -> "русский"
            "sn", "sna" -> "шона"
            else -> code
        }

        fun mode(code: String) = when (code) {
            "voice" -> "голос"
            "live" -> "непрерывный перевод"
            else -> "текст"
        }
    }
}
