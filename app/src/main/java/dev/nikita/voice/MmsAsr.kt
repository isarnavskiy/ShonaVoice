package dev.nikita.voice

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/** One fixed language adapter per graph. Both graphs reference one INT8 weight file. */
class MmsAsr(private val modelRoot: File) {
    private val folder = File(modelRoot, "asr")

    private data class ActiveGraph(val file: File, val isV2: Boolean)

    private fun graph(lang: String) = File(folder, "$lang.onnx")

    /**
     * Resolves the active ONNX graph for [lang]. For Shona, when the fine-tuned 15 MB v2 adapter pack
     * is downloaded and SHA-256 verified by ModelDownloads (extra/mms-sna-v2/sna-v2.onnx), syncs it once
     * into models/asr/sna-v2.onnx right next to the shared 1 GB model.int8.onnx_data (no symlinks).
     */
    private fun activeGraph(lang: String): ActiveGraph {
        val builtIn = graph(lang)
        if (lang != "sna") return ActiveGraph(builtIn, false)
        val extraDir = modelRoot.parentFile?.let { File(it, "extra/mms-sna-v2") } ?: return ActiveGraph(builtIn, false)
        val src = File(extraDir, "sna-v2.onnx")
        val srcStamp = File(src.path + ".ok")
        if (!src.isFile || !srcStamp.isFile || src.length() <= 0L) return ActiveGraph(builtIn, false)
        val stampText = runCatching { srcStamp.readText().trim() }.getOrDefault("")
        if (stampText.isEmpty()) return ActiveGraph(builtIn, false)
        val dst = File(folder, "sna-v2.onnx")
        val dstStamp = File(dst.path + ".ok")
        synchronized(v2SyncLock) {
            val currentStamp = runCatching { dstStamp.readText().trim() }.getOrDefault("")
            if (!dst.isFile || dst.length() != src.length() || currentStamp != stampText) {
                val tmp = File(folder, "sna-v2.onnx.tmp")
                val copied = runCatching {
                    folder.mkdirs()
                    src.inputStream().buffered(256 * 1024).use { input ->
                        tmp.outputStream().buffered(256 * 1024).use { output -> input.copyTo(output, 256 * 1024) }
                    }
                    if (dst.exists() && !dst.delete()) return@runCatching false
                    if (!tmp.renameTo(dst)) return@runCatching false
                    val stampTmp = File(folder, "sna-v2.onnx.ok.tmp")
                    stampTmp.writeText(stampText)
                    if (dstStamp.exists()) dstStamp.delete()
                    stampTmp.renameTo(dstStamp)
                    true
                }.getOrDefault(false)
                if (!copied) tmp.delete()
            }
        }
        return if (dst.isFile && dst.length() == src.length()) ActiveGraph(dst, true) else ActiveGraph(builtIn, false)
    }

    // The shared INT8 weights are loaded by each language graph, so each counts in full.
    private fun bytes(graphFile: File) = ModelCache.weightBytes(graphFile, File(folder, "model.int8.onnx_data"))

    private fun configure(options: OrtSession.SessionOptions) {
        options.setIntraOpNumThreads(ModelCache.threads())
        options.setMemoryPatternOptimization(false)
        options.setCPUArenaAllocator(false)
    }

    /** Load the recognizer for [lang] ahead of the next recording if memory allows. */
    fun warm(lang: String): Boolean {
        val active = activeGraph(lang)
        return ModelCache.warm(active.file, bytes(active.file), ::configure)
    }

    /** Whether the recognizer for [lang] is installed: the Russian graph is not part of every model pack. */
    fun has(lang: String) = graph(lang).isFile && File(folder, "$lang.tokens.json").isFile

    fun transcribe(lang: String, recording: () -> FloatArray): String {
        val active = activeGraph(lang)
        val result = logits(lang, active, recording) ?: return ""
        return CtcDecoder.decode(FloatBuffer.wrap(result.scores), result.frames, result.metadata, lang, weight(lang, active.isV2))
    }

    /**
     * Different readings of one phrase from a single pass of the model: the usual one first, then the
     * decoder with a weaker and a stronger Shona letter model, then other paths of the search that
     * differ in at least two letters. At most [limit].
     */
    fun alternatives(lang: String, audio16k: FloatArray, limit: Int = 4): List<String> {
        val active = activeGraph(lang)
        val result = logits(lang, active) { audio16k } ?: return emptyList()
        val weights = if (lang == "sna") {
            if (active.isV2) listOf(0.15, 0.0, 0.35) else listOf(0.4, 0.0, 0.8)
        } else listOf(0.0)
        val decoded = weights.map { CtcDecoder.decodeAll(FloatBuffer.wrap(result.scores), result.frames, result.metadata, lang, it) }
        val readings = LinkedHashMap<String, String>()
        fun words(text: String) = text.lowercase().split(' ').filter { it.isNotEmpty() }
        for (list in decoded) list.firstOrNull()?.takeIf { it.isNotBlank() }?.let { readings.putIfAbsent(words(it).joinToString(" "), it) }
        // Paths that differ in a single letter mostly look the same to the reader; keep those that differ more.
        for (candidate in decoded.first().drop(1)) {
            if (readings.size >= limit) break
            val joined = words(candidate).joinToString(" ")
            if (joined.isEmpty() || readings.keys.any { distance(it, joined) < 2 }) continue
            readings[joined] = candidate
        }
        return readings.values.take(limit)
    }

    /** Edit distance in letters. */
    private fun distance(a: String, b: String): Int {
        var previous = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            val current = IntArray(b.length + 1)
            current[0] = i
            for (j in 1..b.length) {
                current[j] = minOf(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1)
            }
            previous = current
        }
        return previous[b.length]
    }

    private fun weight(lang: String, isV2: Boolean) = if (lang == "sna") (if (isV2) 0.15 else 0.4) else 0.0

    private class Logits(val scores: FloatArray, val frames: Int, val metadata: JSONObject)

    private fun logits(lang: String, active: ActiveGraph, recording: () -> FloatArray): Logits? {
        require(lang == "rus" || lang == "sna") { "Неизвестный язык распознавания" }
        val metadata = JSONObject(File(folder, "$lang.tokens.json").readText())
        val tokenCount = metadata.getJSONArray("tokens").length()
        val frameCount: Int
        val scores: FloatArray
        val env = OrtEnvironment.getEnvironment()
        ModelCache.use(active.file, bytes(active.file), ::configure) { session ->
            // Strip low-frequency engine/wind rumble (<100 Hz) before trimming silence and running MMS.
            val audio16k = SpeechTrim.trim(SpeechTrim.highPass100Hz(recording()))
            if (audio16k.size < RECEPTIVE_FIELD || audio16k.all { it == 0f }) return null
            frameCount = 1 + (audio16k.size - RECEPTIVE_FIELD) / STRIDE
            scores = FloatArray(frameCount * tokenCount)
            val coreSize = if (audio16k.size <= SINGLE_WINDOW_SAMPLES) frameCount else CORE_FRAMES
            for (coreStart in 0 until frameCount step coreSize) {
                if (Thread.currentThread().isInterrupted) throw InterruptedException()
                val coreEnd = minOf(frameCount, coreStart + coreSize)
                val windowStart = maxOf(0, coreStart - CONTEXT_FRAMES)
                val windowEnd = minOf(frameCount, coreEnd + CONTEXT_FRAMES)
                val sampleStart = windowStart * STRIDE
                val sampleEnd = if (windowEnd == frameCount) audio16k.size else (windowEnd - 1) * STRIDE + RECEPTIVE_FIELD
                val sampleCount = sampleEnd - sampleStart
                val audio = FloatBuffer.wrap(audio16k, sampleStart, sampleCount).slice()
                val size = sampleCount.toLong()
                OnnxTensor.createTensor(env, audio, longArrayOf(1, size)).use { signal ->
                    OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(size)), longArrayOf(1)).use { length ->
                        session.run(mapOf("input_values" to signal, "input_lengths" to length)).use { output ->
                            val logits = output[0] as OnnxTensor
                            val shape = logits.info.shape
                            require(shape.size == 3 && shape[0] == 1L &&
                                shape[1] == (windowEnd - windowStart).toLong() && shape[2] == tokenCount.toLong()) {
                                "Размер выхода модели распознавания не соответствует аудиозаписи или словарю."
                            }
                            val frames = logits.floatBuffer
                            frames.position((coreStart - windowStart) * tokenCount)
                            frames.get(scores, coreStart * tokenCount, (coreEnd - coreStart) * tokenCount)
                        }
                    }
                }
            }
        }
        // CTC runs once across the complete sequence so a word spanning two windows is decoded once.
        return Logits(scores, frameCount, metadata)
    }

    private companion object {
        private val v2SyncLock = Any()
        // Seven valid convolutions in MMS produce 400-sample receptive fields at a 320-sample stride (16 kHz).
        const val RECEPTIVE_FIELD = 400
        const val STRIDE = 320
        const val SINGLE_WINDOW_SAMPLES = 12 * 16_000
        const val CORE_FRAMES = 500
        const val CONTEXT_FRAMES = 48
    }
}
