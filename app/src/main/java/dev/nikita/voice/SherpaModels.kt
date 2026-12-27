package dev.nikita.voice

import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineNemoEncDecCtcModelConfig
import com.k2fsa.sherpa.onnx.OfflineOmnilingualAsrCtcModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import com.k2fsa.sherpa.onnx.SpokenLanguageIdentification
import com.k2fsa.sherpa.onnx.SpokenLanguageIdentificationConfig
import com.k2fsa.sherpa.onnx.SpokenLanguageIdentificationWhisperConfig
import java.io.File

/**
 * Downloaded models that run through sherpa-onnx: Piper voices for Russian, which need espeak-ng
 * phonemes, GigaAM recognition of Russian speech, and Meta OmniASR 1B v2 recognition of Shona speech.
 * sherpa-onnx links its own ONNX Runtime statically, so it does not interfere with the runtime of
 * the built-in models.
 *
 * Called only on the serial inference worker. One voice and one recognizer stay loaded.
 */
internal object SherpaModels {
    private var voice: Pair<String, OfflineTts>? = null
    private var recognizer: Pair<String, OfflineRecognizer>? = null

    @Synchronized
    private fun tts(model: File, espeak: File): OfflineTts {
        voice?.takeIf { it.first == model.path }?.let { return it.second }
        voice?.second?.release()
        voice = null
        check(model.isFile && File(model.parentFile, "tokens.txt").isFile && espeak.isDirectory) {
            "Голос Piper скачан не полностью. Откройте настройки и нажмите «Скачать модели»."
        }
        val config = OfflineTtsConfig(
            model = OfflineTtsModelConfig(
                vits = OfflineTtsVitsModelConfig(
                    model = model.path,
                    tokens = File(model.parentFile, "tokens.txt").path,
                    dataDir = espeak.path,
                ),
                numThreads = ModelCache.threads(),
            ),
            maxNumSentences = 1,
        )
        return OfflineTts(config = config).also { voice = model.path to it }
    }

    /** Speaks [text] sentence by sentence; the next sentence is synthesized while the current one plays. */
    fun speakPiper(text: String, model: File, espeak: File, active: () -> Unit) {
        val engine = tts(model, espeak)
        val sentences = sentences(text)
        require(sentences.isNotEmpty()) { "Нет текста для озвучивания." }
        ShonaPlayback.play(engine.sampleRate(), active, {}) { emit ->
            for (sentence in sentences) {
                active()
                val audio = engine.generate(sentence, 0, 1.0f)
                if (audio.samples.isEmpty()) continue
                emit(ShortArray(audio.samples.size) { (audio.samples[it].coerceIn(-1f, 1f) * 32767f).toInt().toShort() })
            }
        }
    }

    fun warmPiper(model: File, espeak: File): Boolean = runCatching { tts(model, espeak); true }.getOrDefault(false)

    @Synchronized
    private fun asr(model: File): OfflineRecognizer {
        recognizer?.takeIf { it.first == model.path }?.let { return it.second }
        recognizer?.second?.release()
        recognizer = null
        val tokens = File(model.parentFile, "tokens.txt")
        check(model.isFile && tokens.isFile) { "GigaAM скачан не полностью. Откройте настройки и нажмите «Скачать модели»." }
        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = 16000, featureDim = 64),
            modelConfig = OfflineModelConfig(
                nemo = OfflineNemoEncDecCtcModelConfig(model = model.path),
                tokens = tokens.path,
                numThreads = ModelCache.threads(),
            ),
        )
        return OfflineRecognizer(config = config).also { recognizer = model.path to it }
    }

    /** Recognize 16 kHz mono audio with GigaAM. Long recordings are cut at quiet points, about 20 s each. */
    fun transcribeGigaAm(model: File, audio16k: FloatArray): String {
        val engine = asr(model)
        val trimmed = SpeechTrim.trim(audio16k)
        if (trimmed.size < 1600) return ""
        val parts = mutableListOf<String>()
        for (range in pieces(trimmed)) {
            if (Thread.currentThread().isInterrupted) throw InterruptedException()
            val stream = engine.createStream()
            try {
                stream.acceptWaveform(trimmed.copyOfRange(range.first, range.last + 1), 16000)
                engine.decode(stream)
                engine.getResult(stream).text.trim().takeIf { it.isNotEmpty() }?.let(parts::add)
            } finally {
                stream.release()
            }
        }
        return parts.joinToString(" ")
    }

    fun warmGigaAm(model: File): Boolean = runCatching { asr(model); true }.getOrDefault(false)

    @Synchronized
    private fun omniAsr(model: File): OfflineRecognizer {
        val key = "omni:" + model.path
        recognizer?.takeIf { it.first == key }?.let { return it.second }
        recognizer?.second?.release()
        recognizer = null
        // Evict built-in MMS-1B (~1 GB) before loading OmniASR (~1 GB) so both never coexist in RAM.
        ModelCache.evict { it.contains("/asr/") }
        val tokens = File(model.parentFile, "tokens.txt")
        check(model.isFile && tokens.isFile) { "OmniASR скачан не полностью. Откройте настройки и нажмите «Скачать модели»." }
        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = 16000, featureDim = 80),
            modelConfig = OfflineModelConfig(
                omnilingual = OfflineOmnilingualAsrCtcModelConfig(model = model.path),
                tokens = tokens.path,
                numThreads = ModelCache.threads(),
            ),
        )
        return OfflineRecognizer(config = config).also { recognizer = key to it }
    }

    /**
     * Recognize 16 kHz mono Shona speech with Meta OmniASR 1B v2 (INT8 CTC).
     * When [applyHighPass] is null (default), applies the 100 Hz high-pass filter adaptively only if
     * noticeable low-frequency rumble is detected ([SpeechTrim.shouldHighPass]).
     */
    fun transcribeOmnilingual(model: File, audio16k: FloatArray, applyHighPass: Boolean? = null): String {
        val engine = omniAsr(model)
        val useHp = applyHighPass ?: SpeechTrim.shouldHighPass(audio16k)
        val cleaned = if (useHp) SpeechTrim.highPass100Hz(audio16k) else audio16k
        val trimmed = SpeechTrim.trim(cleaned)
        if (trimmed.size < 1600) return ""
        val parts = mutableListOf<String>()
        for (range in pieces(trimmed)) {
            if (Thread.currentThread().isInterrupted) throw InterruptedException()
            val stream = engine.createStream()
            try {
                stream.acceptWaveform(trimmed.copyOfRange(range.first, range.last + 1), 16000)
                engine.decode(stream)
                engine.getResult(stream).text.trim().takeIf { it.isNotEmpty() }?.let(parts::add)
            } finally {
                stream.release()
            }
        }
        return parts.joinToString(" ")
    }

    fun warmOmnilingual(model: File): Boolean = runCatching { omniAsr(model); true }.getOrDefault(false)

    /** Release the loaded sherpa-onnx recognizer (e.g. before invoking MMS fallback in rehear). */
    @Synchronized
    fun releaseRecognizer() {
        recognizer?.second?.release()
        recognizer = null
    }

    private var identifier: Pair<String, SpokenLanguageIdentification>? = null

    /**
     * The language Whisper tiny hears in 16 kHz audio (a Whisper code such as "ru" or "sw"), using
     * at most the first 12 seconds. Whisper knows Russian very well and Shona poorly, so the answer
     * is only used as Russian or not Russian (see [isRussian]).
     */
    @Synchronized
    fun spokenLanguage(folder: File, audio16k: FloatArray): String {
        val encoder = File(folder, "tiny-encoder.int8.onnx")
        val engine = identifier?.takeIf { it.first == folder.path }?.second ?: run {
            identifier?.second?.release()
            identifier = null
            val config = SpokenLanguageIdentificationConfig(
                whisper = SpokenLanguageIdentificationWhisperConfig(
                    encoder = encoder.path, decoder = File(folder, "tiny-decoder.int8.onnx").path),
                numThreads = 2,
            )
            SpokenLanguageIdentification(config = config).also { identifier = folder.path to it }
        }
        val audio = SpeechTrim.trim(audio16k).let { if (it.size > 12 * 16000) it.copyOf(12 * 16000) else it }
        if (audio.size < 16000) return ""
        val stream = engine.createStream()
        try {
            stream.acceptWaveform(audio, 16000)
            return engine.compute(stream)
        } finally {
            stream.release()
        }
    }

    /** Russian, or a close relative Whisper confuses it with on short or noisy phrases. */
    fun isRussian(code: String) = code in setOf("ru", "uk", "be", "bg", "sr", "mk")

    /** Release Whisper tiny once it is not needed for a while: it takes about 100 MB. */
    @Synchronized
    fun releaseLanguage() {
        identifier?.second?.release()
        identifier = null
    }

    /** Release native models, for example when Android reports low memory. */
    @Synchronized
    fun clear() {
        voice?.second?.release()
        voice = null
        recognizer?.second?.release()
        recognizer = null
        identifier?.second?.release()
        identifier = null
    }

    private fun pieces(audio: FloatArray): List<IntRange> {
        val limit = 20 * 16000
        if (audio.size <= limit) return listOf(audio.indices)
        val result = mutableListOf<IntRange>()
        var start = 0
        while (audio.size - start > limit) {
            // Cut at the quietest 50 ms window in the last 5 seconds of the piece.
            val window = 800
            var best = start + limit
            var bestEnergy = Double.MAX_VALUE
            var at = start + limit - 5 * 16000
            while (at + window <= start + limit) {
                var energy = 0.0
                for (i in at until at + window) energy += audio[i] * audio[i]
                if (energy < bestEnergy) { bestEnergy = energy; best = at + window / 2 }
                at += window / 2
            }
            result.add(start until best)
            start = best
        }
        result.add(start until audio.size)
        return result
    }

    private fun sentences(text: String): List<String> {
        val result = mutableListOf<String>()
        for (line in text.lines()) {
            var rest = line.trim()
            while (rest.isNotEmpty()) {
                val end = Regex("""[.!?…]+[»”"')\]]*(\s|$)""").find(rest)?.range?.last?.plus(1) ?: rest.length
                var sentence = rest.substring(0, end).trim()
                rest = rest.substring(end).trim()
                // Very long sentences delay the first sound; split them at commas.
                while (sentence.length > 220) {
                    val cut = sentence.lastIndexOf(',', 200).takeIf { it > 40 } ?: sentence.lastIndexOf(' ', 200).takeIf { it > 40 } ?: 200
                    result.add(sentence.substring(0, cut + 1).trim())
                    sentence = sentence.substring(cut + 1).trim()
                }
                if (sentence.any { it.isLetterOrDigit() }) result.add(sentence)
            }
        }
        return result
    }
}
