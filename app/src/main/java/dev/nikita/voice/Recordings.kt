package dev.nikita.voice

import android.content.Context
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors

/**
 * Saved voice recordings: every continuous talk and every voice phrase, kept in app storage so they
 * can be played again, downloaded or shared. A recording is written as WAV while the microphone
 * runs (its header is updated every few seconds, so a crash keeps what was recorded) and then
 * compressed to AAC (.m4a, about 15 MB per hour) on a background thread. If compression fails,
 * the WAV stays.
 *
 * Each recording has <id>.json with its time, direction, duration and file name.
 */
internal class Recordings(private val folder: File) {
    private val converter = Executors.newSingleThreadExecutor()
    private val created = System.currentTimeMillis()

    init {
        // Finish recordings interrupted by a crash or a killed process.
        converter.execute { runCatching { recover() } }
    }

    /** Streams PCM16 mono into a WAV file. Write from one thread. */
    inner class Writer(val id: String, val rate: Int, private val meta: JSONObject) {
        private val file = File(folder, "$id.wav")
        private val out = RandomAccessFile(file, "rw")
        private val buffer = ByteBuffer.allocate(64 * 1024).order(ByteOrder.LITTLE_ENDIAN)
        private var dataBytes = 0L
        private var lastHeader = 0L
        @Volatile private var closed = false

        init {
            out.setLength(0)
            out.write(wavHeader(rate, 0))
            meta.put("file", file.name).put("rate", rate)
            writeMeta(id, meta)
        }

        val millis: Long get() = dataBytes * 1000 / (2L * rate)

        fun write(samples: ShortArray, count: Int = samples.size) {
            if (closed) return
            try {
                for (i in 0 until count) {
                    if (buffer.remaining() < 2) drain()
                    buffer.putShort(samples[i])
                }
                if (dataBytes + buffer.position() - lastHeader >= 4L * rate * 2) {
                    drain()
                    patchHeader()
                    lastHeader = dataBytes
                }
            } catch (e: Exception) {
                // A full disk must not stop the translation: the recording just ends here.
                Log.w("ShonaVoice", "Recording stopped", e)
                close()
            }
        }

        private fun drain() {
            out.write(buffer.array(), 0, buffer.position())
            dataBytes += buffer.position()
            buffer.clear()
        }

        private fun patchHeader() {
            out.seek(0)
            out.write(wavHeader(rate, dataBytes))
            out.seek(out.length())
        }

        /** Closes the file, saves the duration and compresses the recording in the background. */
        fun finish(extra: JSONObject.() -> Unit = {}): String? {
            if (!closed) runCatching { drain() }
            close()
            if (dataBytes < rate / 2) { // Less than a quarter of a second: nothing worth keeping.
                delete(id)
                return null
            }
            meta.put("ms", millis).put("bytes", file.length())
            meta.extra()
            writeMeta(id, meta)
            converter.execute { compress(id) }
            return id
        }

        private fun close() {
            if (closed) return
            closed = true
            runCatching { patchHeader() }
            runCatching { out.close() }
        }
    }

    /** Starts a recording. [mode] is "live" or "voice"; [from] and [to] are "ru" or "sn". */
    fun begin(mode: String, from: String, to: String, rate: Int): Writer? = try {
        folder.mkdirs()
        val at = System.currentTimeMillis()
        val id = java.text.SimpleDateFormat("yyyyMMdd-HHmmss", java.util.Locale.ROOT).format(java.util.Date(at)) +
            "-" + (at % 1000).toString().padStart(3, '0')
        Writer(id, rate, JSONObject().put("id", id).put("at", at).put("mode", mode).put("from", from).put("to", to))
    } catch (e: Exception) {
        Log.w("ShonaVoice", "Recording not started", e)
        null
    }

    /** Saves a finished 16 kHz clip of a voice phrase. Returns its id. */
    fun saveClip(samples: FloatArray, from: String, to: String): String? {
        val writer = begin("voice", from, to, 16_000) ?: return null
        writer.write(ShortArray(samples.size) { (samples[it].coerceIn(-1f, 1f) * 32767f).toInt().toShort() })
        return writer.finish()
    }

    /**
     * Imports an external audio file (M4A, OGG/OPUS from WhatsApp, MP3, WAV, AAC, 3GP, FLAC) into app
     * storage as a standard mono recording so playback, phrase fixing, AI editing and translation all work.
     */
    fun importAudio(context: Context, uri: Uri, from: String, to: String, displayName: String?): String {
        folder.mkdirs()
        val temp = File(folder, "import-${System.currentTimeMillis()}.tmp")
        try {
            var copied = 0L
            val maxBytes = 150L * 1024L * 1024L
            val stream = checkNotNull(context.contentResolver.openInputStream(uri)) {
                "Не удалось открыть выбранный аудиофайл."
            }
            stream.use { input ->
                temp.outputStream().use { out ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        val n = input.read(buffer)
                        if (n < 0) break
                        copied += n
                        require(copied <= maxBytes) { "Аудиофайл слишком большой (больше 150 МБ)." }
                        out.write(buffer, 0, n)
                    }
                }
            }
            require(copied > 0L) { "Выбранный файл пуст." }
            val cleanName = displayName?.substringBeforeLast('.')?.trim()?.take(80)?.ifBlank { null }
            var writer: Writer? = null
            var samplesWritten = 0L
            try {
                decodeExternal(temp) { samples, count, rate ->
                    if (writer == null) {
                        writer = checkNotNull(begin("import", from, to, rate)) {
                            "Не удалось сохранить импортированную запись."
                        }
                    }
                    writer?.write(samples, count)
                    samplesWritten += count
                    true
                }
            } catch (e: Exception) {
                writer?.let { w -> runCatching { w.finish() }; delete(w.id) }
                Log.w("ShonaVoice", "External audio decode failed", e)
                throw IllegalStateException(
                    "Не удалось декодировать аудиофайл. Поддерживаются M4A, OGG/OPUS, MP3, WAV, AAC.",
                    e
                )
            }
            val finished = writer?.finish {
                if (!cleanName.isNullOrBlank()) put("name", cleanName)
            }
            check(finished != null && samplesWritten > 0L) {
                "Аудиофайл слишком короткий или не содержит звука."
            }
            return finished
        } finally {
            temp.delete()
        }
    }

    @Synchronized
    private fun writeMeta(id: String, meta: JSONObject) {
        val target = File(folder, "$id.json")
        val temp = File(folder, "$id.json.tmp")
        temp.writeText(meta.toString())
        if (!temp.renameTo(target)) { target.delete(); temp.renameTo(target) }
    }

    @Synchronized
    fun meta(id: String): JSONObject? {
        if (!valid(id)) return null
        val file = File(folder, "$id.json")
        return if (file.isFile) runCatching { JSONObject(file.readText()) }.getOrNull() else null
    }

    /** Saves a corrected direction, for a talk recorded with the wrong languages. */
    @Synchronized
    fun setDirection(id: String, from: String, to: String) {
        val meta = meta(id) ?: return
        meta.put("from", from).put("to", to)
        writeMeta(id, meta)
    }

    /** The audio file of a recording, or null. */
    fun file(id: String): File? {
        val name = meta(id)?.optString("file") ?: return null
        return File(folder, name).takeIf { it.isFile }
    }

    /** All recordings, newest first. */
    fun list(): JSONArray {
        val items = (folder.listFiles { f -> f.name.endsWith(".json") } ?: emptyArray())
            .mapNotNull { runCatching { JSONObject(it.readText()) }.getOrNull() }
            .filter { File(folder, it.optString("file")).isFile }
            .sortedByDescending { it.optLong("at") }
        return JSONArray().also { array -> items.forEach { array.put(it) } }
    }

    fun totalBytes(): Long = (folder.listFiles() ?: emptyArray()).sumOf { it.length() }

    @Synchronized
    fun delete(id: String) {
        if (!valid(id)) return
        for (ext in listOf(".wav", ".m4a", ".m4a.part", ".json", ".json.tmp")) File(folder, id + ext).delete()
    }

    @Synchronized
    fun deleteAll() {
        folder.listFiles()?.forEach { it.delete() }
    }

    private fun valid(id: String) = id.matches(Regex("[0-9A-Za-z-]{1,64}"))

    private fun recover() {
        for (wav in folder.listFiles { f -> f.name.endsWith(".wav") } ?: emptyArray()) {
            val id = wav.name.removeSuffix(".wav")
            val meta = meta(id) ?: continue
            // Recordings of this launch are still being written; failed compressions are not retried.
            if (meta.optLong("at") >= created || meta.optBoolean("keepWav")) continue
            val rate = meta.optInt("rate", 16_000)
            val data = (wav.length() - 44).coerceAtLeast(0)
            if (data < rate) { delete(id); continue }
            RandomAccessFile(wav, "rw").use { it.seek(0); it.write(wavHeader(rate, data)) }
            meta.put("ms", data * 1000 / (2L * rate)).put("bytes", wav.length())
            writeMeta(id, meta)
            compress(id)
        }
    }

    /** WAV to AAC in .m4a. Keeps the WAV if anything goes wrong. */
    private fun compress(id: String) {
        val meta = meta(id) ?: return
        val wav = File(folder, "$id.wav")
        if (!wav.isFile) return
        val part = File(folder, "$id.m4a.part")
        val m4a = File(folder, "$id.m4a")
        try {
            encodeAac(wav, part, meta.optInt("rate", 16_000))
            check(part.length() > 0 && part.renameTo(m4a))
            meta.put("file", m4a.name).put("bytes", m4a.length())
            writeMeta(id, meta)
            wav.delete()
        } catch (e: Exception) {
            Log.w("ShonaVoice", "Recording kept as WAV", e)
            part.delete()
            meta.put("keepWav", true)
            writeMeta(id, meta)
        }
    }

    companion object {
        /**
         * Reads a saved recording (WAV or AAC .m4a) as mono PCM16 in blocks, calling [block] with the
         * samples, their count and the sample rate. [block] returns false to stop early.
         */
        fun decode(file: File, block: (ShortArray, Int, Int) -> Boolean) =
            decodeFrom(file, 0) { samples, count, rate, _ -> block(samples, count, rate) }

        /** Decodes any external audio file to mono PCM16 using MediaExtractor, with PCM16 WAV fallback. */
        fun decodeExternal(file: File, block: (ShortArray, Int, Int) -> Boolean) {
            try {
                decodeWithExtractor(file, 0L) { samples, count, rate, _ -> block(samples, count, rate) }
                return
            } catch (first: Exception) {
                if (!isRiffWave(file)) throw first
            }
            decodePcmWav(file, block)
        }

        private fun isRiffWave(file: File): Boolean = runCatching {
            RandomAccessFile(file, "r").use { input ->
                if (input.length() < 44) return false
                val header = ByteArray(12)
                input.readFully(header)
                String(header, 0, 4) == "RIFF" && String(header, 8, 4) == "WAVE"
            }
        }.getOrDefault(false)

        private fun decodePcmWav(file: File, block: (ShortArray, Int, Int) -> Boolean) {
            RandomAccessFile(file, "r").use { input ->
                val riff = ByteArray(12)
                input.readFully(riff)
                require(String(riff, 0, 4) == "RIFF" && String(riff, 8, 4) == "WAVE") { "Неверный заголовок WAV." }
                var rate = 0
                var channels = 0
                var bits = 0
                var dataSize = 0L
                val chunkHead = ByteArray(8)
                while (input.filePointer + 8 <= input.length()) {
                    input.readFully(chunkHead)
                    val tag = String(chunkHead, 0, 4)
                    val size = ByteBuffer.wrap(chunkHead, 4, 4).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFFFFFFL
                    if (tag == "fmt " && size >= 16) {
                        val fmt = ByteArray(16)
                        input.readFully(fmt)
                        val bb = ByteBuffer.wrap(fmt).order(ByteOrder.LITTLE_ENDIAN)
                        val audioFormat = bb.short.toInt() and 0xFFFF
                        require(audioFormat == 1) { "Поддерживается только несжатый PCM WAV." }
                        channels = bb.short.toInt() and 0xFFFF
                        rate = bb.int
                        bb.int // byteRate
                        bb.short // blockAlign
                        bits = bb.short.toInt() and 0xFFFF
                        if (size > 16) input.seek(input.filePointer + (size - 16))
                    } else if (tag == "data") {
                        dataSize = size
                        break
                    } else {
                        input.seek(input.filePointer + size + (size and 1L))
                    }
                }
                require(rate in 8_000..192_000 && channels in 1..8 && bits == 16 && dataSize > 0) {
                    "Неподдерживаемый формат WAV."
                }
                val frameBytes = channels * 2
                val raw = ByteArray((64 * 1024 / frameBytes) * frameBytes)
                var mono = ShortArray(raw.size / frameBytes)
                var remaining = dataSize
                while (remaining > 0) {
                    val want = minOf(raw.size.toLong(), remaining).toInt()
                    val n = input.read(raw, 0, want)
                    if (n <= 0) break
                    val usable = (n / frameBytes) * frameBytes
                    val frames = usable / frameBytes
                    if (mono.size < frames) mono = ShortArray(frames)
                    val shorts = ByteBuffer.wrap(raw, 0, usable).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                    for (i in 0 until frames) {
                        var sum = 0
                        for (c in 0 until channels) sum += shorts.get(i * channels + c)
                        mono[i] = (sum / channels).toShort()
                    }
                    remaining -= n
                    if (frames > 0 && !block(mono, frames, rate)) break
                }
            }
        }

        /**
         * Like [decode], starting at about [fromMs] instead of reading everything before it. [block] also
         * gets the time of its first sample in microseconds.
         */
        fun decodeFrom(file: File, fromMs: Long, block: (ShortArray, Int, Int, Long) -> Boolean) {
            if (file.extension.lowercase() == "wav") {
                RandomAccessFile(file, "r").use { input ->
                    val header = ByteArray(44)
                    input.readFully(header)
                    val rate = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN).getInt(24)
                    var sample = (fromMs.coerceAtLeast(0) * rate / 1000).coerceAtMost((input.length() - 44) / 2)
                    input.seek(44 + sample * 2)
                    val bytes = ByteArray(64 * 1024)
                    val samples = ShortArray(bytes.size / 2)
                    while (true) {
                        val n = input.read(bytes) and 1.inv()
                        if (n <= 0) break
                        ByteBuffer.wrap(bytes, 0, n).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(samples, 0, n / 2)
                        if (!block(samples, n / 2, rate, sample * 1_000_000 / rate)) break
                        sample += n / 2
                    }
                }
                return
            }
            decodeWithExtractor(file, fromMs, block)
        }

        private fun decodeWithExtractor(file: File, fromMs: Long, block: (ShortArray, Int, Int, Long) -> Boolean) {
            val extractor = MediaExtractor()
            var codec: MediaCodec? = null
            try {
                extractor.setDataSource(file.path)
                val track = (0 until extractor.trackCount).first {
                    extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
                }
                extractor.selectTrack(track)
                // Every AAC frame is a sync frame, so this lands within a few milliseconds of [fromMs].
                if (fromMs > 0) extractor.seekTo(fromMs * 1000, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
                val format = extractor.getTrackFormat(track)
                var rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                var channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                val decoder = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
                codec = decoder
                decoder.configure(format, null, null, 0)
                decoder.start()
                val info = MediaCodec.BufferInfo()
                var inputDone = false
                var mono = ShortArray(0)
                while (true) {
                    if (!inputDone) {
                        val index = decoder.dequeueInputBuffer(10_000)
                        if (index >= 0) {
                            val buffer = decoder.getInputBuffer(index)!!
                            val n = extractor.readSampleData(buffer, 0)
                            if (n < 0) {
                                decoder.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                decoder.queueInputBuffer(index, 0, n, extractor.sampleTime, 0)
                                extractor.advance()
                            }
                        }
                    }
                    val out = decoder.dequeueOutputBuffer(info, 10_000)
                    if (out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        rate = decoder.outputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        channels = decoder.outputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                    } else if (out >= 0) {
                        val data = decoder.getOutputBuffer(out)!!
                        data.position(info.offset)
                        data.limit(info.offset + info.size)
                        val pcm = data.order(ByteOrder.nativeOrder()).asShortBuffer()
                        val frames = pcm.remaining() / channels.coerceAtLeast(1)
                        if (mono.size < frames) mono = ShortArray(frames)
                        for (i in 0 until frames) {
                            var sum = 0
                            for (c in 0 until channels) sum += pcm.get(i * channels + c)
                            mono[i] = (sum / channels).toShort()
                        }
                        decoder.releaseOutputBuffer(out, false)
                        if (frames > 0 && !block(mono, frames, rate, info.presentationTimeUs)) break
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                    }
                }
            } finally {
                runCatching { codec?.stop() }
                runCatching { codec?.release() }
                extractor.release()
            }
        }

        fun wavHeader(rate: Int, dataBytes: Long): ByteArray {
            val size = dataBytes.coerceAtMost(0xFFFFFFFFL - 36)
            val b = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            b.put("RIFF".toByteArray()).putInt((36 + size).toInt()).put("WAVE".toByteArray())
            b.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1).putInt(rate).putInt(rate * 2)
            b.putShort(2).putShort(16).put("data".toByteArray()).putInt(size.toInt())
            return b.array()
        }

        /** Mono PCM16 WAV (44-byte header) to AAC-LC in an MPEG-4 container. */
        fun encodeAac(wav: File, target: File, rate: Int) {
            val format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, rate, 1).apply {
                setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                setInteger(MediaFormat.KEY_BIT_RATE, if (rate <= 16_000) 32_000 else 48_000)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16 * 1024)
            }
            val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
            var muxer: MediaMuxer? = null
            var muxing = false
            try {
                codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                codec.start()
                muxer = MediaMuxer(target.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                var track = -1
                val info = MediaCodec.BufferInfo()
                RandomAccessFile(wav, "r").use { input ->
                    input.seek(44)
                    val total = input.length() - 44
                    var read = 0L
                    var inputDone = false
                    var outputDone = false
                    val chunk = ByteArray(8 * 1024)
                    while (!outputDone) {
                        if (!inputDone) {
                            val index = codec.dequeueInputBuffer(10_000)
                            if (index >= 0) {
                                val buffer = codec.getInputBuffer(index)!!
                                buffer.clear()
                                val want = minOf(chunk.size.toLong(), buffer.remaining().toLong(), total - read).toInt() and 1.inv()
                                val n = if (want > 0) input.read(chunk, 0, want) else -1
                                val time = read / 2 * 1_000_000L / rate
                                if (n <= 0) {
                                    codec.queueInputBuffer(index, 0, 0, time, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                    inputDone = true
                                } else {
                                    buffer.put(chunk, 0, n)
                                    codec.queueInputBuffer(index, 0, n, time, 0)
                                    read += n
                                }
                            }
                        }
                        val out = codec.dequeueOutputBuffer(info, 10_000)
                        when {
                            out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                                track = muxer.addTrack(codec.outputFormat)
                                muxer.start()
                                muxing = true
                            }
                            out >= 0 -> {
                                val data = codec.getOutputBuffer(out)!!
                                val config = info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                                if (!config && info.size > 0 && muxing) {
                                    data.position(info.offset)
                                    data.limit(info.offset + info.size)
                                    muxer.writeSampleData(track, data, info)
                                }
                                codec.releaseOutputBuffer(out, false)
                                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                            }
                        }
                    }
                }
                check(muxing) { "Кодировщик не выдал звук." }
            } finally {
                runCatching { codec.stop() }
                runCatching { codec.release() }
                if (muxing) runCatching { muxer?.stop() }
                runCatching { muxer?.release() }
            }
        }
    }
}
