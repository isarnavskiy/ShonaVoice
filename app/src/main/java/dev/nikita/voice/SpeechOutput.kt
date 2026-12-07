package dev.nikita.voice

import android.content.Context
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import java.io.File
import java.text.Normalizer
import java.util.concurrent.CancellationException
import java.util.concurrent.atomic.AtomicLong

/** The caller runs speak on its serial inference worker. stop/close may run on the UI thread. */
class SpeechOutput(@Suppress("UNUSED_PARAMETER") context: Context, private val modelRoot: File) {
    private val generation = AtomicLong()
    @Volatile private var closed = false
    private val runLock = Any()
    private var activeRun: OrtSession.RunOptions? = null

    /** Russian is spoken by Piper (SherpaModels); this engine reads Shona with EveryVoice. */
    fun speak(text: String, lang: String) {
        val token = generation.get()
        checkActive(token)
        require(text.isNotBlank()) { "Нет текста для озвучивания." }
        require(lang == "sna") { "Неизвестный язык озвучивания." }
        // NFKC first, so superscripts and full-width digits are spelled like ordinary numbers.
        val prepared = ShonaSpeechText.normalize(Normalizer.normalize(text, Normalizer.Form.NFKC))
        val directory = ShonaVoice.directory(modelRoot)
        check(ShonaVoice.available(modelRoot)) { "Повреждён встроенный голос шона. Переустановите приложение." }
        EveryVoiceShona.speak(prepared, directory, { checkActive(token) }, ::stopInference) {
            session, inputs, output -> infer(session, inputs, output, token)
        }
    }

    fun stop() {
        generation.incrementAndGet()
        stopInference()
    }

    private fun stopInference() {
        synchronized(runLock) {
            try {
                activeRun?.setTerminate(true)
            } catch (e: OrtException) {
                // The generation check still discards cancelled audio if a provider cannot interrupt a run.
                Log.w("ShonaVoice", "Could not interrupt ONNX speech inference", e)
            }
        }
    }

    fun close() {
        closed = true
        stop()
    }

    private fun checkActive(token: Long) {
        if (closed || generation.get() != token || Thread.currentThread().isInterrupted) {
            throw CancellationException("Озвучивание остановлено.")
        }
    }

    private fun infer(session: OrtSession, feed: Map<String, OnnxTensor>, output: String, token: Long): OrtSession.Result {
        OrtSession.RunOptions().use { run ->
            synchronized(runLock) {
                checkActive(token)
                activeRun = run
            }
            try {
                return session.run(feed, setOf(output), run)
            } finally {
                synchronized(runLock) { activeRun = null }
            }
        }
    }

    companion object {
        /** Load the Shona voice that will read the next translation if memory allows. */
        fun warm(modelRoot: File): Boolean =
            ShonaVoice.available(modelRoot) && EveryVoiceShona.warm(ShonaVoice.directory(modelRoot))
    }
}
