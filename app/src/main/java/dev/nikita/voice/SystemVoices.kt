package dev.nikita.voice

import android.content.Context
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * Russian voices of the phone's speech engine (for example Google's), offered next to the built-in
 * and downloaded voices for comparison. Only voices that work without a network connection.
 */
internal class SystemVoices(context: Context, onReady: () -> Unit) {
    private val ready = CompletableFuture<Boolean>()
    private val engine = TextToSpeech(context.applicationContext) { status ->
        ready.complete(status == TextToSpeech.SUCCESS)
        onReady()
    }
    private val pending = AtomicReference<Pair<String, CountDownLatch>?>(null)
    @Volatile private var failed = false

    init {
        engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {}
            override fun onDone(utteranceId: String?) = finish(utteranceId, false)
            @Deprecated("Deprecated in Android")
            override fun onError(utteranceId: String?) = finish(utteranceId, true)
            override fun onError(utteranceId: String?, errorCode: Int) = finish(utteranceId, true)
            override fun onStop(utteranceId: String?, interrupted: Boolean) = finish(utteranceId, false)
        })
    }

    private fun finish(id: String?, error: Boolean) {
        val current = pending.get() ?: return
        if (current.first != id) return
        if (error) failed = true
        current.second.countDown()
    }

    /** Russian voices installed on the phone, as id ("system:<name>") to a readable label. Empty until the engine starts. */
    fun russian(): List<Pair<String, String>> {
        if (ready.getNow(false) != true) return emptyList()
        val voices: Set<Voice> = runCatching { engine.voices }.getOrNull() ?: return emptyList()
        return voices.filter {
            it.locale.language == "ru" && !it.isNetworkConnectionRequired &&
                TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features
        }.sortedBy { it.name }.mapIndexed { index, voice ->
            "system:" + voice.name to "Голос Android ${index + 1} · ${voice.name.substringAfter("-x-").substringBefore("-")}"
        }
    }

    /** Speaks [text] with the voice [id] and returns when it finishes. [active] throws to cancel. */
    fun speak(text: String, id: String, active: () -> Unit) {
        check(ready.get(5, TimeUnit.SECONDS) == true) { "Синтез речи Android недоступен на этом телефоне." }
        val name = id.removePrefix("system:")
        val voice = engine.voices?.find { it.name == name } ?: error("Голос Android не найден. Выберите другой голос.")
        engine.voice = voice
        val parts = split(text)
        failed = false
        for ((index, part) in parts.withIndex()) {
            active()
            val utterance = "shona-voice-${System.nanoTime()}-$index"
            val latch = CountDownLatch(1)
            pending.set(utterance to latch)
            val params = Bundle()
            check(engine.speak(part, TextToSpeech.QUEUE_FLUSH, params, utterance) == TextToSpeech.SUCCESS) {
                "Синтез речи Android не принял текст."
            }
            try {
                while (!latch.await(50, TimeUnit.MILLISECONDS)) active()
            } catch (e: Throwable) {
                engine.stop()
                throw e
            } finally {
                pending.set(null)
            }
            check(!failed) { "Синтез речи Android вернул ошибку." }
        }
    }

    fun stop() {
        engine.stop()
        pending.get()?.second?.countDown()
    }

    fun shutdown() = engine.shutdown()

    private fun split(text: String): List<String> {
        val limit = minOf(TextToSpeech.getMaxSpeechInputLength(), 1000)
        val result = mutableListOf<String>()
        var rest = text.trim()
        while (rest.length > limit) {
            val cut = rest.lastIndexOfAny(charArrayOf('.', '!', '?', '\n'), limit).takeIf { it > limit / 3 }
                ?: rest.lastIndexOf(' ', limit).takeIf { it > 0 } ?: limit
            result.add(rest.substring(0, cut + 1).trim())
            rest = rest.substring(cut + 1).trim()
        }
        if (rest.isNotEmpty()) result.add(rest)
        return result
    }
}
