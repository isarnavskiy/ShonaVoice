package dev.nikita.voice

import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.File

/**
 * The optional AI editor: Gemma 4 E2B running on the phone through LiteRT-LM, without internet.
 *
 * NLLB translates Shona best into and out of English, and a small language model understands
 * English and Russian far better than Shona. So the editor works on the English pivot: from
 * Shona it reads several English readings NLLB gives and writes the one sentence the speaker
 * most likely meant; from Russian it rewrites recognized speech as clear English. NLLB then
 * translates that English. The editor also picks the most sensible of several variants.
 *
 * Called only on the serial inference worker; [cancel] may run on any thread.
 */
internal object AiEditor {
    private var engine: Pair<String, Engine>? = null
    @Volatile private var conversation: Conversation? = null
    /** The GPU failed once on this phone; the CPU is used from then on. */
    @Volatile private var gpuFailed = false
    /** Phones with this much RAM keep the editor loaded next to NLLB; others swap them. */
    private const val ROOMY_RAM = 10L * 1024 * 1024 * 1024

    @Volatile var totalRam: Long = 0

    val roomy: Boolean get() = totalRam >= ROOMY_RAM

    private const val SYSTEM = "You are a careful editor of machine translations between Shona and Russian. " +
        "English is the intermediate language. You repair mistakes of speech recognition and machine translation, " +
        "but you never add facts that the input does not support. Reply with the requested text only, " +
        "without explanations, quotes or labels."

    @Synchronized
    private fun engine(model: File, cache: File): Engine {
        engine?.takeIf { it.first == model.path }?.let { return it.second }
        release()
        check(model.isFile) { "ИИ-помощник не скачан. Откройте настройки и скачайте его." }
        // NLLB and the recognizers stay cached in RAM; on most phones they must leave room first.
        if (!roomy) {
            ModelCache.clear()
            SherpaModels.clear()
        }
        cache.mkdirs()
        fun start(backend: Backend): Engine {
            val created = Engine(EngineConfig(modelPath = model.path, backend = backend, cacheDir = cache.path))
            created.initialize()
            return created
        }
        val created = if (gpuFailed) start(Backend.CPU()) else try {
            start(Backend.GPU())
        } catch (e: Exception) {
            Log.w("ShonaVoice", "AI editor: GPU unavailable, using the CPU", e)
            gpuFailed = true
            start(Backend.CPU())
        }
        engine = model.path to created
        return created
    }

    /** One answer without history. Greedy decoding: the same input gives the same edit. */
    fun ask(model: File, cache: File, prompt: String): String {
        repeat(2) { attempt ->
            val engine = engine(model, cache)
            try {
                val config = ConversationConfig(
                    systemInstruction = Contents.of(SYSTEM),
                    samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.1),
                )
                engine.createConversation(config).use { chat ->
                    conversation = chat
                    try {
                        return chat.sendMessage(prompt).toString().trim()
                    } finally {
                        conversation = null
                    }
                }
            } catch (e: Exception) {
                if (Thread.currentThread().isInterrupted) throw InterruptedException()
                // Some GPUs load the model but fail on the first answer; the CPU always works.
                if (attempt > 0 || gpuFailed) throw e
                Log.w("ShonaVoice", "AI editor: GPU failed, retrying on the CPU", e)
                gpuFailed = true
                release()
            }
        }
        error("ИИ-помощник не ответил.")
    }

    /** Stops an answer in progress, when the user presses Stop. */
    fun cancel() {
        runCatching { conversation?.cancelProcess() }
    }

    /** On phones without room for both, the editor leaves before NLLB returns. */
    fun releaseIfTight() {
        if (!roomy) release()
    }

    @Synchronized
    fun release() {
        engine?.second?.let { runCatching { it.close() } }
        engine = null
    }

    // ---- Prompts ----

    private fun contextBlock(context: List<String>): String =
        if (context.isEmpty()) "" else "Earlier in this conversation:\n" + context.joinToString("\n") { "- $it" } + "\n\n"

    /** Shona speech: several English readings NLLB found, most likely first. */
    fun fromShona(readings: List<String>, context: List<String>, spoken: Boolean): String =
        contextBlock(context) +
            "A Shona phrase " + (if (spoken) "was recognized from speech and " else "was ") +
            "machine-translated into English. The " + (if (spoken) "recognizer and the " else "") +
            "translator make mistakes, so here are possible English readings, the most likely first:\n" +
            readings.mapIndexed { i, r -> "${i + 1}. $r" }.joinToString("\n") +
            "\n\nWrite the one English sentence the speaker most likely meant. Prefer what the readings agree on, " +
            "keep names and numbers, make it fit the conversation, and make it clear and natural. " +
            "Reply with the English sentence only."

    /** Russian: recognized or typed text, rewritten as English that NLLB translates well into Shona. */
    fun fromRussian(text: String, alternatives: List<String>, context: List<String>, spoken: Boolean): String =
        contextBlock(context) +
            (if (spoken) "This Russian phrase was recognized from speech and may contain recognition errors and missing punctuation:\n"
            else "This Russian text was typed by the user:\n") +
            "«$text»\n" +
            (if (alternatives.isEmpty()) "" else "Other possible recognitions:\n" + alternatives.joinToString("\n") { "- «$it»" } + "\n") +
            "\nTranslate what the speaker most likely meant into clear, simple English for a translator into Shona: " +
            "short sentences, plain words, no idioms. Keep names and numbers. Reply with the English only."

    /**
     * Which candidate is best. [backTranslations] are English translations of Shona candidates, so the
     * editor can judge Shona output through English; Russian candidates are judged directly.
     */
    fun pick(candidates: List<Pair<String, String>>, backTranslations: List<String>?, context: List<String>): String {
        val list = candidates.mapIndexed { i, (source, translation) ->
            if (backTranslations != null) "${i + 1}. Russian: «$source» → Shona translation, back in English: «${backTranslations[i]}»"
            else "${i + 1}. «$translation»"
        }.joinToString("\n")
        val question = if (backTranslations != null)
            "Each candidate is a reading of the same Russian speech with its translation into Shona. Which candidate is the most " +
                "sensible phrase and keeps its meaning in translation, fitting the conversation?"
        else
            "Each candidate is a Russian translation of the same Shona phrase. Which one is the most likely correct translation: " +
                "meaningful, natural Russian and consistent with the conversation?"
        return contextBlock(context) + "Candidates:\n" + list + "\n\n" + question + " Reply with its number only."
    }

    /** The first line of an answer without quotes and labels such as «English:». */
    fun clean(answer: String): String {
        var line = answer.lineSequence().map { it.trim() }.firstOrNull { it.isNotEmpty() }.orEmpty()
        line = line.replace(Regex("^(english|translation|answer|английский|перевод)\\s*:\\s*", RegexOption.IGNORE_CASE), "")
        line = line.trim('"', '«', '»', '“', '”', '\'', '*', ' ')
        return line
    }
}
