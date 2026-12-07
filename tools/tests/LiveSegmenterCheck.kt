package dev.nikita.voice

import kotlin.math.PI
import kotlin.math.sin
import kotlin.random.Random

/** Run alongside LiveSegmenter.kt with any Kotlin/JVM compiler. */
fun main() {
    val rate = 48_000
    val random = Random(3)
    fun noise(seconds: Double) = ShortArray((seconds * rate).toInt()) { (random.nextInt(-60, 60)).toShort() }
    fun speech(seconds: Double) = ShortArray((seconds * rate).toInt()) {
        (9000 * sin(2 * PI * 180 * it / rate) * (0.6 + 0.4 * sin(2 * PI * 3 * it / rate)) + random.nextInt(-60, 60)).toInt().toShort()
    }
    class Chunk(val seconds: Double, val phrases: List<Double>)
    fun run(vararg parts: ShortArray, minSeconds: Double = 12.0): List<Chunk> {
        val out = mutableListOf<Chunk>()
        val segmenter = LiveSegmenter(rate, { pcm, marks, _ ->
            out.add(Chunk(pcm.size.toDouble() / rate, marks.map { it.toDouble() / rate }))
        }, minSeconds = minSeconds)
        val all = parts.fold(ShortArray(0)) { a, b -> a + b }
        var i = 0
        while (i + segmenter.frame <= all.size) { segmenter.push(all, i); i += segmenter.frame }
        segmenter.flush()
        return out
    }
    fun talk(phrases: Int, phrase: Double, pause: Double): Array<ShortArray> =
        Array(phrases * 2) { if (it % 2 == 0) speech(phrase) else noise(pause) }

    // A long talk with one-second pauses between 4 s phrases becomes chunks of 12-30 s,
    // each split into its phrases, and nothing is lost.
    val talk = run(noise(1.0), *talk(12, 4.0, 1.0), noise(3.0))
    check(talk.size in 2..4) { "chunks ${talk.map { it.seconds }}" }
    check(talk.dropLast(1).all { it.seconds in 12.0..30.5 }) { "chunk lengths ${talk.map { it.seconds }}" }
    val speechSeconds = 12 * 4.0
    check(talk.sumOf { it.seconds } >= speechSeconds) { "lost audio ${talk.map { it.seconds }}" }
    // Pauses are shortened to 0.4 s, so a chunk is mostly speech.
    check(talk.sumOf { it.seconds } <= speechSeconds + 12 * 0.5 + 1.0) { "kept silence ${talk.map { it.seconds }}" }
    check(talk.first().phrases.size >= 2) { "phrase marks ${talk.first().phrases}" }

    // When the speaker stops for two seconds, the chunk ends even if it is short.
    val short = run(noise(1.0), speech(3.0), noise(2.5), speech(2.0), noise(2.5))
    check(short.size == 2 && short[0].seconds in 3.0..3.8) { "short ${short.map { it.seconds }}" }

    // A short pause inside a phrase neither splits the chunk nor marks a phrase.
    val joined = run(noise(1.0), speech(1.0), noise(0.3), speech(1.0), noise(3.0))
    check(joined.size == 1 && joined[0].seconds in 2.4..3.0 && joined[0].phrases.isEmpty()) {
        "joined ${joined.map { it.seconds }} ${joined.firstOrNull()?.phrases}"
    }

    // Speech without any pause is cut at 30 s and the rest continues in the next chunk.
    val long = run(noise(1.0), speech(70.0), noise(3.0))
    check(long.size == 3 && long.dropLast(1).all { it.seconds <= 30.4 } && long.sumOf { it.seconds } >= 70.0) {
        "long ${long.map { it.seconds }}"
    }

    // A pause in the second half is preferred over a cut in the middle of a word.
    val breath = run(noise(1.0), *talk(4, 7.5, 0.6), noise(3.0), minSeconds = 40.0)
    check(breath[0].seconds in 15.0..30.0 && breath.sumOf { it.seconds } >= 30.0) { "breath ${breath.map { it.seconds }}" }

    // Noise alone and very short clicks produce nothing.
    check(run(noise(5.0)).isEmpty())
    check(run(noise(1.0), speech(0.1), noise(3.0)).isEmpty())

    // Stopping in the middle of a phrase still delivers it.
    val stopped = run(noise(1.0), speech(2.0))
    check(stopped.size == 1 && stopped[0].seconds >= 2.0) { "stopped ${stopped.map { it.seconds }}" }
    // Phrase mode of continuous translation: every phrase is its own chunk, so its translation
    // appears right after the speaker pauses, and each chunk knows where it starts in the stream.
    fun phrases(vararg parts: ShortArray): List<Pair<Double, Double>> {
        val out = mutableListOf<Pair<Double, Double>>()
        val segmenter = LiveSegmenter(rate, { pcm, _, start -> out.add(start.toDouble() / rate to pcm.size.toDouble() / rate) },
            pauseMs = 600, endPauseMs = 1000, minSeconds = 3.0, maxSeconds = 12)
        val all = parts.fold(ShortArray(0)) { a, b -> a + b }
        var i = 0
        while (i + segmenter.frame <= all.size) { segmenter.push(all, i); i += segmenter.frame }
        segmenter.flush()
        return out
    }
    val spoken = phrases(noise(1.0), *talk(5, 4.0, 0.8), noise(2.0))
    check(spoken.size == 5) { "phrase chunks $spoken" }
    spoken.forEachIndexed { index, (start, length) ->
        val expected = 1.0 + index * 4.8
        check(kotlin.math.abs(start - (expected - 0.3)) < 0.15) { "phrase $index starts at $start, expected about ${expected - 0.3}" }
        check(length in 4.0..5.0) { "phrase $index lasts $length" }
    }
    val monologue = phrases(noise(1.0), speech(30.0), noise(2.0))
    check(monologue.size == 3 && monologue.all { it.second <= 12.4 } && monologue.sumOf { it.second } >= 30.0) { "monologue $monologue" }
    check(monologue.zipWithNext().all { (a, b) -> kotlin.math.abs(a.first + a.second - b.first) < 0.05 }) { "monologue gaps $monologue" }
    // A short answer after a one-second pause is not held back to be joined with the next phrase.
    val answer = phrases(noise(1.0), speech(1.0), noise(1.5), speech(4.0), noise(2.0))
    check(answer.size == 2 && answer[0].second < 2.0) { "answer $answer" }

    // A quiet, distant speaker over room noise (about 8 dB above it): the phrase-mode thresholds of
    // continuous translation still hear every phrase; the old 12 dB threshold heard none.
    fun quietTalk(startDb: Double, keepDb: Double, minDb: Double): List<Double> {
        val out = mutableListOf<Double>()
        val loud = Random(5)
        fun room(seconds: Double) = ShortArray((seconds * rate).toInt()) { loud.nextInt(-700, 700).toShort() }
        fun quiet(seconds: Double) = ShortArray((seconds * rate).toInt()) {
            (1600 * sin(2 * PI * 180 * it / rate) * (0.6 + 0.4 * sin(2 * PI * 3 * it / rate)) + loud.nextInt(-700, 700)).toInt().toShort()
        }
        val segmenter = LiveSegmenter(rate, { pcm, _, _ -> out.add(pcm.size.toDouble() / rate) },
            pauseMs = 600, endPauseMs = 1000, minSeconds = 3.0, maxSeconds = 12, startDb = startDb, keepDb = keepDb, minDb = minDb)
        val all = listOf(room(2.0), quiet(4.0), room(1.2), quiet(5.0), room(1.2), quiet(3.5), room(2.0)).fold(ShortArray(0)) { a, b -> a + b }
        var i = 0
        while (i + segmenter.frame <= all.size) { segmenter.push(all, i); i += segmenter.frame }
        segmenter.flush()
        return out
    }
    val oldQuiet = quietTalk(12.0, 12.0, -58.0)
    val newQuiet = quietTalk(7.0, 4.0, -72.0)
    check(oldQuiet.isEmpty()) { "old thresholds heard $oldQuiet" }
    check(newQuiet.size == 3 && newQuiet.sum() >= 12.0) { "quiet speaker $newQuiet" }

    println("LiveSegmenter checks passed")
}
