package dev.nikita.voice

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.sin

/**
 * Audio pre-cleaning and energy-based endpointing for 16 kHz speech recordings.
 *
 * [highPass100Hz] strips low-frequency rumble (car engine, wind, handling noise below 100 Hz)
 * with a zero-phase 4th-order Butterworth filter and gently normalizes quiet speech.
 * [trim] removes leading and trailing silence with generous padding.
 */
internal object SpeechTrim {
    private const val FRAME = 320 // 20 ms
    private const val PAD_FRAMES = 18 // 360 ms on each side keeps soft onsets and final consonants
    private const val MIN_GAIN_FRAMES = 15 // Do nothing for less than 300 ms of savings.

    /** Zero-phase 4th-order 100 Hz Butterworth high-pass filter + gentle peak normalization. */
    fun highPass100Hz(audio: FloatArray, rate: Int = 16_000): FloatArray {
        val n = audio.size
        if (n < 64) return audio.copyOf()
        var mean = 0.0
        for (v in audio) mean += v
        mean /= n
        val work = DoubleArray(n) { audio[it] - mean }

        // 2nd-order Butterworth high-pass biquad at 100 Hz, applied forward + backward (4th-order zero-phase).
        val w0 = 2.0 * PI * 100.0 / rate
        val cosW0 = cos(w0)
        val alpha = sin(w0) / (2.0 * 0.7071067811865476)
        val a0 = 1.0 + alpha
        val b0 = ((1.0 + cosW0) / 2.0) / a0
        val b1 = (-(1.0 + cosW0)) / a0
        val b2 = ((1.0 + cosW0) / 2.0) / a0
        val a1 = (-2.0 * cosW0) / a0
        val a2 = (1.0 - alpha) / a0

        val fwd = DoubleArray(n)
        var x1 = 0.0; var x2 = 0.0; var y1 = 0.0; var y2 = 0.0
        for (i in 0 until n) {
            val x0 = work[i]
            val y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            fwd[i] = y0
            x2 = x1; x1 = x0; y2 = y1; y1 = y0
        }
        val out = FloatArray(n)
        x1 = 0.0; x2 = 0.0; y1 = 0.0; y2 = 0.0
        var peak = 0f
        for (i in n - 1 downTo 0) {
            val x0 = fwd[i]
            val y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            val f = y0.toFloat()
            out[i] = f
            val a = abs(f)
            if (a > peak) peak = a
            x2 = x1; x1 = x0; y2 = y1; y1 = y0
        }
        if (peak > 1e-4f) {
            val gain = minOf(0.95f / peak, 6.0f)
            for (i in 0 until n) out[i] = (out[i] * gain).coerceIn(-0.98f, 0.98f)
        }
        return out
    }

    fun trim(audio: FloatArray): FloatArray {
        val frames = audio.size / FRAME
        if (frames < 2 * PAD_FRAMES + MIN_GAIN_FRAMES) return audio
        val level = DoubleArray(frames) { frame ->
            var sum = 0.0
            var mean = 0.0
            val start = frame * FRAME
            for (i in start until start + FRAME) mean += audio[i]
            mean /= FRAME
            for (i in start until start + FRAME) {
                val centered = audio[i] - mean
                sum += centered * centered
            }
            10 * log10(sum / FRAME + 1e-12)
        }
        val sorted = level.sorted()
        val floor = sorted[frames / 10]
        val peak = sorted[frames - 1 - frames / 50]
        // Without at least 15 dB between the quiet frames and speech the recording is noise
        // or continuous speech. Either way the full signal is safer.
        if (peak - floor < 15.0) return audio
        val threshold = maxOf(floor + 0.3 * (peak - floor), -55.0)
        val first = level.indexOfFirst { it >= threshold }
        val last = level.indexOfLast { it >= threshold }
        if (first < 0) return audio
        val startFrame = (first - PAD_FRAMES).coerceAtLeast(0)
        val endFrame = (last + 1 + PAD_FRAMES).coerceAtMost(frames)
        val startSample = startFrame * FRAME
        val endSample = if (endFrame == frames) audio.size else endFrame * FRAME
        if (audio.size - (endSample - startSample) < MIN_GAIN_FRAMES * FRAME) return audio
        return audio.copyOfRange(startSample, endSample)
    }
}
