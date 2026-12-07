package dev.nikita.voice

import android.media.AudioAttributes
import android.media.MediaPlayer
import android.os.Handler
import android.os.Looper
import org.json.JSONObject
import java.io.File

/**
 * Plays a saved recording, whole or one phrase of it ([fromMs] to [toMs]). Reports the state and
 * position to the page about four times a second. Use on the main thread.
 */
internal class RecordingPlayer(private val report: (JSONObject) -> Unit) {
    private val handler = Handler(Looper.getMainLooper())
    private var player: MediaPlayer? = null
    private var id = ""
    private var key = ""
    private var endMs = Long.MAX_VALUE

    private val tick = object : Runnable {
        override fun run() {
            val p = player ?: return
            val position = runCatching { p.currentPosition.toLong() }.getOrDefault(0L)
            if (position >= endMs) { stop(); return }
            send("playing", position, runCatching { p.duration.toLong() }.getOrDefault(0L))
            handler.postDelayed(this, 250)
        }
    }

    /** [key] tells the page which button started playback (a talk or one of its phrases). */
    fun play(file: File, id: String, key: String, fromMs: Long, toMs: Long) {
        stop()
        this.id = id
        this.key = key
        endMs = if (toMs > fromMs) toMs else Long.MAX_VALUE
        try {
            val p = MediaPlayer()
            player = p
            p.setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            p.setDataSource(file.path)
            p.setOnCompletionListener { stop() }
            p.setOnErrorListener { _, _, _ -> stop("Не удалось воспроизвести запись."); true }
            p.prepare()
            if (fromMs > 0) p.seekTo(fromMs, MediaPlayer.SEEK_CLOSEST)
            p.start()
            handler.post(tick)
        } catch (e: Exception) {
            stop("Не удалось воспроизвести запись.")
        }
    }

    /** Pauses, keeping the position; [resume] or [seek] continues. */
    fun pause() {
        val p = player ?: return
        handler.removeCallbacks(tick)
        runCatching { if (p.isPlaying) p.pause() }
        send("paused", runCatching { p.currentPosition.toLong() }.getOrDefault(0L), runCatching { p.duration.toLong() }.getOrDefault(0L))
    }

    fun resume() {
        val p = player ?: return
        runCatching { p.start() }
        handler.removeCallbacks(tick)
        handler.post(tick)
    }

    /** Moves to [ms] in the loaded recording; it plays on unless it was paused. */
    fun seek(ms: Long) {
        val p = player ?: return
        endMs = Long.MAX_VALUE
        runCatching { p.seekTo(ms.coerceAtLeast(0), MediaPlayer.SEEK_CLOSEST) }
        if (!p.isPlaying) send("paused", ms, runCatching { p.duration.toLong() }.getOrDefault(0L))
    }

    fun loaded(id: String) = player != null && this.id == id

    fun stop(error: String = "") {
        handler.removeCallbacks(tick)
        val p = player ?: return
        player = null
        runCatching { p.stop() }
        p.release()
        send("stopped", 0, 0, error)
    }

    private fun send(state: String, position: Long, duration: Long, error: String = "") {
        report(JSONObject().put("state", state).put("id", id).put("key", key).put("ms", position)
            .put("duration", duration).put("error", error))
    }
}
