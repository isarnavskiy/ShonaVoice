package dev.nikita.voice

import android.Manifest
import android.app.Activity
import android.app.ActivityManager
import android.content.ComponentCallbacks2
import android.content.pm.PackageManager
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.webkit.JavascriptInterface
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CompletableFuture
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.FutureTask
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.roundToInt

internal class DeviceBridge(private val activity: MainActivity) {
    // WebView calls these narrow entry points on its bridge thread.
    @JavascriptInterface fun status(): String = activity.statusJson()
    @JavascriptInterface fun hasShonaNumberGroups(text: String): Boolean = ShonaSpeechText.hasNumberGroups(text)
    @JavascriptInterface fun translate(id: Int, text: String, from: String, to: String) =
        activity.runOnUiThread { activity.translate(id, text, from, to) }
    @JavascriptInterface fun speak(id: Int, text: String, lang: String) =
        activity.runOnUiThread { activity.speak(id, text, lang) }
    @JavascriptInterface fun speakWithVoice(id: Int, text: String, lang: String, voiceId: String) =
        activity.runOnUiThread { activity.speak(id, text, lang, voiceId) }
    @JavascriptInterface fun record(id: Int, lang: String) =
        activity.runOnUiThread { activity.record(id, lang) }
    @JavascriptInterface fun finish(id: Int) = activity.runOnUiThread { activity.finishRecording(id) }
    @JavascriptInterface fun live(id: Int, from: String, to: String) =
        activity.runOnUiThread { activity.live(id, from, to) }
    @JavascriptInterface fun journalAdd(from: String, to: String, source: String, translation: String, mode: String) =
        activity.journal.add(System.currentTimeMillis(), from, to, source, translation, mode)
    @JavascriptInterface fun journalAddVariant(from: String, to: String, source: String, translation: String, mode: String,
                                               variant: String) =
        activity.journal.add(System.currentTimeMillis(), from, to, source, translation, mode, variant)
    @JavascriptInterface fun journalRead(): String = activity.journal.read().toString()
    @JavascriptInterface fun journalClear() = activity.journal.clear()
    @JavascriptInterface fun journalExport(): String = activity.exportJournal()
    @JavascriptInterface fun cancel(id: Int) = activity.runOnUiThread { activity.cancel(id) }
    @JavascriptInterface fun setFastTranslation(enabled: Boolean) { MainActivity.fastTranslation = enabled }
    @JavascriptInterface fun prepare(from: String, to: String, voiceId: String) =
        activity.runOnUiThread { activity.prepare(from, to, voiceId) }
    // Route and voice choices, model downloads and comparing the two routes.
    @JavascriptInterface fun setVariants(json: String) = runCatching { Variants.update(JSONObject(json)) }.isSuccess
    @JavascriptInterface fun variants(): String = activity.variantsJson()
    @JavascriptInterface fun downloadAction(action: String, packId: String) =
        activity.runOnUiThread { activity.downloadAction(action, packId) }
    @JavascriptInterface fun translateVariants(id: Int, text: String, from: String, to: String) =
        activity.runOnUiThread { activity.translateVariants(id, text, from, to) }
    @JavascriptInterface fun journalChoose(json: String) = runCatching { activity.journal.choose(JSONObject(json)) }.isSuccess
    @JavascriptInterface fun compareModels(id: Int, json: String) = activity.runOnUiThread { activity.compareModels(id, json) }
    @JavascriptInterface fun compare(id: Int, text: String, from: String, to: String) =
        activity.runOnUiThread { activity.compare(id, text, from, to) }
    // Saved recordings: list, play (whole or one phrase), share, download and delete.
    @JavascriptInterface fun journalAddEntry(json: String) = runCatching { activity.journal.addJson(json) }.isSuccess
    @JavascriptInterface fun recordingsList(): String = activity.recordingsJson()
    @JavascriptInterface fun recordingPlay(id: String, key: String, fromMs: Double, toMs: Double) =
        activity.runOnUiThread { activity.playRecording(id, key, fromMs.toLong(), toMs.toLong()) }
    @JavascriptInterface fun recordingStop() = activity.runOnUiThread { activity.player.stop() }
    @JavascriptInterface fun recordingShare(id: String, text: String) = activity.runOnUiThread { activity.shareRecording(id, text) }
    @JavascriptInterface fun recordingDownload(id: String, text: String): String = activity.downloadRecording(id, text)
    @JavascriptInterface fun recordingDelete(id: String) { activity.recordings.delete(id) }
    @JavascriptInterface fun recordingDeleteAll() { activity.recordings.deleteAll() }
    @JavascriptInterface fun importAudio(from: String, to: String) =
        activity.runOnUiThread { activity.pickAudioFile(from, to) }
    @JavascriptInterface fun setLiveDrafts(enabled: Boolean) { MainActivity.liveDrafts = enabled }
    @JavascriptInterface fun retranslate(id: Int, recording: String) = activity.runOnUiThread { activity.retranslate(id, recording, "") }
    @JavascriptInterface fun retranslateFrom(id: Int, recording: String, from: String) =
        activity.runOnUiThread { activity.retranslate(id, recording, from) }
    @JavascriptInterface fun recordingPause() = activity.runOnUiThread { activity.player.pause() }
    @JavascriptInterface fun recordingResume() = activity.runOnUiThread { activity.player.resume() }
    @JavascriptInterface fun recordingSeek(id: String, ms: Double) = activity.runOnUiThread { activity.seekRecording(id, ms.toLong()) }
    /** Hear one phrase of a saved recording again: each different reading comes with its translation. */
    @JavascriptInterface fun rehear(id: Int, recording: String, fromMs: Double, toMs: Double, from: String, to: String) =
        activity.runOnUiThread { activity.rehear(id, recording, fromMs.toLong(), toMs.toLong(), from, to) }
    /** The user kept another reading or translation of a recorded phrase. */
    @JavascriptInterface fun journalReplacePhrase(json: String) = runCatching { activity.journal.replacePhrase(JSONObject(json)) }.isSuccess
    // The optional on-device AI editor (Gemma 4 E2B): improve a translation, pick the best variant, edit a whole talk.
    @JavascriptInterface fun aiImprove(id: Int, json: String) = activity.runOnUiThread { activity.aiImprove(id, json) }
    @JavascriptInterface fun aiPick(id: Int, json: String) = activity.runOnUiThread { activity.aiPick(id, json) }
    @JavascriptInterface fun aiRecording(id: Int, recording: String) = activity.runOnUiThread { activity.aiRecording(id, recording) }
    /** Recognize a saved voice phrase again in the other language, after a wrong direction. */
    @JavascriptInterface fun retranscribe(id: Int, recording: String, lang: String) =
        activity.runOnUiThread { activity.retranscribe(id, recording, lang) }
}

class MainActivity : Activity() {
    companion object {
        // A previous Activity's running native inference must finish before a new one loads weights.
        private val worker = Executors.newSingleThreadExecutor()
        private const val MIC_PERMISSION = 16
        private const val PICK_AUDIO = 17
        /** Slower and faster hearings of a phrase, as stretch factors with their names. */
        private val SPEEDS = listOf(1.12 to "медленнее", 0.9 to "быстрее", 1.25 to "ещё медленнее")
        /** How many of the first live phrases are checked for the spoken language. */
        private const val LANGUAGE_CHECKS = 4
        /** Phrases of one recording compared across translators; a long talk is cut to its first ones. */
        private const val MAX_COMPARED_PHRASES = 60
        /** Written while a model loads; see [ModelCache.loadingMarker]. */
        private const val LOADING_MARKER = "model-loading"
        // User requests waiting for the worker. Background preparation yields to them between models.
        private val waiting = AtomicInteger()
        private var preparing = false // Read and written on the UI thread.
        /** One translation candidate instead of three into Shona. Set from the settings screen. */
        @Volatile var fastTranslation = false
        /** Show what is being said, and its rough translation, before the phrase ends. */
        @Volatile var liveDrafts = true
    }
    private class Operation(val id: Int) {
        @Volatile var cancelled = false
        var future: Future<*>? = null
        @Volatile var audio: SpeechOutput? = null
        var inputLanguage: String? = null
        val finishedRecording = CompletableFuture<() -> FloatArray>()
        var capturing = false
        /** Start of the measured step. Voice input restarts it when the recording is handed over. */
        @Volatile var measuredFrom = 0L
        var liveTarget: String? = null
        var live: LiveCapture? = null
        /** The talk being saved; written on the capture thread. */
        @Volatile var writer: Recordings.Writer? = null
        @Volatile var phrases = 0
        /** A draft recognition is queued or running. Read and written on the UI thread. */
        var drafting = false
        var draftChunk = -1
        var draftSeconds = 0.0
        /** Phrases checked for the spoken language; only the first few are. Worker thread only. */
        var languageChecks = 0
    }

    private lateinit var screen: ConversationScreen
    private val recorder = VoiceRecorder()
    private var active: Operation? = null
    private var foreground = false
    private var pageReady = false
    private var pendingSharedUri: android.net.Uri? = null
    private var pendingImportFrom = "sn"
    private var pendingImportTo = "ru"
    private var permissionOp: Operation? = null
    private var nextPreparation: Triple<String, String, String>? = null
    internal val journal by lazy { TranslationJournal(File(filesDir, "journal.jsonl")) }
    internal val recordings by lazy { Recordings(File(filesDir, "recordings")) }
    internal val player by lazy { RecordingPlayer { state -> if (!isDestroyed) screen.send(0, "playback", state.toString()) } }
    /** NLLB 1.3B, GigaAM and the Piper voices, downloaded on first launch (see BootstrapActivity). */
    private val downloads: ModelDownloads? by lazy { ModelDownloads.get(applicationContext) }
    private val downloadListener: () -> Unit = {
        runOnUiThread { if (!isDestroyed) screen.send(0, "downloads", variantsJson()) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Before anything loads a model: if the last run died inside ONNX Runtime, turn that translator off.
        recordCrashedLoad()
        ModelCache.loadingMarker = File(filesDir, LOADING_MARKER)
        // Android 8.0 exposes dark navigation icons through View; the theme attribute arrived in 8.1.
        if (Build.VERSION.SDK_INT == Build.VERSION_CODES.O) {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = window.decorView.systemUiVisibility or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        }
        val memory = getSystemService(ActivityManager::class.java)
        ModelCache.budgetBytes = ModelCache.budgetFor(ActivityManager.MemoryInfo().also { memory.getMemoryInfo(it) }.totalMem)
        ModelCache.memoryLow = { ActivityManager.MemoryInfo().also { memory.getMemoryInfo(it) }.lowMemory }
        AiEditor.totalRam = ActivityManager.MemoryInfo().also { memory.getMemoryInfo(it) }.totalMem
        screen = ConversationScreen(this, DeviceBridge(this)) {
            pageReady = true
            val pending = pendingSharedUri
            if (pending != null) {
                pendingSharedUri = null
                importAudioUri(pending, "sn", "ru")
            }
        }
        setContentView(screen)
        downloads?.listen(downloadListener)
        fetchLanguagePack()
        captureSharedAudio(intent)
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        captureSharedAudio(intent)
    }

    @Suppress("DEPRECATION")
    private fun captureSharedAudio(incoming: android.content.Intent?) {
        val uri = incoming?.getParcelableExtra<android.net.Uri>("import_audio_uri") ?: return
        incoming.removeExtra("import_audio_uri")
        if (pageReady) importAudioUri(uri, "sn", "ru") else pendingSharedUri = uri
    }

    internal fun pickAudioFile(from: String, to: String) {
        pendingImportFrom = if (from == "ru") "ru" else "sn"
        pendingImportTo = if (from == "ru") "sn" else "ru"
        val intent = android.content.Intent(android.content.Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(android.content.Intent.CATEGORY_OPENABLE)
            type = "audio/*"
            putExtra(android.content.Intent.EXTRA_MIME_TYPES, arrayOf("audio/*", "application/ogg"))
            addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(intent, PICK_AUDIO)
        } catch (e: Exception) {
            screen.send(0, "recordings-message", "Не удалось открыть выбор файла.")
        }
    }

    @Deprecated("Uses Activity.onActivityResult to stay free of AndroidX dependencies.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: android.content.Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == PICK_AUDIO && resultCode == RESULT_OK) {
            data?.data?.let { importAudioUri(it, pendingImportFrom, pendingImportTo) }
        }
    }

    private fun queryDisplayName(uri: android.net.Uri): String? = runCatching {
        contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull()

    private fun importAudioUri(uri: android.net.Uri, from: String, to: String) {
        val name = queryDisplayName(uri)
        screen.send(0, "recordings-message", "Загружаю аудиофайл…")
        worker.execute {
            try {
                val id = recordings.importAudio(applicationContext, uri, from, to, name)
                runOnUiThread {
                    if (!isDestroyed) {
                        screen.send(0, "recordings-changed", id)
                        screen.send(0, "recording-imported", id)
                    }
                }
            } catch (e: Exception) {
                Log.w("ShonaVoice", "Audio import failed", e)
                val msg = e.localizedMessage?.take(200) ?: "Не удалось загрузить аудиофайл."
                runOnUiThread { if (!isDestroyed) screen.send(0, "recordings-message", msg) }
            }
        }
    }

    /**
     * Whisper tiny (100 MB) arrived in 1.5.0 to catch a wrong translation direction. Phones that already have the
     * other models fetch it by themselves over Wi-Fi; on mobile data it waits for «Скачать модели».
     */
    private fun fetchLanguagePack() {
        val store = downloads ?: return
        val missing = store.missing()
        if (missing.size != 1 || missing[0].id != Variants.LANGUAGE_ID) return
        val network = getSystemService(android.net.ConnectivityManager::class.java) ?: return
        if (network.isActiveNetworkMetered) return
        store.download(Variants.LANGUAGE_ID)
    }

    @Deprecated("Called on Android 13+ too while android:enableOnBackInvokedCallback is off.")
    override fun onBackPressed() {
        // The page closes an open recording, menu or dialog first; otherwise Back leaves the app as before.
        screen.evaluateJavascript("(window.nikitaBack && window.nikitaBack()) ? 'handled' : ''") { result ->
            @Suppress("DEPRECATION")
            if (result != "\"handled\"" && !isFinishing) super@MainActivity.onBackPressed()
        }
    }

    override fun onStart() {
        super.onStart()
        foreground = true
        screen.onResume()
    }

    override fun onStop() {
        foreground = false
        active?.let { end(it, "Операция остановлена.") }
        player.stop()
        screen.onPause()
        super.onStop()
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        // Keep models while the user briefly switches apps; free them when Android needs the memory.
        @Suppress("DEPRECATION")
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW && level != ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            ModelCache.clear()
            worker.execute { SherpaModels.clear(); AiEditor.release() }
        }
    }

    override fun onDestroy() {
        downloads?.unlisten(downloadListener)
        screen.removeJavascriptInterface("NikitaPlatform")
        (screen.parent as? android.view.ViewGroup)?.removeView(screen)
        screen.destroy()
        super.onDestroy()
    }

    private fun root(): File? = getExternalFilesDir(null)?.let { File(it, "models") }
    private fun issue(dir: File?) = if (dir != null) modelPackIssue(dir) else "Хранилище моделей недоступно."
    internal fun statusJson(): String {
        val dir = root()
        val problem = issue(dir)
        val voice = problem == null && ShonaVoice.available(dir)
        val options = JSONArray()
        if (voice) options.put(JSONObject().put("id", ShonaVoice.ID).put("name", ShonaVoice.LABEL))
        val missing = downloads?.missing()?.map { it.title } ?: listOf("модели для скачивания")
        return JSONObject().put("translation", problem == null).put("asr", problem == null)
            .put("shonaTts", voice).put("shonaVoices", options)
            .put("defaultShonaVoice", if (voice) ShonaVoice.ID else "")
            .put("missing", JSONArray(missing)).put("issue", problem ?: "").toString()
    }
    private fun models(): File {
        val path = root()
        val problem = issue(path)
        check(problem == null && path != null) { problem ?: "Хранилище моделей недоступно." }
        return path
    }
    private fun language(code: String) = when (code) {
        "ru" -> "rus"
        "sn" -> "sna"
        else -> throw IllegalArgumentException("Неизвестный язык.")
    }

    private fun newOperation(id: Int): Operation? {
        if (!foreground || id <= 0) {
            if (!isDestroyed) screen.send(id, "error", "Откройте приложение, чтобы продолжить.")
            return null
        }
        active?.let { end(it, "Операция остановлена.") }
        return Operation(id).also {
            active = it
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    private fun end(op: Operation, message: String? = null, value: String = "") {
        if (active !== op) return
        active = null
        if (op.capturing) recorder.cancel()
        op.live?.cancel()
        if (message != null) {
            AiEditor.cancel()
            op.cancelled = true
            op.finishedRecording.cancel(false)
            op.future?.cancel(true)
        }
        op.audio?.close()
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        screen.send(op.id, if (message == null) "result" else "error", message ?: value)
    }

    internal fun cancel(id: Int) {
        active?.takeIf { it.id == id }?.let { end(it, "Операция остановлена.") }
    }

    private fun work(op: Operation, stage: String, action: () -> String) {
        val queued = AtomicBoolean(true)
        fun dequeue() { if (queued.getAndSet(false)) waiting.decrementAndGet() }
        waiting.incrementAndGet()
        // done() also runs for a request cancelled before it started, so the count cannot leak.
        val task = object : FutureTask<Unit>({
            dequeue()
            val started = SystemClock.elapsedRealtime()
            op.measuredFrom = started
            ModelCache.takeLoadMillis()
            try {
                if (!op.cancelled) runAction(op, stage, action)
            } finally {
                Log.i("ShonaVoice", "stage=$stage elapsed_ms=${SystemClock.elapsedRealtime() - started}")
            }
        }) {
            override fun done() = dequeue()
        }
        op.future = task
        worker.execute(task)
    }

    private fun runAction(op: Operation, stage: String, action: () -> String) {
        try {
            val value = action()
            val timing = timingJson(stage, SystemClock.elapsedRealtime() - op.measuredFrom, ModelCache.takeLoadMillis())
            runOnUiThread {
                if (active === op) screen.send(op.id, "timing", timing)
                end(op, value = value)
            }
        } catch (e: Exception) {
            val message = e.localizedMessage?.lineSequence()?.firstOrNull()?.take(250) ?: "Обработка прервана."
            runOnUiThread { end(op, message) }
        } catch (e: LinkageError) {
            runOnUiThread { end(op, "Не удалось загрузить библиотеки моделей на этом телефоне.") }
        } catch (e: OutOfMemoryError) {
            ModelCache.clear()
            runOnUiThread { end(op, "Недостаточно оперативной памяти. Закройте другие приложения и повторите.") }
        }
    }

    private fun timingJson(stage: String, millis: Long, loadMillis: Long): String {
        val memory = ActivityManager.MemoryInfo().also { getSystemService(ActivityManager::class.java).getMemoryInfo(it) }
        return JSONObject().put("stage", stage).put("ms", millis).put("loadMs", loadMillis)
            .put("ramMb", memory.totalMem / (1024 * 1024)).put("budgetMb", ModelCache.budgetBytes / (1024 * 1024))
            .put("cores", Runtime.getRuntime().availableProcessors()).put("fast", fastTranslation).toString()
    }

    /**
     * Load the recognizer, translator and voice for the selected direction while the user is reading
     * or typing, so the first recording and translation do not wait for weights. Only models that fit
     * in the memory budget are loaded, and any user request takes priority between models.
     */
    internal fun prepare(from: String, to: String, voiceId: String) {
        if (!foreground) return
        if (preparing) {
            // Run once more for the latest direction when the current preparation ends.
            nextPreparation = Triple(from, to, voiceId)
            return
        }
        val src = runCatching { language(from) }.getOrNull() ?: return
        val dst = runCatching { language(to) }.getOrNull() ?: return
        if (src == dst) return
        val path = root() ?: return
        preparing = true
        worker.execute {
            val started = SystemClock.elapsedRealtime()
            try {
                if (issue(path) != null) return@execute
                val steps = listOf<() -> Boolean>(
                    // The translator first: a recording hides the recognizer's load, nothing hides the translator's.
                    { translator().warm(src, dst, beam = !fastTranslation) },
                    { warmRecognizer(path, src) },
                    { warmVoice(path, dst) }
                )
                for (step in steps) {
                    if (waiting.get() > 0 || !foreground) break
                    if (!step()) break
                }
            } catch (e: Throwable) {
                // Preparation is an optimization. The real request reports any problem with the models.
                Log.w("ShonaVoice", "Model preparation skipped", e)
            } finally {
                Log.i("ShonaVoice", "stage=prepare elapsed_ms=${SystemClock.elapsedRealtime() - started}")
                runOnUiThread {
                    preparing = false
                    nextPreparation?.let { (f, t, v) ->
                        nextPreparation = null
                        if (!isDestroyed) prepare(f, t, v)
                    }
                }
            }
        }
    }

    // ---- Standard models: NLLB 1.3B, GigaAM and Piper are downloaded, EveryVoice and MMS (Shona) are built in ----

    /** A downloaded pack's folder, or an error that tells the user how to finish the download. */
    private fun pack(id: String): File {
        val store = downloads ?: error("Хранилище моделей недоступно.")
        val pack = store.pack(id) ?: error("Неизвестная модель $id.")
        check(store.isReady(id)) {
            if (store.busy()) "${pack.title} ещё скачивается. Подождите окончания загрузки в настройках."
            else "${pack.title} не скачана. Откройте настройки и нажмите «Скачать модели»."
        }
        return store.directory(id)
    }

    /**
     * The translator chosen in settings if it is downloaded; otherwise the standard 1.3B INT8 or any other
     * downloaded NLLB, so a deleted or unfinished model never leaves the app without translation.
     */
    private fun translatorId(): String {
        val store = downloads ?: return Variants.DEFAULT_TRANSLATOR
        val wanted = Variants.translator
        if (store.pack(wanted)?.kind == Variants.TRANSLATOR_KIND && store.isReady(wanted) && !isBroken(wanted)) return wanted
        if (store.isReady(Variants.DEFAULT_TRANSLATOR)) return Variants.DEFAULT_TRANSLATOR
        return store.ready(Variants.TRANSLATOR_KIND).firstOrNull { !isBroken(it.id) }?.id ?: Variants.DEFAULT_TRANSLATOR
    }

    // ---- Translators that closed the app while loading ----
    private val brokenModels by lazy { getSharedPreferences("broken-models", MODE_PRIVATE) }

    /** The files of [pack] as the catalog describes them: a new build of the model clears the mark. */
    private fun signature(pack: ModelDownloads.Pack) = pack.files.joinToString(",") { it.sha256 }

    private fun isBroken(id: String): Boolean {
        val pack = downloads?.pack(id) ?: return false
        return pack.optional && brokenModels.getString(id, null) == signature(pack)
    }

    /**
     * The previous process died while ONNX Runtime was loading a model (the marker survived it). If that
     * model belongs to an optional translator, mark the translator so it is never loaded on its own again;
     * the app then uses the standard 1.3B INT8. The settings show why and offer to try once more.
     */
    private fun recordCrashedLoad() {
        val marker = File(filesDir, LOADING_MARKER)
        if (!marker.isFile) return
        val path = runCatching { marker.readText().trim() }.getOrDefault("")
        marker.delete()
        val store = downloads ?: return
        val pack = store.packs().firstOrNull {
            it.kind == Variants.TRANSLATOR_KIND && it.optional && path.startsWith(store.directory(it.id).canonicalPath + File.separator)
        } ?: return
        Log.w("ShonaVoice", "Translator ${pack.id} closed the app while loading $path; it is turned off")
        brokenModels.edit().putString(pack.id, signature(pack)).apply()
    }

    private fun translatorLabel(id: String = translatorId()): String = downloads?.pack(id)?.title ?: "NLLB"

    private fun translator() = Nllb(pack(translatorId()))

    private fun gigaAm(): File = File(pack(Variants.RUSSIAN_ASR), "model.onnx")

    private fun recognizerLabel(lang: String) = if (lang == "rus") "GigaAM" else "MMS"

    private fun recognize(path: File, lang: String, recording: () -> FloatArray): String {
        if (lang != "rus") return MmsAsr(path).transcribe(lang, recording)
        val giga = gigaAm()
        // Load the recognizer while the microphone is still collecting, like MMS does.
        SherpaModels.warmGigaAm(giga)
        return SherpaModels.transcribeGigaAm(giga, recording())
    }

    private fun warmRecognizer(path: File, lang: String): Boolean =
        if (lang == "rus") SherpaModels.warmGigaAm(gigaAm()) else MmsAsr(path).warm(lang)

    private fun piperModel(voice: String): File = File(pack(voice), "model.onnx")

    private fun espeakData(): File = checkNotNull(downloads).file("espeak-ng-data")

    private fun warmVoice(path: File, lang: String): Boolean =
        if (lang == "rus") SherpaModels.warmPiper(piperModel(Variants.russianVoice), espeakData())
        else SpeechOutput.warm(path)

    /** Settings: Russian voices and the download state of the standard models. */
    internal fun variantsJson(): String {
        val store = downloads
        val voices = JSONArray()
        if (store != null) for (pack in store.packs()) {
            if (pack.kind != Variants.RUSSIAN_VOICE_KIND) continue
            voices.put(JSONObject().put("id", pack.id).put("name", pack.title).put("ready", store.isReady(pack.id)))
        }
        // One status for both lists: it checks every file of the catalog.
        val status = store?.statusJson() ?: JSONObject().put("packs", JSONArray())
        return JSONObject().put("defaultRuVoice", Variants.DEFAULT_RUSSIAN_VOICE)
            .put("translator", translatorLabel()).put("translatorId", translatorId())
            .put("translators", translatorsJson(status))
            .put("downloads", status)
            .put("ruVoices", voices).toString()
    }

    /** Every NLLB pack of the catalog, smallest first, with its download state. */
    private fun translatorsJson(status: JSONObject): JSONArray {
        val list = JSONArray()
        val packs = status.getJSONArray("packs")
        for (i in 0 until packs.length()) {
            val pack = JSONObject(packs.getJSONObject(i).toString())
            if (pack.getString("kind") != Variants.TRANSLATOR_KIND) continue
            if (isBroken(pack.getString("id"))) pack.put("broken", true)
            list.put(pack)
        }
        return JSONArray((0 until list.length()).map { list.getJSONObject(it) }.sortedBy { it.getLong("bytes") })
    }

    internal fun downloadAction(action: String, packId: String) {
        val store = downloads ?: return
        when (action) {
            "download-all" -> store.downloadAll()
            // One button for everything: the standard set, every translator and the AI editor.
            "download-everything" -> store.downloadEverything()
            "download" -> store.download(packId)
            // «Попробовать снова» for a translator that closed the app while loading.
            "unbreak" -> brokenModels.edit().remove(packId).apply()
            "cancel" -> store.cancel(packId)
            "delete" -> {
                // The AI editor's weights may be open; close them before the file goes.
                when {
                    packId == Variants.AI_EDITOR -> worker.execute { AiEditor.release(); store.delete(packId) }
                    // The standard translator stays: the first-launch screen would ask for it again.
                    packId == Variants.DEFAULT_TRANSLATOR -> Unit
                    store.pack(packId)?.kind == Variants.TRANSLATOR_KIND -> worker.execute {
                        val folder = store.directory(packId).canonicalPath + File.separator
                        ModelCache.evict { it.startsWith(folder) }
                        store.delete(packId)
                    }
                    else -> store.delete(packId)
                }
            }
        }
    }

    /** Translate one text directly and via English, reporting each result as it is ready. */
    internal fun compare(id: Int, text: String, from: String, to: String) {
        val op = newOperation(id) ?: return
        work(op, "compare") {
            require(text.codePointCount(0, text.length) <= 2000 && text.isNotBlank()) { "Введите от 1 до 2000 символов." }
            val src = language(from)
            val dst = language(to)
            models()
            val results = JSONArray()
            val translator = translator()
            run {
                for (via in listOf(false, true)) {
                    if (op.cancelled) throw InterruptedException()
                    ModelCache.takeLoadMillis()
                    val started = SystemClock.elapsedRealtime()
                    val item = JSONObject().put("modelId", translatorId()).put("model", translatorLabel())
                        .put("viaEnglish", via).put("route", Variants.routeLabel(src, dst, via))
                    try {
                        item.put("text", translator.translate(text, src, dst, beam = !fastTranslation, viaEnglish = via))
                    } catch (e: InterruptedException) {
                        throw e
                    } catch (e: Exception) {
                        item.put("error", e.localizedMessage?.lineSequence()?.firstOrNull()?.take(200) ?: "Ошибка перевода.")
                    } catch (e: OutOfMemoryError) {
                        ModelCache.clear()
                        item.put("error", "Недостаточно памяти для этой модели.")
                    }
                    item.put("ms", SystemClock.elapsedRealtime() - started).put("loadMs", ModelCache.takeLoadMillis())
                    results.put(item)
                    runOnUiThread { if (active === op) screen.send(op.id, "variant-result", item.toString()) }
                }
            }
            results.toString()
        }
    }

    /**
     * The same phrases through every downloaded translator: {from, to, phrases: [text], models?: [id]}.
     * Models run from the smallest to the largest. Before each one the previous translator is released, so
     * two large models never sit in memory together and every model's reading of its weights is measured
     * apart from the translation itself. Progress arrives as "model-step" {index, count, title, done, total},
     * each finished model as "model-result" {id, title, bytes, loadMs, ms, phraseMs, translations, error?}.
     */
    internal fun compareModels(id: Int, json: String) {
        val op = newOperation(id) ?: return
        work(op, "compare-models") {
            val request = JSONObject(json)
            val src = language(request.getString("from"))
            val dst = language(request.getString("to"))
            val phrases = strings(request.optJSONArray("phrases")).take(MAX_COMPARED_PHRASES)
            require(phrases.isNotEmpty()) { "В записи нет распознанных фраз." }
            models()
            val store = checkNotNull(downloads) { "Хранилище моделей недоступно." }
            val wanted = strings(request.optJSONArray("models")).toSet()
            val chosen = store.ready(Variants.TRANSLATOR_KIND)
                .filter { (wanted.isEmpty() || it.id in wanted) && !isBroken(it.id) }.sortedBy { it.bytes }
            require(chosen.isNotEmpty()) { "Нет скачанных моделей перевода. Скачайте их в настройках." }
            val via = Variants.viaEnglish(src, dst)
            val directories = store.ready(Variants.TRANSLATOR_KIND).map { store.directory(it.id).canonicalPath + File.separator }
            // The AI editor holds 2.4 GB outside the cache; free it so every translator gets the same memory.
            AiEditor.release()
            val results = JSONArray()
            for ((index, pack) in chosen.withIndex()) {
                if (op.cancelled) throw InterruptedException()
                fun step(done: Int) {
                    val info = JSONObject().put("index", index).put("count", chosen.size).put("title", pack.title)
                        .put("done", done).put("total", phrases.size).toString()
                    runOnUiThread { if (active === op) screen.send(op.id, "model-step", info) }
                }
                step(0)
                ModelCache.evict { key -> directories.any { key.startsWith(it) } }
                ModelCache.takeLoadMillis()
                val item = JSONObject().put("id", pack.id).put("title", pack.title).put("bytes", pack.bytes)
                val translations = JSONArray()
                val phraseMs = JSONArray()
                val started = SystemClock.elapsedRealtime()
                try {
                    val translator = Nllb(store.directory(pack.id))
                    for ((done, phrase) in phrases.withIndex()) {
                        if (op.cancelled) throw InterruptedException()
                        val from = SystemClock.elapsedRealtime()
                        val loadBefore = ModelCache.peekLoadMillis()
                        translations.put(translator.translate(phrase, src, dst, beam = !fastTranslation, viaEnglish = via))
                        phraseMs.put(SystemClock.elapsedRealtime() - from - (ModelCache.peekLoadMillis() - loadBefore))
                        step(done + 1)
                    }
                } catch (e: InterruptedException) {
                    throw e
                } catch (e: Exception) {
                    item.put("error", e.localizedMessage?.lineSequence()?.firstOrNull()?.take(200) ?: "Ошибка перевода.")
                } catch (e: OutOfMemoryError) {
                    ModelCache.clear()
                    item.put("error", "Недостаточно оперативной памяти для этой модели.")
                }
                val load = ModelCache.takeLoadMillis()
                item.put("loadMs", load).put("ms", SystemClock.elapsedRealtime() - started - load)
                    .put("phraseMs", phraseMs).put("translations", translations)
                results.put(item)
                runOnUiThread { if (active === op) screen.send(op.id, "model-result", item.toString()) }
            }
            // The chosen translator loads again with the next request; free the last compared one now.
            ModelCache.evict { key -> directories.any { key.startsWith(it) } }
            JSONObject().put("route", Variants.routeLabel(src, dst, via)).put("fast", fastTranslation)
                .put("models", results).toString()
        }
    }

    /**
     * Several different translations of one text, each reported as soon as it is ready: beam alternatives of
     * the usual route, then of the other route (direct or via English), then of the text written as a sentence.
     */
    internal fun translateVariants(id: Int, text: String, from: String, to: String) {
        val op = newOperation(id) ?: return
        work(op, "compare") {
            require(text.codePointCount(0, text.length) <= 2000 && text.isNotBlank()) { "Введите от 1 до 2000 символов." }
            val src = language(from)
            val dst = language(to)
            models()
            val translator = translator()
            val preferred = Variants.viaEnglish(src, dst)
            val seen = mutableSetOf<String>()
            val found = JSONArray()
            fun report(variants: List<String>, via: Boolean, note: String) {
                for (variant in variants) {
                    // Variants that differ only in punctuation or case are the same for the reader.
                    val key = variant.lowercase(java.util.Locale.ROOT).replace(Regex("[^\\p{L}\\p{N}]+"), " ").trim()
                    if (key.isEmpty() || !seen.add(key)) continue
                    val item = JSONObject().put("text", variant).put("viaEnglish", via)
                        .put("route", Variants.routeLabel(src, dst, via)).put("note", note).put("index", found.length())
                    found.put(item)
                    runOnUiThread { if (active === op) screen.send(op.id, "variant-result", item.toString()) }
                }
            }
            for (via in listOf(preferred, !preferred)) {
                if (op.cancelled) throw InterruptedException()
                report(translator.variants(text, src, dst, via), via, "")
            }
            // Recognized speech has no capital letter or final period; NLLB often translates a sentence better.
            val formal = sentence(text.trim())
            if (formal != text.trim() && !op.cancelled) report(translator.variants(formal, src, dst, preferred), preferred, "как предложение")
            JSONObject().put("count", found.length()).toString()
        }
    }

    internal fun translate(id: Int, text: String, from: String, to: String) {
        val op = newOperation(id) ?: return
        work(op, "translation") {
            require(text.codePointCount(0, text.length) <= 2000 && text.isNotBlank()) { "Введите от 1 до 2000 символов." }
            val src = language(from)
            val dst = language(to)
            models()
            val translator = translator()
            val via = Variants.viaEnglish(src, dst)
            val label = translatorLabel() + " · " + Variants.routeLabel(src, dst, via)
            runOnUiThread { if (active === op) screen.send(op.id, "variant", label) }
            translator.translate(text, src, dst, beam = !fastTranslation, viaEnglish = via)
        }
    }

    internal fun speak(id: Int, text: String, lang: String, voiceId: String = "") {
        player.stop() // The microphone or the voice would compete with a playing recording.
        val op = newOperation(id) ?: return
        val path = root()
        if (path == null) { end(op, "Хранилище приложения недоступно."); return }
        if (lang == "ru") {
            // Russian is spoken by Piper; [voiceId] previews another Piper voice from the settings.
            val voice = voiceId.takeIf { it.startsWith("piper-ru-") } ?: Variants.russianVoice
            val alive = {
                if (op.cancelled || active !== op) throw java.util.concurrent.CancellationException("Озвучивание остановлено.")
            }
            work(op, "tts") {
                require(text.isNotBlank() && text.length <= 12000) { "Не удалось озвучить текст такой длины." }
                SherpaModels.speakPiper(text, piperModel(voice), espeakData(), alive)
                ""
            }
            return
        }
        val engine = SpeechOutput(applicationContext, path)
        op.audio = engine
        work(op, "tts") {
            require(text.isNotBlank() && text.length <= 12000) { "Не удалось озвучить текст такой длины." }
            engine.speak(text, language(lang))
            ""
        }
    }

    internal fun record(id: Int, lang: String) {
        player.stop() // The microphone or the voice would compete with a playing recording.
        val op = newOperation(id) ?: return
        if (lang != "ru" && lang != "sn") { end(op, "Неизвестный язык записи."); return }
        op.inputLanguage = language(lang)
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            if (permissionOp == null) {
                permissionOp = op
                requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), MIC_PERMISSION)
            } else {
                end(op, "Подтвердите разрешение и снова нажмите микрофон.")
            }
        } else {
            beginRecording(op)
        }
    }

    override fun onRequestPermissionsResult(code: Int, permissions: Array<String>, results: IntArray) {
        super.onRequestPermissionsResult(code, permissions, results)
        if (code != MIC_PERMISSION) return
        val op = permissionOp
        permissionOp = null
        if (op == null || active !== op) return
        if (results.firstOrNull() == PackageManager.PERMISSION_GRANTED && foreground) {
            if (op.liveTarget != null) beginLive(op) else beginRecording(op)
        }
        else end(op, "Разрешите доступ к микрофону в настройках приложения.")
    }

    private fun beginRecording(op: Operation) {
        try {
            recorder.start(
                onStarted = { runOnUiThread { if (active === op && op.capturing) screen.send(op.id, "recording") } },
                onLimit = { runOnUiThread { if (active === op && op.capturing) finishRecording(op.id) } }
            )
            op.capturing = true
            // Load the language model while the microphone is collecting this turn.
            // Consume the complete recording only after manual release or the time limit.
            work(op, "record_and_asr") {
                recognize(models(), op.inputLanguage!!) {
                    val pcm = op.finishedRecording.get().invoke()
                    // Report recognition time without the time spent speaking.
                    op.measuredFrom = SystemClock.elapsedRealtime()
                    val clip = encodeWav(pcm)
                    runOnUiThread { if (active === op) screen.send(op.id, "audio", clip) }
                    // Keep the phrase with the other recordings, so it can be downloaded and shared.
                    recordings.saveClip(pcm, code(op.inputLanguage!!), "")?.let { saved ->
                        runOnUiThread { if (active === op) screen.send(op.id, "recording-saved", saved) }
                    }
                    // Warn when the speech is in the other language, before spending time on recognition.
                    if (pcm.size >= 16_000 * 3 / 2) {
                        languageEvent(spokenLanguage(pcm), op.inputLanguage!!)?.let { event ->
                            runOnUiThread { if (active === op) screen.send(op.id, "lang", event) }
                        }
                        SherpaModels.releaseLanguage()
                    }
                    pcm
                }.trim().let { fixRecognized(it, op.inputLanguage!!) }.also {
                    require(it.isNotBlank()) { "Не удалось разобрать речь. Повторите запись или введите текст." }
                }
            }
        } catch (e: Exception) {
            end(op, e.localizedMessage ?: "Не удалось открыть микрофон.")
        }
    }

    internal fun finishRecording(id: Int) {
        val op = active?.takeIf { it.id == id && it.inputLanguage != null } ?: return
        if (op.liveTarget != null) {
            val live = op.live
            if (live == null) end(op, "Непрерывный перевод остановлен.") else {
                live.stop()
                screen.send(id, "live-state", "stopping")
            }
            return
        }
        if (!op.capturing) {
            if (permissionOp === op) end(op, "После разрешения доступа нажмите микрофон ещё раз.")
            return
        }
        val capture = recorder.stopCapture()
        op.capturing = false
        screen.send(id, "finishing")
        op.finishedRecording.complete(capture)
    }

    /**
     * Hands-free translation: one tap keeps the microphone open, every phrase is recognized and
     * translated while the next one is being recorded, and each result is added to the journal.
     */
    internal fun live(id: Int, from: String, to: String) {
        player.stop() // The microphone or the voice would compete with a playing recording.
        val op = newOperation(id) ?: return
        val src = runCatching { language(from) }.getOrNull()
        val dst = runCatching { language(to) }.getOrNull()
        if (src == null || dst == null || src == dst) { end(op, "Неизвестное направление перевода."); return }
        op.inputLanguage = src
        op.liveTarget = dst
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            if (permissionOp == null) {
                permissionOp = op
                requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), MIC_PERMISSION)
            } else end(op, "Подтвердите разрешение и снова включите перевод.")
        } else beginLive(op)
    }

    private fun beginLive(op: Operation) {
        val path = try { models() } catch (e: Exception) { end(op, e.localizedMessage ?: "Модели недоступны."); return }
        val src = op.inputLanguage!!
        val dst = op.liveTarget!!
        val pending = AtomicInteger()
        val audio = getSystemService(AudioManager::class.java)
        val builtIn = audio.getDevices(AudioManager.GET_DEVICES_INPUTS).firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }
        val capture = LiveCapture(
            preferredInput = builtIn,
            onSegment = { pcm, marks, rate, start -> processSegment(op, path, src, dst, pcm, marks, rate, start, pending) },
            onOpened = { rate ->
                val writer = recordings.begin("live", code(src), code(dst), rate)
                op.writer = writer
                if (writer != null) runOnUiThread { if (active === op) screen.send(op.id, "live-recording", writer.id) }
            },
            onAudio = { frame -> op.writer?.write(frame) },
            onAudioEnd = {
                val writer = op.writer
                op.writer = null
                val saved = writer?.finish { put("phrases", op.phrases) }
                if (saved != null) runOnUiThread { if (!isDestroyed) screen.send(0, "recordings-changed", saved) }
            },
            onSpeech = { speaking ->
                runOnUiThread { if (active === op) screen.send(op.id, "live-state", if (speaking) "speech" else "listening") }
            },
            onClosed = { failure ->
                // Runs after the last chunk was queued; the worker finishes it first.
                worker.execute {
                    runOnUiThread {
                        if (failure != null) end(op, failure.localizedMessage ?: "Микрофон недоступен.")
                        else end(op, value = "")
                    }
                }
            }
        )
        op.live = capture
        capture.start()
        screen.send(op.id, "live-state", "listening")
        // Report how much of the current chunk is recorded, so a long talk visibly keeps going.
        val ticker = object : Runnable {
            override fun run() {
                if (active !== op || op.live !== capture) return
                screen.send(op.id, "live-chunk", "%.1f".format(java.util.Locale.ROOT, capture.chunkSeconds()))
                draft(op, path, src, dst, capture, pending)
                screen.postDelayed(this, 500)
            }
        }
        screen.postDelayed(ticker, 500)
        // Load the models while the first chunk is being spoken.
        worker.execute {
            runCatching {
                if (!op.cancelled) translator().warm(src, dst, beam = !fastTranslation)
                if (!op.cancelled) warmRecognizer(path, src)
            }
        }
    }

    /**
     * Phrases of a chunk for recognition: split at the pauses the segmenter marked, joined so each
     * piece holds 2.5 to 12 seconds. Short pieces lose context; long ones cost more per second.
     */
    private fun phrases(length: Int, marks: IntArray, rate: Int): List<IntRange> {
        val minimum = (2.5 * rate).toInt()
        val maximum = 12 * rate
        val pieces = mutableListOf<IntRange>()
        var start = 0
        for (mark in marks) {
            if (mark - start >= minimum && length - mark >= minimum) {
                pieces.add(start until mark)
                start = mark
            } else if (mark - start > maximum) {
                pieces.add(start until mark)
                start = mark
            }
        }
        pieces.add(start until length)
        return pieces
    }

    /**
     * While the speaker is still talking and nothing waits for translation, recognize the phrase so
     * far and show it, with a quick translation, as a draft. Phrases that are finished always come first.
     */
    private fun draft(op: Operation, path: File, src: String, dst: String, capture: LiveCapture, pending: AtomicInteger) {
        if (!liveDrafts || op.drafting || pending.get() > 0 || op.cancelled) return
        val (pcm, chunk) = capture.snapshot(1.5) ?: return
        val rate = capture.sampleRate
        if (rate <= 0) return
        val seconds = pcm.size.toDouble() / rate
        if (chunk == op.draftChunk && seconds - op.draftSeconds < 1.0) return
        op.drafting = true
        op.draftChunk = chunk
        op.draftSeconds = seconds
        fun current() = !op.cancelled && active === op && pending.get() == 0 && capture.phrasesDone() == chunk
        worker.execute {
            try {
                if (!current()) return@execute
                val audio = Resampler.to16k(pcm, pcm.size, rate)
                val raw = recognize(path, src) { audio }.trim()
                if (raw.isEmpty() || !SpeechFilter.plausible(raw, src, seconds) || !current()) return@execute
                val text = sentence(fixRecognized(raw, src))
                val event = JSONObject().put("chunk", chunk).put("source", text)
                runOnUiThread { if (active === op) screen.send(op.id, "live-draft", event.toString()) }
                if (!current()) return@execute
                // A quick single-candidate translation: the final one replaces it when the phrase ends.
                val translation = translator().translate(text, src, dst, beam = false, viaEnglish = Variants.viaEnglish(src, dst)).trim()
                if (translation.isEmpty() || capture.phrasesDone() != chunk || op.cancelled) return@execute
                event.put("translation", translation)
                runOnUiThread { if (active === op) screen.send(op.id, "live-draft", event.toString()) }
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
            } catch (e: Exception) {
                Log.w("ShonaVoice", "Draft skipped", e)
            } catch (e: OutOfMemoryError) {
                ModelCache.clear()
            } finally {
                runOnUiThread { op.drafting = false }
            }
        }
    }

    private fun processSegment(op: Operation, path: File, src: String, dst: String, pcm: ShortArray, marks: IntArray,
                               rate: Int, start: Long, pending: AtomicInteger) {
        val seq = op.phrases++
        // Where the phrase is in the saved recording; pauses inside it are shortened, so its length is approximate.
        val offsetMs = start * 1000 / rate
        val lengthMs = pcm.size * 1000L / rate
        val recording = op.writer?.id ?: ""
        pending.incrementAndGet()
        val placeholder = JSONObject().put("seq", seq).put("offsetMs", offsetMs).put("lengthMs", lengthMs)
            .put("seconds", pcm.size.toDouble() / rate).put("recording", recording)
            // Runs before the segmenter counts this chunk, so this is the number its drafts carried.
            .put("chunk", op.live?.phrasesDone() ?: -1)
        runOnUiThread {
            if (active === op) {
                screen.send(op.id, "live-queue", pending.get().toString())
                screen.send(op.id, "live-phrase", placeholder.toString())
            }
        }
        worker.execute {
            try {
                if (op.cancelled) return@execute
                ModelCache.takeLoadMillis()
                val started = SystemClock.elapsedRealtime()
                val audio = Resampler.to16k(pcm, pcm.size, rate)
                val seconds = audio.size / 16_000.0
                val scaled = marks.map { (it.toLong() * audio.size / pcm.size).toInt() }.toIntArray()
                // The first long phrases tell whether the speaker uses the chosen language.
                if (op.languageChecks < LANGUAGE_CHECKS && seconds >= 2.5) {
                    op.languageChecks++
                    languageEvent(spokenLanguage(audio), src, seq)?.let { event ->
                        runOnUiThread { if (active === op) screen.send(op.id, "live-lang", event) }
                    }
                    if (op.languageChecks >= LANGUAGE_CHECKS) SherpaModels.releaseLanguage()
                }
                // Recognize phrase by phrase: the recognizer trims each one and its output keeps the phrase breaks.
                val texts = phrases(audio.size, scaled, 16_000).mapNotNull { range ->
                    if (op.cancelled) return@execute
                    val piece = audio.copyOfRange(range.first, range.last + 1)
                    val raw = recognize(path, src) { piece }.trim()
                    // Noise, breathing and echo produce short letter salad; it is not worth translating.
                    if (raw.isEmpty() || !SpeechFilter.plausible(raw, src, piece.size / 16_000.0)) null
                    else fixRecognized(raw, src)
                }
                val recognized = SystemClock.elapsedRealtime()
                if (texts.isEmpty() || op.cancelled) {
                    // Noise or breathing: take the placeholder away.
                    runOnUiThread { if (active === op) screen.send(op.id, "live-drop", seq.toString()) }
                    return@execute
                }
                // The recognizer gives no punctuation. Each phrase ends at a pause, so it becomes a sentence:
                // run-on input makes the translator merge or skip whole phrases.
                val sentences = texts.map(::sentence)
                val via = Variants.viaEnglish(src, dst)
                val variant = translatorLabel() + " · " + Variants.routeLabel(src, dst, via) + " · " + recognizerLabel(src)
                val text = sentences.joinToString(" ")
                // The recognized text shows at once; the translation follows sentence by sentence.
                val heard = JSONObject().put("seq", seq).put("source", text)
                runOnUiThread { if (active === op) screen.send(op.id, "live-source", heard.toString()) }
                val translator = translator()
                val parts = mutableListOf<String>()
                for (sentence in sentences) {
                    if (op.cancelled) return@execute
                    parts.add(translator.translate(sentence, src, dst, beam = !fastTranslation, viaEnglish = via).trim())
                    if (parts.size < sentences.size) {
                        val partial = JSONObject().put("seq", seq).put("source", text).put("translation", parts.joinToString(" "))
                        runOnUiThread { if (active === op) screen.send(op.id, "live-source", partial.toString()) }
                    }
                }
                val translation = parts.joinToString(" ")
                val done = SystemClock.elapsedRealtime()
                val at = System.currentTimeMillis()
                journal.add(at, code(src), code(dst), text, translation, "live", variant, recording, offsetMs, lengthMs)
                val event = JSONObject().put("seq", seq).put("source", text).put("translation", translation).put("at", at)
                    .put("variant", variant).put("recording", recording).put("offsetMs", offsetMs).put("lengthMs", lengthMs)
                    .put("seconds", seconds).put("asrMs", recognized - started)
                    .put("mtMs", done - recognized).put("loadMs", ModelCache.takeLoadMillis())
                runOnUiThread { if (active === op) screen.send(op.id, "live", event.toString()) }
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
            } catch (e: Exception) {
                val text = e.localizedMessage?.lineSequence()?.firstOrNull()?.take(200) ?: "Фрагмент не обработан."
                val event = JSONObject().put("seq", seq).put("error", text).toString()
                runOnUiThread { if (active === op) screen.send(op.id, "live-error", event) }
            } catch (e: OutOfMemoryError) {
                ModelCache.clear()
                val event = JSONObject().put("seq", seq).put("error", "Недостаточно памяти для фрагмента.").toString()
                runOnUiThread { if (active === op) screen.send(op.id, "live-error", event) }
            } finally {
                val left = pending.decrementAndGet()
                runOnUiThread { if (active === op) screen.send(op.id, "live-queue", left.toString()) }
            }
        }
    }

    private fun fixRecognized(raw: String, lang: String): String = when (lang) {
        "rus" -> SpeechFilter.fixRussian(raw)
        "sna" -> SpeechFilter.fixShona(raw)
        else -> raw
    }

    /** A recognized phrase as a sentence: capital first letter and a final period. */
    private fun sentence(text: String): String {
        val trimmed = text.trim().replaceFirstChar { it.uppercase() }
        return if (trimmed.isEmpty() || trimmed.last() in ".!?…") trimmed else "$trimmed."
    }

    private fun code(lang: String) = if (lang == "rus") "ru" else "sn"

    // ---- Saved recordings ----

    /**
     * Translates a saved talk again from its audio, start to end. Unlike live translation no sound
     * is skipped: the recording is cut into pieces of 7 to 12 seconds at the quietest moments, and
     * only near-silent pieces are left out. The talk's journal entries are replaced when it finishes.
     */
    internal fun retranslate(id: Int, recording: String, from: String) {
        val op = newOperation(id) ?: return
        player.stop()
        work(op, "retranslate") {
            val meta = checkNotNull(recordings.meta(recording)) { "Запись не найдена." }
            val file = checkNotNull(recordings.file(recording)) { "Файл записи не найден." }
            // [from] fixes a talk recorded with the wrong direction; the new direction is saved with it.
            if (from == "ru" || from == "sn") recordings.setDirection(recording, from, if (from == "ru") "sn" else "ru")
            val fixed = checkNotNull(recordings.meta(recording))
            val src = language(fixed.optString("from").ifBlank { "sn" })
            val dst = language(fixed.optString("to").ifBlank { if (src == "sna") "ru" else "sn" })
            require(src != dst) { "У записи нет направления перевода." }
            val path = models()
            val via = Variants.viaEnglish(src, dst)
            val variant = translatorLabel() + " · " + Variants.routeLabel(src, dst, via) + " · " +
                recognizerLabel(src) + " · по записи"
            val totalMs = meta.optLong("ms")
            // A voice phrase stays a voice phrase in the journal; a talk keeps its phrases grouped.
            val mode = if (meta.optString("mode") == "voice") "voice" else "live"
            val startedAt = meta.optLong("at", System.currentTimeMillis())
            val entries = mutableListOf<JSONObject>()
            var window = ShortArray(0)
            var filled = 0
            var windowRate = 0
            var consumed = 0L // Samples before the window, at the file's rate.
            fun piece(pcm: ShortArray, count: Int, rate: Int, startSample: Long) {
                if (op.cancelled) throw InterruptedException()
                val offsetMs = startSample * 1000 / rate
                val lengthMs = count * 1000L / rate
                runOnUiThread {
                    if (active === op) screen.send(op.id, "re-progress",
                        JSONObject().put("ms", offsetMs + lengthMs).put("total", totalMs).put("phrases", entries.size).toString())
                }
                // Near-silent pieces (below -60 dBFS) hold nothing to recognize.
                var energy = 0.0
                for (i in 0 until count) energy += pcm[i].toDouble() * pcm[i]
                if (count == 0 || 10 * kotlin.math.log10(energy / count / (32768.0 * 32768.0) + 1e-12) < -60) return
                val audio = Resampler.to16k(pcm, count, rate)
                val raw = recognize(path, src) { audio }.trim()
                if (raw.isEmpty() || !SpeechFilter.plausible(raw, src, audio.size / 16_000.0)) return
                val text = sentence(fixRecognized(raw, src))
                val translation = translator().translate(text, src, dst, beam = !fastTranslation, viaEnglish = via).trim()
                if (translation.isEmpty()) return
                val entry = JSONObject().put("at", startedAt + offsetMs).put("from", code(src)).put("to", code(dst))
                    .put("source", text).put("translation", translation).put("mode", mode).put("variant", variant)
                    .put("recording", recording).put("offsetMs", offsetMs).put("lengthMs", lengthMs)
                entries.add(entry)
                runOnUiThread { if (active === op) screen.send(op.id, "re-phrase", entry.toString()) }
            }
            /** Cuts the window at the middle of the quietest 240 ms breath pause between 7 and 15 seconds. */
            fun cut(rate: Int): Int {
                val frame = (rate / 50).coerceAtLeast(1)
                val span = 12 * frame // 240 ms avoids cutting inside 20 ms stop-consonant closures
                if (filled <= 7 * rate + span) return filled
                var best = filled
                var bestEnergy = Double.MAX_VALUE
                var at = 7 * rate
                while (at + span <= filled) {
                    var mean = 0.0
                    for (i in at until at + span) mean += window[i]
                    mean /= span
                    var e = 0.0
                    for (i in at until at + span) {
                        val d = window[i] - mean
                        e += d * d
                    }
                    if (e < bestEnergy) { bestEnergy = e; best = at + span / 2 }
                    at += frame
                }
                return best
            }
            Recordings.decode(file) { block, count, rate ->
                if (op.cancelled) return@decode false
                if (windowRate == 0) { windowRate = rate; window = ShortArray(16 * rate) }
                var used = 0
                while (used < count) {
                    val take = minOf(count - used, window.size - filled)
                    System.arraycopy(block, used, window, filled, take)
                    filled += take
                    used += take
                    if (filled >= 15 * rate) {
                        val at = cut(rate)
                        piece(window, at, rate, consumed)
                        System.arraycopy(window, at, window, 0, filled - at)
                        filled -= at
                        consumed += at
                    }
                }
                true
            }
            if (op.cancelled) throw InterruptedException()
            if (windowRate > 0 && filled > windowRate / 2) piece(window, filled, windowRate, consumed)
            check(entries.isNotEmpty()) { "В записи не удалось разобрать речь." }
            journal.replaceRecording(recording, entries)
            JSONObject().put("phrases", entries.size).toString()
        }
    }

    /**
     * Hears one phrase of a saved recording again ([fromMs] to [toMs]) and reports every different
     * reading with its translation, each as soon as it is ready. A recognizer has no second opinion of
     * its own, so it hears the phrase a little slower and faster as well; MMS also gives its other
     * search paths and readings with a weaker or stronger Shona letter model.
     */
    internal fun rehear(id: Int, recording: String, fromMs: Long, toMs: Long, from: String, to: String) {
        val op = newOperation(id) ?: return
        work(op, "rehear") {
            val file = checkNotNull(recordings.file(recording)) { "Файл записи не найден." }
            val src = language(from)
            val dst = language(to)
            require(src != dst) { "У фразы нет направления перевода." }
            val path = models()
            val audio = clip(file, fromMs, toMs)
            require(audio.size >= 8_000) { "Фраза слишком короткая, чтобы расслышать её заново." }
            val seconds = audio.size / 16_000.0
            val translator = translator()
            val via = Variants.viaEnglish(src, dst)
            val seen = mutableSetOf<String>()
            var count = 0
            fun offer(raw: String, label: String) {
                if (op.cancelled) throw InterruptedException()
                val heard = raw.trim()
                if (heard.isEmpty() || !SpeechFilter.plausible(heard, src, seconds)) return
                val text = sentence(fixRecognized(heard, src))
                val key = text.lowercase(java.util.Locale.ROOT).replace(Regex("[^\\p{L}\\p{N}]+"), " ").trim()
                if (key.isEmpty() || !seen.add(key)) return
                val translation = translator.translate(text, src, dst, beam = !fastTranslation, viaEnglish = via).trim()
                if (translation.isEmpty() || op.cancelled) return
                val item = JSONObject().put("source", text).put("translation", translation).put("label", label)
                    .put("variant", translatorLabel() + " · " + Variants.routeLabel(src, dst, via) + " · " + label)
                    .put("index", count++)
                runOnUiThread { if (active === op) screen.send(op.id, "rehear-result", item.toString()) }
            }
            val mms = MmsAsr(path)
            if (src == "rus") {
                val label = recognizerLabel(src)
                offer(recognize(path, src) { audio }, label)
                for ((factor, name) in SPEEDS) offer(recognize(path, src) { Resampler.stretch(audio, factor) }, "$label, $name")
                if (mms.has(src)) for (text in mms.alternatives(src, audio, 2)) offer(text, "MMS")
            } else {
                for (text in mms.alternatives(src, audio)) offer(text, "MMS")
                for ((factor, name) in SPEEDS.take(2)) offer(mms.transcribe(src) { Resampler.stretch(audio, factor) }, "MMS, $name")
            }
            check(count > 0) { "Не удалось расслышать речь в этом месте записи." }
            JSONObject().put("count", count).toString()
        }
    }

    /** Audio of a saved recording from [fromMs] to [toMs] (at most 30 s), at 16 kHz. */
    private fun clip(file: File, fromMs: Long, toMs: Long): FloatArray {
        val start = fromMs.coerceAtLeast(0)
        val end = if (toMs > start) minOf(toMs, start + 30_000) else start + 30_000
        var out = ShortArray(0)
        var filled = 0
        var clipRate = 0
        Recordings.decodeFrom(file, start) { block, count, rate, startUs ->
            if (Thread.currentThread().isInterrupted) throw InterruptedException()
            if (clipRate == 0) {
                clipRate = rate
                out = ShortArray(((end - start) * rate / 1000).toInt())
            }
            val blockStart = startUs * rate / 1_000_000
            val first = start * rate / 1000
            val last = end * rate / 1000
            for (i in 0 until count) {
                val at = blockStart + i
                if (at < first) continue
                if (at >= last || filled >= out.size) return@decodeFrom false
                out[filled++] = block[i]
            }
            true
        }
        return if (clipRate == 0) FloatArray(0) else Resampler.to16k(out, filled, clipRate)
    }

    // ---- The AI editor ----

    private fun aiModel(): File = File(pack(Variants.AI_EDITOR), Variants.AI_EDITOR_FILE)

    private fun strings(array: org.json.JSONArray?): List<String> =
        if (array == null) emptyList() else (0 until array.length()).map { array.optString(it).trim() }.filter { it.isNotEmpty() }

    private fun aiLabel(src: String) = Variants.AI_EDITOR_LABEL + " · " + if (src == "sna") "правка английского" else "через английский"

    /**
     * A better translation of one phrase: {from, to, text, alternatives?, context?, spoken?}. From Shona the editor
     * reads NLLB's English readings of the text (and of other recognitions of the same speech) and writes the
     * English the speaker most likely meant; from Russian it rewrites the text as clear English. NLLB translates
     * that English. Steps are reported as "ai-step"; the result is {translation, english, variant}.
     */
    internal fun aiImprove(id: Int, json: String) {
        val op = newOperation(id) ?: return
        work(op, "ai") {
            val request = JSONObject(json)
            val src = language(request.getString("from"))
            val dst = language(request.getString("to"))
            val text = request.getString("text").trim()
            require(text.isNotEmpty() && text.codePointCount(0, text.length) <= 2000) { "Введите от 1 до 2000 символов." }
            val alternatives = strings(request.optJSONArray("alternatives")).filter { it != text }.take(3)
            val context = strings(request.optJSONArray("context")).takeLast(4)
            val spoken = request.optBoolean("spoken", false)
            models()
            val model = aiModel()
            val translator = translator()
            fun step(name: String) = runOnUiThread { if (active === op) screen.send(op.id, "ai-step", name) }
            val prompt = if (src == "sna") {
                step("english")
                val readings = (translator.englishOptions(text, src) +
                    alternatives.flatMap { translator.englishOptions(it, src).take(1) }).distinct().take(5)
                AiEditor.fromShona(readings, context, spoken)
            } else AiEditor.fromRussian(text, alternatives, context, spoken)
            if (op.cancelled) throw InterruptedException()
            step("thinking")
            val english = AiEditor.clean(AiEditor.ask(model, File(cacheDir, "litertlm"), prompt))
            AiEditor.releaseIfTight()
            check(english.isNotBlank()) { "ИИ-помощник не предложил перевод." }
            if (op.cancelled) throw InterruptedException()
            step("translating")
            val translation = translator.fromEnglish(english, dst).trim()
            check(translation.isNotBlank()) { "Модель вернула пустой перевод." }
            JSONObject().put("translation", translation).put("english", english).put("variant", aiLabel(src)).toString()
        }
    }

    /**
     * The most sensible of several variants: {from, to, candidates: [{source, translation}], context?}. Shona
     * candidates are judged through their English back-translations. The result is {index, answer}.
     */
    internal fun aiPick(id: Int, json: String) {
        val op = newOperation(id) ?: return
        work(op, "ai") {
            val request = JSONObject(json)
            val src = language(request.getString("from"))
            val dst = language(request.getString("to"))
            val list = request.getJSONArray("candidates")
            val candidates = (0 until minOf(list.length(), 8)).map {
                val item = list.getJSONObject(it)
                item.optString("source").trim() to item.optString("translation").trim()
            }
            require(candidates.size >= 2) { "Нужно хотя бы два варианта." }
            val context = strings(request.optJSONArray("context")).takeLast(4)
            models()
            val model = aiModel()
            fun step(name: String) = runOnUiThread { if (active === op) screen.send(op.id, "ai-step", name) }
            val back = if (dst == "sna") {
                step("english")
                val translator = translator()
                candidates.map { (_, translation) ->
                    if (op.cancelled) throw InterruptedException()
                    translator.englishOptions(translation, dst).firstOrNull().orEmpty()
                }
            } else null
            step("thinking")
            val answer = AiEditor.ask(model, File(cacheDir, "litertlm"), AiEditor.pick(candidates, back, context))
            AiEditor.releaseIfTight()
            val index = Regex("\\d+").find(answer)?.value?.toIntOrNull()?.minus(1)?.takeIf { it in candidates.indices }
                ?: error("ИИ-помощник не смог выбрать вариант.")
            JSONObject().put("index", index).put("answer", answer.take(200)).toString()
        }
    }

    /**
     * Every phrase of a saved talk edited by the AI editor, each with the phrases before it as context.
     * The work runs in three passes, so NLLB and the editor swap places at most twice on phones with
     * little RAM. Each new translation replaces the phrase's journal entry and is reported as "ai-phrase".
     */
    internal fun aiRecording(id: Int, recording: String) {
        val op = newOperation(id) ?: return
        player.stop()
        work(op, "ai-recording") {
            val all = journal.read(Int.MAX_VALUE)
            val entries = (0 until all.length()).map { all.getJSONObject(it) }
                .filter { it.optString("recording") == recording && it.optString("source").isNotBlank() }
                .sortedWith(compareBy({ it.optLong("offsetMs", 0) }, { it.optLong("at") }))
            check(entries.isNotEmpty()) { "У записи нет переведённых фраз." }
            val src = language(entries.first().optString("from"))
            val dst = language(entries.first().optString("to"))
            models()
            val model = aiModel()
            val translator = translator()
            fun progress(stage: String, done: Int) = runOnUiThread {
                if (active === op) screen.send(op.id, "ai-progress",
                    JSONObject().put("stage", stage).put("done", done).put("total", entries.size).toString())
            }
            // 1. NLLB's English readings of every Shona phrase.
            val readings = if (src == "sna") entries.mapIndexed { i, e ->
                if (op.cancelled) throw InterruptedException()
                progress("english", i)
                translator.englishOptions(e.optString("source"), src)
            } else null
            // 2. The editor, phrase by phrase; the English it already wrote is the context for the next phrase.
            val english = mutableListOf<String>()
            entries.forEachIndexed { i, e ->
                if (op.cancelled) throw InterruptedException()
                progress("thinking", i)
                val context = if (src == "sna") english.takeLast(3)
                    else entries.subList(maxOf(0, i - 3), i).map { it.optString("source") }
                val prompt = if (readings != null) AiEditor.fromShona(readings[i], context, true)
                    else AiEditor.fromRussian(e.optString("source"), emptyList(), context, true)
                val answer = runCatching { AiEditor.clean(AiEditor.ask(model, File(cacheDir, "litertlm"), prompt)) }.getOrElse { error ->
                    if (op.cancelled || error is InterruptedException) throw InterruptedException()
                    throw error
                }
                english.add(answer.ifBlank { readings?.get(i)?.firstOrNull().orEmpty() })
            }
            AiEditor.releaseIfTight()
            // 3. NLLB translates the edited English; each phrase is saved as soon as it is ready.
            var changed = 0
            entries.forEachIndexed { i, e ->
                if (op.cancelled) throw InterruptedException()
                progress("translating", i)
                if (english[i].isBlank()) return@forEachIndexed
                val translation = translator.fromEnglish(english[i], dst).trim()
                if (translation.isEmpty()) return@forEachIndexed
                val choice = JSONObject().put("from", e.optString("from")).put("to", e.optString("to")).put("recording", recording)
                    .put("oldSource", e.optString("source")).put("source", e.optString("source"))
                    .put("translation", translation).put("variant", aiLabel(src))
                if (e.has("offsetMs")) choice.put("offsetMs", e.optLong("offsetMs"))
                journal.replacePhrase(choice)
                changed++
                val event = JSONObject().put("offsetMs", e.optLong("offsetMs", -1)).put("translation", translation).put("english", english[i])
                runOnUiThread { if (active === op) screen.send(op.id, "ai-phrase", event.toString()) }
            }
            JSONObject().put("phrases", changed).toString()
        }
    }

    internal fun recordingsJson(): String {
        val store = recordings
        return JSONObject().put("items", store.list()).put("bytes", store.totalBytes()).toString()
    }

    internal fun seekRecording(id: String, ms: Long) {
        if (player.loaded(id)) player.seek(ms) else playRecording(id, "all:$id", ms, 0)
    }

    /** Whisper tiny's language for [audio16k], or "" when its model is not downloaded or fails. */
    private fun spokenLanguage(audio16k: FloatArray): String {
        val store = downloads ?: return ""
        if (!store.isReady(Variants.LANGUAGE_ID)) return ""
        return try {
            SherpaModels.spokenLanguage(store.directory(Variants.LANGUAGE_ID), audio16k)
        } catch (e: Exception) {
            Log.w("ShonaVoice", "Language identification skipped", e)
            ""
        } catch (e: LinkageError) {
            ""
        }
    }

    /** Event for the page: the language heard and whether it differs from the chosen source. */
    private fun languageEvent(code: String, src: String, seq: Int = -1): String? {
        if (code.isEmpty()) return null
        val russian = SherpaModels.isRussian(code)
        return JSONObject().put("seq", seq).put("code", code).put("heard", if (russian) "ru" else "sn")
            .put("mismatch", russian != (src == "rus")).toString()
    }

    internal fun retranscribe(id: Int, recording: String, lang: String) {
        val op = newOperation(id) ?: return
        work(op, "record_and_asr") {
            val file = checkNotNull(recordings.file(recording)) { "Запись не найдена." }
            val src = language(lang)
            val chunks = mutableListOf<FloatArray>()
            Recordings.decode(file) { block, count, rate -> chunks.add(Resampler.to16k(block, count, rate)); true }
            val audio = FloatArray(chunks.sumOf { it.size })
            var at = 0
            for (c in chunks) { System.arraycopy(c, 0, audio, at, c.size); at += c.size }
            recordings.setDirection(recording, lang, if (lang == "ru") "sn" else "ru")
            recognize(models(), src) { audio }.trim().let { fixRecognized(it, src) }.also {
                require(it.isNotBlank()) { "Не удалось разобрать речь в записи." }
            }
        }
    }

    internal fun playRecording(id: String, key: String, fromMs: Long, toMs: Long) {
        val file = recordings.file(id)
        if (file == null) {
            screen.send(0, "playback", JSONObject().put("state", "stopped").put("id", id).put("key", key)
                .put("error", "Запись удалена.").toString())
            return
        }
        player.play(file, id, key, fromMs, toMs)
    }

    private fun recordingName(id: String, file: File) = "ShonaVoice-$id." + file.extension

    /** Opens the Android share sheet with the audio file and, if given, the text of the talk. */
    internal fun shareRecording(id: String, text: String) {
        val file = recordings.file(id) ?: return
        val uri = android.net.Uri.parse("content://$packageName.recordings/${file.name}")
        val intent = android.content.Intent(android.content.Intent.ACTION_SEND)
            .setType(if (file.extension == "m4a") "audio/mp4" else "audio/wav")
            .putExtra(android.content.Intent.EXTRA_STREAM, uri)
            .putExtra(android.content.Intent.EXTRA_SUBJECT, "Запись Shona Voice $id")
            .addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
        if (text.isNotBlank()) intent.putExtra(android.content.Intent.EXTRA_TEXT, text.take(100_000))
        intent.clipData = android.content.ClipData.newRawUri("", uri)
        try {
            startActivity(android.content.Intent.createChooser(intent, "Отправить запись"))
        } catch (e: Exception) {
            screen.send(0, "recordings-message", "Нет приложения, чтобы отправить запись.")
        }
    }

    /** Copies the audio (and the text of the talk, if given) to Downloads/ShonaVoice. Returns a message. */
    internal fun downloadRecording(id: String, text: String): String {
        val file = recordings.file(id) ?: return "Запись не найдена."
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            runOnUiThread { shareRecording(id, text) }
            return "Выберите, куда сохранить запись."
        }
        return try {
            val name = recordingName(id, file)
            saveToDownloads(name, if (file.extension == "m4a") "audio/mp4" else "audio/wav") { out ->
                file.inputStream().use { it.copyTo(out) }
            }
            if (text.isNotBlank()) {
                saveToDownloads(name.substringBeforeLast('.') + ".txt", "text/plain") { it.write(text.toByteArray(Charsets.UTF_8)) }
            }
            "Сохранено в «Загрузки/ShonaVoice»: $name" + if (text.isNotBlank()) " и текст разговора." else "."
        } catch (e: Exception) {
            "Не удалось сохранить запись: " + (e.localizedMessage ?: "ошибка хранилища.")
        }
    }

    @android.annotation.TargetApi(Build.VERSION_CODES.Q)
    private fun saveToDownloads(name: String, mime: String, write: (java.io.OutputStream) -> Unit) {
        val values = android.content.ContentValues().apply {
            put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(android.provider.MediaStore.MediaColumns.MIME_TYPE, mime)
            put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH, "Download/ShonaVoice")
        }
        val uri = checkNotNull(contentResolver.insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, values))
        try {
            checkNotNull(contentResolver.openOutputStream(uri)).use(write)
        } catch (e: Exception) {
            contentResolver.delete(uri, null, null)
            throw e
        }
    }

    /** Saves the journal as a text file in Downloads/ShonaVoice. Returns a message for the user. */
    internal fun exportJournal(): String {
        val text = journal.exportText()
        val name = "ShonaVoice-journal-" + java.text.SimpleDateFormat("yyyy-MM-dd-HHmm", java.util.Locale.ROOT)
            .format(java.util.Date()) + ".txt"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            return try {
                val values = android.content.ContentValues().apply {
                    put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME, name)
                    put(android.provider.MediaStore.MediaColumns.MIME_TYPE, "text/plain")
                    put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH, "Download/ShonaVoice")
                }
                val uri = checkNotNull(contentResolver.insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, values))
                checkNotNull(contentResolver.openOutputStream(uri)).use { it.write(text.toByteArray(Charsets.UTF_8)) }
                "Журнал сохранён: Загрузки/ShonaVoice/$name"
            } catch (e: Exception) {
                shareText(text)
                "Не удалось сохранить файл, открываю «Поделиться»."
            }
        }
        shareText(text)
        return "Выберите, куда отправить журнал."
    }

    private fun shareText(text: String) = runOnUiThread {
        val intent = android.content.Intent(android.content.Intent.ACTION_SEND).setType("text/plain")
            .putExtra(android.content.Intent.EXTRA_SUBJECT, "Журнал переводов Shona Voice")
            .putExtra(android.content.Intent.EXTRA_TEXT, text.take(400_000))
        startActivity(android.content.Intent.createChooser(intent, "Журнал переводов"))
    }

    /** In-memory preview of the resampled recording. The recognizer additionally trims long silence at its ends. */
    private fun encodeWav(samples: FloatArray): String {
        val size = samples.size * 2
        val wav = ByteBuffer.allocate(44 + size).order(ByteOrder.LITTLE_ENDIAN)
        fun tag(s: String) { wav.put(s.toByteArray(Charsets.US_ASCII)) }
        tag("RIFF"); wav.putInt(36 + size); tag("WAVE"); tag("fmt ")
        wav.putInt(16); wav.putShort(1); wav.putShort(1); wav.putInt(16000); wav.putInt(32000)
        wav.putShort(2); wav.putShort(16); tag("data"); wav.putInt(size)
        for (sample in samples) wav.putShort((sample.coerceIn(-1f, 1f) * 32768f).roundToInt()
            .coerceIn(-32768, 32767).toShort())
        return Base64.encodeToString(wav.array(), Base64.NO_WRAP)
    }
}
