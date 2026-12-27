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
    // Voice choices and model downloads.
    @JavascriptInterface fun setVariants(json: String) = runCatching { Variants.update(JSONObject(json)) }.isSuccess
    @JavascriptInterface fun variants(): String = activity.variantsJson()
    @JavascriptInterface fun downloadAction(action: String, packId: String) =
        activity.runOnUiThread { activity.downloadAction(action, packId) }
    @JavascriptInterface fun translateVariants(id: Int, text: String, from: String, to: String) =
        activity.runOnUiThread { activity.translateVariants(id, text, from, to) }
    @JavascriptInterface fun journalChoose(json: String) = runCatching { activity.journal.choose(JSONObject(json)) }.isSuccess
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
    /** Recognize a saved voice phrase again in the other language, after a wrong direction. */
    @JavascriptInterface fun retranscribe(id: Int, recording: String, lang: String) =
        activity.runOnUiThread { activity.retranscribe(id, recording, lang) }
    /** User-defined names and replacement rules applied after ASR and before translation. */
    @JavascriptInterface fun glossaryRead(): String = activity.readGlossary()
    @JavascriptInterface fun glossarySave(text: String): Int = activity.saveGlossary(text)
    /** Smart Shonglish auto-pivot toggle and optional Gemini online boost. */
    @JavascriptInterface fun setAutoPivot(enabled: Boolean) { Variants.autoPivotShonglish = enabled }
    @JavascriptInterface fun onlineStatus(): String = activity.onlineStatusJson()
    @JavascriptInterface fun onlineSaveKey(key: String): String = activity.saveOnlineKey(key)
    @JavascriptInterface fun setAutoOnline(enabled: Boolean) { MainActivity.autoOnline = enabled }
    @JavascriptInterface fun enhanceOnline(id: Int, text: String, from: String, to: String, recording: String) =
        activity.runOnUiThread { activity.enhanceOnline(id, text, from, to, recording) }
    @JavascriptInterface fun retranslateOnline(id: Int, recording: String, from: String) =
        activity.runOnUiThread { activity.retranslateOnline(id, recording, from) }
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
        // User requests waiting for the worker. Background preparation yields to them between models.
        private val waiting = AtomicInteger()
        private var preparing = false // Read and written on the UI thread.
        /** One translation candidate instead of three into Shona. Set from the settings screen. */
        @Volatile var fastTranslation = false
        /** Show what is being said, and its rough translation, before the phrase ends. */
        @Volatile var liveDrafts = true
        /** Optional: when true and a Gemini key + internet are present, translate() tries Gemini first. */
        @Volatile var autoOnline = false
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
        SpeechFilter.setGlossary(readGlossary())
        // Android 8.0 exposes dark navigation icons through View; the theme attribute arrived in 8.1.
        if (Build.VERSION.SDK_INT == Build.VERSION_CODES.O) {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = window.decorView.systemUiVisibility or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        }
        val memory = getSystemService(ActivityManager::class.java)
        ModelCache.budgetBytes = ModelCache.budgetFor(ActivityManager.MemoryInfo().also { memory.getMemoryInfo(it) }.totalMem)
        ModelCache.memoryLow = { ActivityManager.MemoryInfo().also { memory.getMemoryInfo(it) }.lowMemory }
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
            worker.execute { SherpaModels.clear() }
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
            SherpaModels.clear()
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

    private fun translatorId(): String = Variants.DEFAULT_TRANSLATOR

    private fun translatorLabel(id: String = translatorId()): String = downloads?.pack(id)?.title ?: "NLLB 1.3B · INT8 (v5)"

    private fun translator() = Nllb(pack(translatorId()))

    private fun gigaAm(): File = File(pack(Variants.RUSSIAN_ASR), "model.onnx")

    private fun omniShonaModel(): File? {
        val store = downloads ?: return null
        if (!store.isReady(Variants.SHONA_ASR_OMNI)) return null
        val dir = store.directory(Variants.SHONA_ASR_OMNI)
        val model = File(dir, "model.int8.onnx")
        val tokens = File(dir, "tokens.txt")
        return if (model.isFile && tokens.isFile) model else null
    }

    private fun recognizerLabel(lang: String) = when {
        lang == "rus" -> "GigaAM"
        omniShonaModel() != null -> "OmniASR"
        else -> "MMS"
    }

    private fun recognize(path: File, lang: String, recording: () -> FloatArray): String {
        if (lang == "rus") {
            val giga = gigaAm()
            // Load the recognizer while the microphone is still collecting, like MMS does.
            SherpaModels.warmGigaAm(giga)
            return SherpaModels.transcribeGigaAm(giga, recording())
        }
        val omni = omniShonaModel()
        if (omni != null) {
            SherpaModels.warmOmnilingual(omni)
            return SherpaModels.transcribeOmnilingual(omni, recording())
        }
        return MmsAsr(path).transcribe(lang, recording)
    }

    private fun warmRecognizer(path: File, lang: String): Boolean = when {
        lang == "rus" -> SherpaModels.warmGigaAm(gigaAm())
        else -> omniShonaModel()?.let { SherpaModels.warmOmnilingual(it) } ?: MmsAsr(path).warm(lang)
    }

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
        val status = store?.statusJson() ?: JSONObject().put("packs", JSONArray())
        return JSONObject().put("defaultRuVoice", Variants.DEFAULT_RUSSIAN_VOICE)
            .put("translator", translatorLabel()).put("translatorId", translatorId())
            .put("shonaAsr", recognizerLabel("sna"))
            .put("downloads", status)
            .put("ruVoices", voices).toString()
    }

    internal fun downloadAction(action: String, packId: String) {
        val store = downloads ?: return
        when (action) {
            "download-all" -> store.downloadAll()
            "download" -> store.download(packId)
            "cancel" -> store.cancel(packId)
            "delete" -> if (packId != Variants.DEFAULT_TRANSLATOR) store.delete(packId)
        }
    }

    /**
     * Several different direct translations of one text, each reported as soon as it is ready:
     * beam alternatives of the text, then of the text written as a sentence.
     */
    internal fun translateVariants(id: Int, text: String, from: String, to: String) {
        val op = newOperation(id) ?: return
        work(op, "compare") {
            require(text.codePointCount(0, text.length) <= 2000 && text.isNotBlank()) { "Введите от 1 до 2000 символов." }
            val src = language(from)
            val dst = language(to)
            models()
            val translator = translator()
            val prepared = prepareText(text)
            val seen = mutableSetOf<String>()
            val found = JSONArray()
            fun report(variants: List<String>, note: String, viaEnglish: Boolean = false) {
                for (variant in variants) {
                    // Variants that differ only in punctuation or case are the same for the reader.
                    val key = variant.lowercase(java.util.Locale.ROOT).replace(Regex("[^\\p{L}\\p{N}]+"), " ").trim()
                    if (key.isEmpty() || !seen.add(key)) continue
                    val item = JSONObject().put("text", variant).put("viaEnglish", viaEnglish)
                        .put("route", Variants.routeLabel(src, dst, viaEnglish)).put("note", note).put("index", found.length())
                    found.put(item)
                    runOnUiThread { if (active === op) screen.send(op.id, "variant-result", item.toString()) }
                }
            }
            if (!op.cancelled) report(translator.variants(prepared, src, dst, false), "", viaEnglish = false)
            // Also offer English-pivot variants for Shona -> Russian so mixed Shonglish phrases can be compared.
            if (src == "sna" && dst == "rus" && !op.cancelled) {
                report(translator.variants(prepared, src, dst, true), "", viaEnglish = true)
            }
            // Recognized speech has no capital letter or final period; NLLB often translates a sentence better.
            val formal = sentence(prepared.trim())
            if (formal != prepared.trim() && !op.cancelled) report(translator.variants(formal, src, dst, false), "как предложение", viaEnglish = false)
            JSONObject().put("count", found.length()).toString()
        }
    }

    internal fun translate(id: Int, text: String, from: String, to: String) {
        val op = newOperation(id) ?: return
        work(op, "translation") {
            require(text.codePointCount(0, text.length) <= 2000 && text.isNotBlank()) { "Введите от 1 до 2000 символов." }
            val src = language(from)
            val dst = language(to)
            val prepared = prepareText(text)
            if (autoOnline && isNetworkConnected()) {
                val key = readGeminiKey()
                if (key.isNotEmpty()) {
                    val online = runCatching { GeminiOnline.translateText(key, prepared, src, dst, readGlossary()) }
                        .onFailure { Log.w("ShonaVoice", "Auto-online Gemini failed, falling back to NLLB", it) }
                        .getOrNull()
                    if (!online.isNullOrBlank()) {
                        runOnUiThread { if (active === op) screen.send(op.id, "variant", "Gemini · онлайн") }
                        return@work online
                    }
                }
            }
            models()
            val translator = translator()
            val via = Variants.viaEnglish(src, dst, prepared, fastTranslation)
            val label = translatorLabel() + " · " + Variants.routeLabel(src, dst, via)
            runOnUiThread { if (active === op) screen.send(op.id, "variant", label) }
            translator.translate(prepared, src, dst, beam = !fastTranslation, viaEnglish = via)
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
                val translation = translator().translate(text, src, dst, beam = false, viaEnglish = false).trim()
                if (translation.isEmpty() || capture.phrasesDone() != chunk || op.cancelled) return@execute
                event.put("translation", translation)
                runOnUiThread { if (active === op) screen.send(op.id, "live-draft", event.toString()) }
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
            } catch (e: Exception) {
                Log.w("ShonaVoice", "Draft skipped", e)
            } catch (e: OutOfMemoryError) {
                ModelCache.clear()
                SherpaModels.clear()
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
                val text = sentences.joinToString(" ")
                val via = Variants.viaEnglish(src, dst, text, fastTranslation)
                val variant = translatorLabel() + " · " + Variants.routeLabel(src, dst, via) + " · " + recognizerLabel(src)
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
                SherpaModels.clear()
                val event = JSONObject().put("seq", seq).put("error", "Недостаточно памяти для фрагмента.").toString()
                runOnUiThread { if (active === op) screen.send(op.id, "live-error", event) }
            } finally {
                val left = pending.decrementAndGet()
                runOnUiThread { if (active === op) screen.send(op.id, "live-queue", left.toString()) }
            }
        }
    }

    private fun glossaryFile(): File = File(filesDir, "glossary.txt")

    internal fun readGlossary(): String = runCatching {
        glossaryFile().takeIf { it.isFile }?.readText(Charsets.UTF_8) ?: ""
    }.getOrDefault("")

    @Synchronized
    internal fun saveGlossary(raw: String): Int {
        val clamped = raw.take(20_000)
        runCatching {
            val target = glossaryFile()
            val tmp = File(filesDir, "glossary.txt.tmp")
            tmp.writeText(clamped, Charsets.UTF_8)
            if (!tmp.renameTo(target)) {
                target.delete()
                tmp.renameTo(target)
            }
        }.onFailure { Log.w("ShonaVoice", "Glossary save failed", it) }
        return SpeechFilter.setGlossary(clamped)
    }

    private fun geminiKeyFile(): File = File(filesDir, "gemini_key.txt")

    internal fun readGeminiKey(): String = runCatching {
        geminiKeyFile().takeIf { it.isFile }?.readText(Charsets.UTF_8)?.trim() ?: ""
    }.getOrDefault("")

    @Synchronized
    internal fun saveOnlineKey(raw: String): String {
        val clean = raw.trim().take(256)
        runCatching {
            val target = geminiKeyFile()
            if (clean.isEmpty()) {
                target.delete()
            } else {
                val tmp = File(filesDir, "gemini_key.txt.tmp")
                tmp.writeText(clean, Charsets.UTF_8)
                if (!tmp.renameTo(target)) {
                    target.delete()
                    tmp.renameTo(target)
                }
            }
        }.onFailure { Log.w("ShonaVoice", "Gemini key save failed", it) }
        return onlineStatusJson()
    }

    internal fun onlineStatusJson(): String {
        val key = readGeminiKey()
        val masked = if (key.length > 8) "${key.take(4)}…${key.takeLast(4)}" else if (key.isNotEmpty()) "••••" else ""
        return JSONObject()
            .put("hasKey", key.isNotEmpty())
            .put("masked", masked)
            .put("autoOnline", autoOnline)
            .put("model", GeminiOnline.MODEL)
            .toString()
    }

    private fun isNetworkConnected(): Boolean {
        val cm = getSystemService(android.net.ConnectivityManager::class.java) ?: return false
        val net = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(net) ?: return false
        return caps.hasCapability(android.net.NetworkCapabilities.NET_CAPABILITY_INTERNET)
    }

    internal fun enhanceOnline(id: Int, text: String, from: String, to: String, recording: String) {
        val op = newOperation(id) ?: return
        work(op, "online_enhance") {
            val key = readGeminiKey()
            check(key.isNotEmpty()) { "Сначала добавьте API-ключ Gemini в настройках." }
            check(isNetworkConnected()) { "Нет подключения к интернету. Используйте оффлайн-перевод." }
            val src = language(from)
            val dst = language(to)
            val glossary = readGlossary()
            val audioFile = recording.takeIf { it.isNotBlank() }?.let { recordings.file(it) }
            val (finalSource, finalTranslation, label) = if (audioFile != null && audioFile.isFile) {
                val (s, t) = GeminiOnline.enhanceAudio(key, audioFile, text, src, dst, glossary)
                Triple(s, t, "Gemini · онлайн · по аудио")
            } else {
                require(text.isNotBlank()) { "Нет текста для перевода." }
                val t = GeminiOnline.translateText(key, prepareText(text), src, dst, glossary)
                Triple(text.trim(), t, "Gemini · онлайн")
            }
            JSONObject()
                .put("source", finalSource)
                .put("translation", finalTranslation)
                .put("variant", label)
                .toString()
        }
    }

    internal fun retranslateOnline(id: Int, recording: String, from: String) {
        val op = newOperation(id) ?: return
        player.stop()
        work(op, "retranslate_online") {
            val key = readGeminiKey()
            check(key.isNotEmpty()) { "Сначала добавьте API-ключ Gemini в настройках." }
            check(isNetworkConnected()) { "Нет подключения к интернету. Используйте оффлайн-перевод." }
            val meta = checkNotNull(recordings.meta(recording)) { "Запись не найдена." }
            val file = checkNotNull(recordings.file(recording)) { "Файл записи не найден." }
            if (from == "ru" || from == "sn") recordings.setDirection(recording, from, if (from == "ru") "sn" else "ru")
            val fixed = checkNotNull(recordings.meta(recording))
            val src = language(fixed.optString("from").ifBlank { "sn" })
            val dst = language(fixed.optString("to").ifBlank { if (src == "sna") "ru" else "sn" })
            require(src != dst) { "У записи нет направления перевода." }
            val totalMs = meta.optLong("ms", 10_000L)
            val mode = if (meta.optString("mode") == "voice") "voice" else "live"
            val startedAt = meta.optLong("at", System.currentTimeMillis())
            val variant = "Gemini · онлайн · по аудио"
            val phrases = GeminiOnline.transcribeRecording(key, file, totalMs, src, dst, readGlossary())
            val entries = mutableListOf<JSONObject>()
            for (p in phrases) {
                if (op.cancelled) throw InterruptedException()
                val entry = JSONObject()
                    .put("at", startedAt + p.offsetMs)
                    .put("from", code(src))
                    .put("to", code(dst))
                    .put("source", p.source)
                    .put("translation", p.translation)
                    .put("mode", mode)
                    .put("variant", variant)
                    .put("recording", recording)
                    .put("offsetMs", p.offsetMs)
                    .put("lengthMs", p.lengthMs)
                entries.add(entry)
                runOnUiThread { if (active === op) screen.send(op.id, "re-phrase", entry.toString()) }
            }
            check(entries.isNotEmpty()) { "В записи не удалось разобрать речь." }
            journal.replaceRecording(recording, entries)
            JSONObject().put("phrases", entries.size).toString()
        }
    }

    private fun prepareText(text: String): String {
        val fixed = SpeechFilter.applyGlossary(text)
        return if (fixed.isNotBlank() && fixed.codePointCount(0, fixed.length) <= 2000) fixed else text
    }

    private fun fixRecognized(raw: String, lang: String): String {
        val fixed = when (lang) {
            "rus" -> SpeechFilter.fixRussian(raw)
            "sna" -> SpeechFilter.fixShona(raw)
            else -> raw
        }
        return SpeechFilter.applyGlossary(fixed)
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
     * is skipped: the recording is cut into pieces of 6 to 12 seconds at the quietest 240 ms breath
     * pause in the voice band (>100 Hz), keeping each piece inside a single MMS window and short
     * enough that NLLB does not truncate run-on speech.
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
            val omni = if (src == "sna") omniShonaModel() else null
            val asrTag = if (omni != null) "OmniASR ×2" else recognizerLabel(src)
            val totalMs = meta.optLong("ms")
            // A voice phrase stays a voice phrase in the journal; a talk keeps its phrases grouped.
            val mode = if (meta.optString("mode") == "voice") "voice" else "live"
            val startedAt = meta.optLong("at", System.currentTimeMillis())
            val entries = mutableListOf<JSONObject>()
            var prevRecognized = ""
            var window = ShortArray(0)
            var filled = 0
            var windowRate = 0
            var consumed = 0L // Samples before the window, at the file's rate.
            fun piece(pcm: ShortArray, count: Int, rate: Int, startSample: Long, logicalCount: Int = count) {
                if (op.cancelled) throw InterruptedException()
                val offsetMs = startSample * 1000 / rate
                val lengthMs = logicalCount * 1000L / rate
                runOnUiThread {
                    if (active === op) screen.send(op.id, "re-progress",
                        JSONObject().put("ms", offsetMs + lengthMs).put("total", totalMs).put("phrases", entries.size).toString())
                }
                // Near-silent pieces (below -60 dBFS) hold nothing to recognize.
                var energy = 0.0
                for (i in 0 until count) energy += pcm[i].toDouble() * pcm[i]
                if (count == 0 || 10 * kotlin.math.log10(energy / count / (32768.0 * 32768.0) + 1e-12) < -60) return
                val audio = Resampler.to16k(pcm, count, rate)
                val seconds = audio.size / 16_000.0
                val cleaned = if (omni != null) {
                    // 2-pass ROVER consensus (raw + HP100): benchmark-proven 44.56% WER and 1.5x faster than 3-pass.
                    SherpaModels.warmOmnilingual(omni)
                    val passes = mutableListOf<String>()
                    fun addPass(rawPass: String) {
                        val t = rawPass.trim()
                        if (t.isNotEmpty() && SpeechFilter.plausible(t, src, seconds)) {
                            passes.add(fixRecognized(t, src))
                        }
                    }
                    addPass(SherpaModels.transcribeOmnilingual(omni, audio, applyHighPass = false))
                    if (op.cancelled) throw InterruptedException()
                    addPass(SherpaModels.transcribeOmnilingual(omni, audio, applyHighPass = true))
                    AsrRover.fuse(passes, src)
                } else {
                    val raw = recognize(path, src) { audio }.trim()
                    if (raw.isEmpty() || !SpeechFilter.plausible(raw, src, seconds)) "" else fixRecognized(raw, src)
                }
                if (cleaned.isEmpty()) return
                val deduped = SpeechFilter.dedupeOverlap(prevRecognized, cleaned)
                prevRecognized = cleaned
                if (deduped.isEmpty()) return
                val text = sentence(deduped)
                val via = Variants.viaEnglish(src, dst, text, fastTranslation)
                val variant = translatorLabel() + " · " + Variants.routeLabel(src, dst, via) + " · " +
                    asrTag + " · по записи"
                val translation = translator().translate(text, src, dst, beam = !fastTranslation, viaEnglish = via).trim()
                if (translation.isEmpty()) return
                val entry = JSONObject().put("at", startedAt + offsetMs).put("from", code(src)).put("to", code(dst))
                    .put("source", text).put("translation", translation).put("mode", mode).put("variant", variant)
                    .put("recording", recording).put("offsetMs", offsetMs).put("lengthMs", lengthMs)
                entries.add(entry)
                runOnUiThread { if (active === op) screen.send(op.id, "re-phrase", entry.toString()) }
            }
            Recordings.decode(file) { block, count, rate ->
                if (op.cancelled) return@decode false
                if (windowRate == 0) { windowRate = rate; window = ShortArray(13 * rate) }
                val overlap = (rate * 45) / 100 // 450 ms tail overlap prevents slicing boundary words in half
                var used = 0
                while (used < count) {
                    val take = minOf(count - used, window.size - filled)
                    System.arraycopy(block, used, window, filled, take)
                    filled += take
                    used += take
                    if (filled >= 12 * rate) {
                        val at = SpeechTrim.findPauseCut(window, filled, rate, minSec = 6, maxSec = 12)
                        val endWithOverlap = minOf(filled, at + overlap)
                        piece(window, endWithOverlap, rate, consumed, logicalCount = at)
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
            val seen = mutableSetOf<String>()
            var count = 0
            fun offer(raw: String, label: String) {
                if (op.cancelled) throw InterruptedException()
                val heard = raw.trim()
                if (heard.isEmpty() || !SpeechFilter.plausible(heard, src, seconds)) return
                val text = sentence(fixRecognized(heard, src))
                val key = text.lowercase(java.util.Locale.ROOT).replace(Regex("[^\\p{L}\\p{N}]+"), " ").trim()
                if (key.isEmpty() || !seen.add(key)) return
                val via = Variants.viaEnglish(src, dst, text, fastTranslation)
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
                val omni = omniShonaModel()
                if (omni != null) {
                    offer(SherpaModels.transcribeOmnilingual(omni, audio, applyHighPass = true), "OmniASR")
                    offer(SherpaModels.transcribeOmnilingual(omni, audio, applyHighPass = false), "OmniASR, без фильтра")
                    for ((factor, name) in SPEEDS.take(2)) {
                        offer(SherpaModels.transcribeOmnilingual(omni, Resampler.stretch(audio, factor), applyHighPass = true), "OmniASR, $name")
                    }
                    SherpaModels.releaseRecognizer()
                    for (text in mms.alternatives(src, audio, 2)) offer(text, "MMS")
                } else {
                    for (text in mms.alternatives(src, audio)) offer(text, "MMS")
                    for ((factor, name) in SPEEDS.take(2)) offer(mms.transcribe(src) { Resampler.stretch(audio, factor) }, "MMS, $name")
                }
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
