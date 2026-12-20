package dev.nikita.voice

import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.zip.ZipInputStream

/**
 * Models too large for the APK: NLLB-200 1.3B, GigaAM and the Piper voices. The list with every
 * file's address, size and SHA-256 ships inside the app (assets/standard-models.json), so the app
 * downloads exactly the files it was built and checked with. Bootstrap downloads them on first launch.
 */
internal class ModelDownloads(private val root: File, catalog: String) {
    data class Entry(val path: String, val url: String, val bytes: Long, val sha256: String, val unzip: String?)
    /** [optional] packs (the AI editor) are downloaded only on request and never block the app. */
    data class Pack(val id: String, val kind: String, val title: String, val note: String, val license: String,
                    val files: List<Entry>, val optional: Boolean = false) {
        val bytes: Long get() = files.sumOf { it.bytes }
    }

    private val executor = Executors.newSingleThreadExecutor()
    private val jobs = ConcurrentHashMap<String, Future<*>>()
    private val received = ConcurrentHashMap<String, Long>()
    private val errors = ConcurrentHashMap<String, String>()
    private val packs: List<Pack>
    @Volatile private var lastNotice = 0L
    private val listeners = java.util.concurrent.CopyOnWriteArrayList<() -> Unit>()

    init {
        root.mkdirs()
        packs = parse(catalog)
        pruneRetired()
    }

    /** Removes retired pack folders from earlier releases so they do not waste phone storage. */
    private fun pruneRetired() {
        executor.execute {
            for (id in RETIRED_PACKS) {
                runCatching {
                    val dir = File(root, id)
                    if (dir.exists()) dir.deleteRecursively()
                }
            }
        }
    }

    fun listen(listener: () -> Unit) { listeners.add(listener) }
    fun unlisten(listener: () -> Unit) { listeners.remove(listener) }
    private fun onChange() = listeners.forEach { runCatching { it() } }

    fun directory(id: String) = File(root, id)
    fun file(path: String) = File(root, path)

    fun packs(): List<Pack> = packs
    fun pack(id: String): Pack? = packs.find { it.id == id }

    /** Downloaded and verified packs of [kind]. */
    fun ready(kind: String): List<Pack> = packs.filter { it.kind == kind && isReady(it) }

    fun isReady(id: String): Boolean = pack(id)?.let(::isReady) ?: false

    private fun isReady(pack: Pack): Boolean = pack.files.all(::present)

    private fun present(entry: Entry): Boolean =
        if (entry.unzip != null) {
            runCatching { File(root, entry.unzip + "/" + COMPLETE).readText().trim() == entry.sha256 }.getOrDefault(false)
        } else File(root, entry.path).let { it.isFile && it.length() == entry.bytes && verified(it, entry) }

    // A ".ok" stamp records the verified hash for this exact size, so readiness checks stay instant.
    private fun verified(file: File, entry: Entry): Boolean =
        runCatching { File(file.path + ".ok").readText().trim() == "${entry.bytes} ${entry.sha256}" }.getOrDefault(false)

    fun statusJson(): JSONObject {
        val list = JSONArray()
        for (pack in packs) {
            val running = jobs[pack.id]?.isDone == false
            list.put(JSONObject().put("id", pack.id).put("kind", pack.kind).put("title", pack.title)
                .put("note", pack.note).put("license", pack.license).put("bytes", pack.bytes).put("optional", pack.optional)
                .put("ready", !running && isReady(pack))
                .put("downloading", running).put("received", received[pack.id] ?: 0L)
                .put("error", errors[pack.id] ?: ""))
        }
        val (done, total) = progress()
        val (allDone, allTotal) = progress(packs)
        return JSONObject().put("packs", list).put("done", done).put("total", total)
            .put("everythingDone", allDone).put("everythingTotal", allTotal)
            .put("busy", busy()).put("error", error()).put("freeBytes", root.usableSpace)
    }

    /** Standard packs not yet downloaded and verified. */
    fun missing(): List<Pack> = packs.filter { !it.optional && !isReady(it) }

    fun busy(): Boolean = jobs.values.any { !it.isDone }

    /** The first error of the last run, or "" while downloads succeed. */
    fun error(): String = packs.filterNot { it.optional }.firstNotNullOfOrNull { errors[it.id] } ?: ""

    /** Bytes on disk and in total for the whole standard set; a shared file counts once. */
    fun progress(): Pair<Long, Long> = progress(packs.filterNot { it.optional })

    /** The same for [standard] packs, such as every pack of the catalog for «Скачать всё». */
    fun progress(standard: List<Pack>): Pair<Long, Long> {
        val files = standard.flatMap { it.files }.distinctBy { it.path }
        val total = files.sumOf { it.bytes }
        val done = files.filter(::present).sumOf { it.bytes } +
            standard.filter { jobs[it.id]?.isDone == false }.sumOf { pack ->
                (received[pack.id] ?: 0L) - pack.files.filter(::present).sumOf { it.bytes }
            }.coerceAtLeast(0L)
        return minOf(done, total) to total
    }

    /** Queue every missing pack; the single worker downloads them one after another. */
    fun downloadAll() {
        for (pack in missing()) download(pack.id)
    }

    fun download(id: String) {
        val pack = pack(id) ?: return
        if (jobs[id]?.isDone == false) return
        errors.remove(id)
        received[id] = 0L
        jobs[id] = executor.submit(Runnable {
            try {
                val missing = pack.files.filterNot(::present)
                val need = missing.sumOf { it.bytes * if (it.unzip != null) 3 else 1 }
                require(root.usableSpace > need + 200L * MB) {
                    "Недостаточно места: нужно ещё ${need / MB + 200} МБ."
                }
                var done = pack.files.filter { it !in missing }.sumOf { it.bytes }
                received[id] = done
                for (entry in missing) {
                    if (Thread.currentThread().isInterrupted) throw InterruptedException()
                    fetch(entry) { bytes -> received[id] = done + bytes; tick() }
                    done += entry.bytes
                    received[id] = done
                }
            } catch (e: InterruptedException) {
                errors[id] = "Скачивание остановлено."
            } catch (e: Exception) {
                Log.w("ShonaVoice", "Download of $id failed", e)
                errors[id] = e.localizedMessage?.take(200) ?: "Не удалось скачать модель."
            } finally {
                onChange()
            }
        })
        onChange()
    }

    fun cancel(id: String) {
        jobs[id]?.cancel(true)
        onChange()
    }

    /** Remove the pack's files that no other downloaded pack uses. */
    fun delete(id: String) {
        val pack = pack(id) ?: return
        jobs[id]?.cancel(true)
        executor.execute {
            val shared = packs.filter { it.id != id && isReady(it) }.flatMap { it.files }.map { it.path }.toSet()
            for (entry in pack.files) {
                if (entry.path in shared) continue
                File(root, entry.path).delete()
                File(root, entry.path + ".ok").delete()
                File(root, entry.path + ".part").delete()
                entry.unzip?.let { File(root, it).deleteRecursively() }
            }
            directory(id).takeIf { it.isDirectory && it.list().isNullOrEmpty() }?.delete()
            errors.remove(id)
            received.remove(id)
            onChange()
        }
    }

    private fun tick() {
        val now = System.currentTimeMillis()
        if (now - lastNotice >= 700) {
            lastNotice = now
            onChange()
        }
    }

    private fun fetch(entry: Entry, progress: (Long) -> Unit) {
        val target = File(root, entry.path)
        target.parentFile?.mkdirs()
        val part = File(target.path + ".part")
        var offset = if (part.isFile && part.length() <= entry.bytes) part.length() else { part.delete(); 0L }
        if (offset < entry.bytes) {
            var attempt = 0
            while (true) {
                try {
                    offset = transfer(entry.url, part, offset, progress)
                    break
                } catch (e: java.io.IOException) {
                    // Mobile connections drop; continue from the bytes already on disk.
                    if (++attempt >= 5 || Thread.currentThread().isInterrupted) throw e
                    Thread.sleep(1500L * attempt)
                    offset = part.length()
                }
            }
        }
        check(part.length() == entry.bytes) { "Файл ${target.name} скачан не полностью. Повторите." }
        if (sha256(part) != entry.sha256) {
            part.delete()
            error("Файл ${target.name} повреждён при скачивании. Повторите.")
        }
        if (entry.unzip != null) {
            val folder = File(root, entry.unzip)
            folder.deleteRecursively()
            unzip(part, folder)
            File(folder, COMPLETE).writeText(entry.sha256)
            part.delete()
        } else {
            target.delete()
            check(part.renameTo(target)) { "Не удалось сохранить ${target.name}." }
            File(target.path + ".ok").writeText("${entry.bytes} ${entry.sha256}")
        }
    }

    private fun transfer(url: String, part: File, offset: Long, progress: (Long) -> Unit): Long {
        val connection = open(url, offset)
        try {
            val code = connection.responseCode
            val resume = code == HttpURLConnection.HTTP_PARTIAL && offset > 0
            check(code == HttpURLConnection.HTTP_OK || resume) { "Сервер ответил кодом $code." }
            var written = if (resume) offset else 0L
            RandomAccessFile(part, "rw").use { file ->
                file.setLength(written)
                file.seek(written)
                connection.inputStream.use { input ->
                    val buffer = ByteArray(256 * 1024)
                    while (true) {
                        if (Thread.currentThread().isInterrupted) throw InterruptedException()
                        val count = input.read(buffer)
                        if (count < 0) break
                        file.write(buffer, 0, count)
                        written += count
                        progress(written)
                    }
                }
            }
            return written
        } finally {
            connection.disconnect()
        }
    }

    /**
     * GitHub answers a release download with a redirect to a signed file-storage address. The
     * signature covers the request method, so every hop is a GET (a HEAD-signed address answers
     * a GET with 401). Returns the connection of the final hop with its response pending.
     */
    private fun open(url: String, offset: Long = 0): HttpURLConnection {
        var current = URL(url)
        repeat(6) {
            val connection = current.openConnection() as HttpURLConnection
            connection.instanceFollowRedirects = false
            connection.connectTimeout = 20_000
            connection.readTimeout = 30_000
            connection.setRequestProperty("User-Agent", "ShonaVoice")
            if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
            val code = connection.responseCode
            if (code !in 300..399) return connection
            val next = connection.getHeaderField("Location") ?: error("Перенаправление без адреса.")
            connection.disconnect()
            current = URL(current, next)
            require(current.protocol == "https") { "Небезопасный адрес загрузки." }
        }
        error("Слишком много перенаправлений.")
    }

    private fun unzip(zip: File, folder: File) {
        val prefix = folder.canonicalPath + File.separator
        ZipInputStream(zip.inputStream().buffered()).use { input ->
            while (true) {
                val item = input.nextEntry ?: break
                // The archive holds one top-level folder named like the target; strip it.
                val name = item.name.substringAfter('/', item.name)
                if (name.isEmpty()) continue
                val out = File(folder, name)
                require(out.canonicalPath.startsWith(prefix)) { "Недопустимый путь в архиве." }
                if (item.isDirectory) out.mkdirs() else {
                    out.parentFile?.mkdirs()
                    FileOutputStream(out).use { input.copyTo(it) }
                }
            }
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                if (Thread.currentThread().isInterrupted) throw InterruptedException()
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun parse(text: String): List<Pack> {
        val data = JSONObject(text)
        require(data.getInt("version") == 1)
        val list = data.getJSONArray("packs")
        val prefix = root.canonicalPath + File.separator
        return (0 until list.length()).map { i ->
            val p = list.getJSONObject(i)
            val files = p.getJSONArray("files")
            Pack(p.getString("id"), p.getString("kind"), p.getString("title"), p.optString("note"), p.optString("license"),
                (0 until files.length()).map { j ->
                    val f = files.getJSONObject(j)
                    val entry = Entry(f.getString("path"), f.getString("url"), f.getLong("bytes"), f.getString("sha256"),
                        f.optString("unzip").ifBlank { null })
                    require(File(root, entry.path).canonicalPath.startsWith(prefix)) { "Недопустимый путь в каталоге." }
                    entry.unzip?.let { require(File(root, it).canonicalPath.startsWith(prefix)) }
                    require(entry.url.startsWith("https://")) { "Недопустимый адрес в каталоге." }
                    entry
                }, p.optBoolean("optional", false))
        }
    }

    companion object {
        @Volatile private var instance: ModelDownloads? = null

        /** One store per process, so downloads started on the first-launch screen continue in the app. */
        @JvmStatic
        fun get(context: android.content.Context): ModelDownloads? {
            instance?.let { return it }
            synchronized(this) {
                instance?.let { return it }
                val dir = context.getExternalFilesDir(null) ?: return null
                val catalog = context.assets.open("standard-models.json").bufferedReader().use { it.readText() }
                return ModelDownloads(File(dir, "extra"), catalog).also { instance = it }
            }
        }

        private const val COMPLETE = ".complete"
        private const val MB = 1024L * 1024L
        private val RETIRED_PACKS = listOf(
            "nllb-600m-int4",
            "nllb-600m-int8",
            "nllb-1.3b-int4",
            "gemma-4-e2b",
            "piper-ru-denis",
            "piper-ru-ruslan"
        )
    }
}
