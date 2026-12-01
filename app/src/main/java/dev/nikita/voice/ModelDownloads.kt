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
 * Optional models for comparing variants in the test build. The catalog and every file come
 * from the "test-models" pre-release; each file is checked against its SHA-256 before use.
 * Only builds with the INTERNET permission (the test build) can download.
 */
internal class ModelDownloads(private val root: File, private val onChange: () -> Unit) {
    data class Entry(val path: String, val url: String, val bytes: Long, val sha256: String, val unzip: String?)
    data class Pack(val id: String, val kind: String, val title: String, val note: String, val license: String,
                    val files: List<Entry>) {
        val bytes: Long get() = files.sumOf { it.bytes }
    }

    private val executor = Executors.newSingleThreadExecutor()
    private val jobs = ConcurrentHashMap<String, Future<*>>()
    private val received = ConcurrentHashMap<String, Long>()
    private val errors = ConcurrentHashMap<String, String>()
    @Volatile private var packs: List<Pack> = emptyList()
    @Volatile private var catalogError = ""
    @Volatile private var refreshing = false
    @Volatile private var lastNotice = 0L

    init {
        root.mkdirs()
        packs = runCatching { parse(File(root, CATALOG).readText()) }.getOrDefault(emptyList())
    }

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
                .put("note", pack.note).put("license", pack.license).put("bytes", pack.bytes)
                .put("ready", !running && isReady(pack))
                .put("downloading", running).put("received", received[pack.id] ?: 0L)
                .put("error", errors[pack.id] ?: ""))
        }
        return JSONObject().put("packs", list).put("refreshing", refreshing).put("error", catalogError)
            .put("freeBytes", root.usableSpace)
    }

    /** Fetch the latest catalog. Already downloaded files stay valid while their hashes match. */
    fun refresh() {
        if (refreshing) return
        refreshing = true
        catalogError = ""
        onChange()
        executor.execute {
            try {
                val text = fetchText(CATALOG_URL)
                val parsed = parse(text)
                File(root, "$CATALOG.part").writeText(text)
                check(File(root, "$CATALOG.part").renameTo(File(root, CATALOG)))
                packs = parsed
            } catch (e: Exception) {
                Log.w("ShonaVoice", "Catalog refresh failed", e)
                catalogError = if (packs.isEmpty()) "Не удалось получить список моделей. Проверьте интернет и повторите."
                else "Список моделей не обновлён: нет связи. Показан сохранённый."
            } finally {
                refreshing = false
                onChange()
            }
        }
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
        val connection = open(url)
        if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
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

    private fun open(url: String): HttpURLConnection {
        var current = URL(url)
        // GitHub answers release downloads with a redirect to its file storage.
        repeat(6) {
            val connection = current.openConnection() as HttpURLConnection
            connection.requestMethod = "HEAD"
            connection.instanceFollowRedirects = false
            connection.connectTimeout = 20_000
            connection.readTimeout = 30_000
            connection.setRequestProperty("User-Agent", "ShonaVoice-Test")
            val code = connection.responseCode
            if (code in 300..399) {
                val next = connection.getHeaderField("Location") ?: error("Перенаправление без адреса.")
                connection.disconnect()
                current = URL(current, next)
                require(current.protocol == "https") { "Небезопасный адрес загрузки." }
            } else {
                connection.disconnect()
                return current.openConnection().let { it as HttpURLConnection }.apply {
                    instanceFollowRedirects = false
                    connectTimeout = 20_000
                    readTimeout = 30_000
                    setRequestProperty("User-Agent", "ShonaVoice-Test")
                }
            }
        }
        error("Слишком много перенаправлений.")
    }

    private fun fetchText(url: String): String {
        val connection = open(url)
        try {
            check(connection.responseCode == HttpURLConnection.HTTP_OK) { "Сервер ответил кодом ${connection.responseCode}." }
            return connection.inputStream.bufferedReader().use { it.readText() }
        } finally {
            connection.disconnect()
        }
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
                })
        }
    }

    companion object {
        const val CATALOG_URL = "https://github.com/isarnavskiy/ShonaVoice/releases/download/test-models/catalog.json"
        private const val CATALOG = "catalog.json"
        private const val COMPLETE = ".complete"
        private const val MB = 1024L * 1024L
    }
}
