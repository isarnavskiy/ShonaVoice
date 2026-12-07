package dev.nikita.voice

import android.content.ContentProvider
import android.content.ContentValues
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import java.io.File

/**
 * Lets another app (a messenger, mail, Files) read one saved recording or text the user chose to
 * share. Not exported: access exists only through the read permission granted with the share.
 * content://<package>.recordings/<file name>
 */
class RecordingProvider : ContentProvider() {
    override fun onCreate() = true

    private fun file(uri: Uri): File {
        val name = uri.lastPathSegment ?: throw SecurityException("Нет файла.")
        require(name.matches(Regex("[0-9A-Za-z._-]{1,96}")) && !name.startsWith(".")) { "Недопустимое имя файла." }
        val context = context ?: throw IllegalStateException()
        val folder = if (name.endsWith(".txt")) File(context.cacheDir, "shared") else File(context.filesDir, "recordings")
        return File(folder, name).also { require(it.isFile) { "Файл не найден." } }
    }

    override fun getType(uri: Uri): String = when (uri.lastPathSegment?.substringAfterLast('.')) {
        "m4a" -> "audio/mp4"
        "wav" -> "audio/wav"
        "txt" -> "text/plain"
        else -> "application/octet-stream"
    }

    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        require(mode == "r") { "Только чтение." }
        return ParcelFileDescriptor.open(file(uri), ParcelFileDescriptor.MODE_READ_ONLY)
    }

    override fun query(uri: Uri, projection: Array<out String>?, selection: String?, selectionArgs: Array<out String>?,
                       sortOrder: String?): Cursor {
        val file = file(uri)
        val columns = projection?.filter { it == OpenableColumns.DISPLAY_NAME || it == OpenableColumns.SIZE }?.toTypedArray()
            ?: arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        return MatrixCursor(columns, 1).apply {
            addRow(columns.map { if (it == OpenableColumns.SIZE) file.length() else "ShonaVoice-" + file.name })
        }
    }

    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?) = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?) = 0
}
