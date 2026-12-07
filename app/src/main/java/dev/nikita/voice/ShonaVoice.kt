package dev.nikita.voice

import java.io.File

/** The built-in Shona voice: EveryVoice OpenBible Shona (FastSpeech2 acoustic model and HiFi-GAN vocoder). */
internal object ShonaVoice {
    const val ID = "everyvoice"
    const val LABEL = "EveryVoice · голос шона"

    fun directory(root: File) = File(root, "tts/sna-everyvoice")

    fun available(root: File?): Boolean {
        if (root == null) return false
        val dir = directory(root)
        return listOf("acoustic.onnx", "vocoder.onnx", "voice.json").all { name ->
            File(dir, name).let { it.isFile && it.length() > 0 }
        }
    }
}
