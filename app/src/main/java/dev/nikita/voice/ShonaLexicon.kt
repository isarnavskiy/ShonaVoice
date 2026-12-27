package dev.nikita.voice

import java.io.BufferedReader
import java.io.InputStreamReader
import kotlin.math.ln

/**
 * Compact secular Shona + Shonglish word frequency lexicon (bundled as /asr_language/sna_words.tsv).
 *
 * Used for two zero-latency ASR accuracy boosts:
 * 1. Splitting glued out-of-vocabulary words emitted by OmniASR (e.g. makoreanokwana -> makore anokwana,
 *    kukadomauko -> kukadoma uko, iridifferent -> iri different, ndinonzitauraitandi -> ndinonzi tauraitandi)
 *    with <0.2% impact on clean Shona text.
 * 2. Scoring candidate tokens when multi-pass ROVER voting breaks a tie between hypotheses.
 */
internal object ShonaLexicon {
    private data class Data(val freqs: HashMap<String, Int>, val english: HashSet<String>)

    private val data: Data by lazy { load() }

    // Bound Shona prefixes/particles that must never be split off a Shona stem.
    private val FORBIDDEN_FIRST = setOf(
        "ne", "na", "ku", "mu", "pa", "va", "wa", "ra", "za", "ka", "ta", "sa", "ha", "ma", "ya",
        "che", "kwe", "zve", "dze", "ve", "we", "ye", "re", "se", "kune", "zvino", "riri", "wachi",
        "dzino", "zvaka", "dzaka", "vaka", "taka", "ndaka", "aka", "kwa", "kwema", "muma", "pama",
        "kuma", "nezve", "mune", "zvine",
    )

    // Shona name introducers that OmniASR frequently glues to the following proper name.
    private val INTRODUCERS = listOf(
        "ndinonzi", "anonzi", "vanonzi", "kunonzi", "chinonzi", "zvinonzi", "munonzi",
    )

    private val WHITESPACE = Regex("\\s+")

    private fun load(): Data {
        val freqs = HashMap<String, Int>(48_000)
        val english = HashSet<String>(5_000)
        val stream = ShonaLexicon::class.java.getResourceAsStream("/asr_language/sna_words.tsv")
            ?: return Data(freqs, english)
        runCatching {
            BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { reader ->
                var line = reader.readLine()
                while (line != null) {
                    val tab1 = line.indexOf('\t')
                    if (tab1 > 0) {
                        val word = line.substring(0, tab1)
                        val tab2 = line.indexOf('\t', tab1 + 1)
                        val freqStr = if (tab2 > 0) line.substring(tab1 + 1, tab2) else line.substring(tab1 + 1)
                        val freq = freqStr.toIntOrNull() ?: 0
                        if (freq > 0) {
                            freqs[word] = freq
                            if (tab2 > 0 && line.substring(tab2 + 1) == "e") {
                                english.add(word)
                            }
                        }
                    }
                    line = reader.readLine()
                }
            }
        }
        return Data(freqs, english)
    }

    fun frequency(word: String): Int = data.freqs[word.lowercase()] ?: 0

    /** Plausibility score for ROVER tie-breaking: known lexicon words and proper nouns beat OOV noise. */
    fun wordScore(token: String): Double {
        val lw = buildString(token.length) {
            for (c in token) {
                if (c in 'a'..'z' || c in 'A'..'Z' || c in '0'..'9') append(c.lowercaseChar())
            }
        }
        if (lw.isEmpty()) return -10.0
        if (lw.all { it in '0'..'9' }) return 7.5
        val freq = data.freqs[lw] ?: 0
        if (freq > 0) return ln(freq.toDouble() + 1.0) + 3.0
        if (token.any { it.isUpperCase() }) return 7.0
        return -1.5
    }

    /**
     * Conservatively splits a long unknown lowercase token into 2 high-frequency words.
     * Leaves known words, proper nouns (mixed case), short tokens (<10 chars) and Shona prefixes intact.
     */
    fun splitWord(word: String): String {
        val n = word.length
        if (n < 10) return word
        for (i in 0 until n) {
            val c = word[i]
            if (c !in 'a'..'z') return word
        }
        val d = data
        if (d.freqs.isEmpty() || d.freqs.containsKey(word)) return word

        for (intro in INTRODUCERS) {
            if (word.startsWith(intro) && n - intro.length >= 4) {
                return "$intro ${word.substring(intro.length)}"
            }
        }

        var bestScore = Double.NEGATIVE_INFINITY
        var bestCut = -1
        for (k in 3..(n - 2)) {
            val left = word.substring(0, k)
            if (left in FORBIDDEN_FIRST) continue
            val right = word.substring(k)
            val fl = d.freqs[left] ?: 0
            if (fl < 150) continue
            val fr = d.freqs[right] ?: 0
            val score = when {
                right in d.english && right.length >= 5 && fl >= 150 && left.length >= 3 ->
                    ln(fl.toDouble()) + ln(fr.toDouble().coerceAtLeast(1.0)) + 4.0
                fl >= 200 && fr >= 200 && left.length >= 4 && right.length >= 3 ->
                    ln(fl.toDouble()) + ln(fr.toDouble())
                fl >= 400 && left.length >= 8 && (right == "na" || right == "ne") ->
                    ln(fl.toDouble()) + 3.0
                else -> Double.NEGATIVE_INFINITY
            }
            if (score > bestScore) {
                bestScore = score
                bestCut = k
            }
        }
        return if (bestCut > 0) "${word.substring(0, bestCut)} ${word.substring(bestCut)}" else word
    }

    fun splitGlued(text: String): String {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return trimmed
        return trimmed.split(WHITESPACE).joinToString(" ") { splitWord(it) }
    }
}
