package dev.nikita.voice

import kotlin.math.min

/**
 * Multi-pass Recognizer Output Voting Error Reduction (ROVER) for offline recordings and WhatsApp
 * audio imports. Aligns 2 or 3 ASR hypotheses (e.g. raw, 100 Hz high-pass, and 0.95x speed) using
 * character-similarity-weighted dynamic programming, then resolves disagreements by majority vote
 * and [ShonaLexicon.wordScore].
 */
internal object AsrRover {
    private val WHITESPACE = Regex("\\s+")
    private val NUM_WORDS = mapOf(
        "0" to "zero", "1" to "one", "2" to "two", "3" to "three", "4" to "four",
        "5" to "five", "6" to "six", "7" to "seven", "8" to "eight", "9" to "nine", "10" to "ten",
    )

    fun fuse(hypotheses: List<String>, lang: String): String {
        val clean = hypotheses.map { it.trim() }.filter { it.isNotEmpty() }
        if (clean.isEmpty()) return ""
        if (clean.size == 1) return clean[0]
        val tokenized = clean.map { it.split(WHITESPACE).filter { t -> t.isNotEmpty() } }.filter { it.isNotEmpty() }
        if (tokenized.isEmpty()) return ""
        if (tokenized.size == 1) return tokenized[0].joinToString(" ")
        return if (tokenized.size == 2) fuseTwo(tokenized[0], tokenized[1], lang)
        else fuseMulti(tokenized.take(3), lang)
    }

    private fun normNum(token: String): String {
        val lw = buildString(token.length) {
            for (c in token) {
                if (c in 'a'..'z' || c in 'A'..'Z' || c in '0'..'9') append(c.lowercaseChar())
            }
        }
        return NUM_WORDS[lw] ?: lw
    }

    private fun charSim(a: String, b: String): Double {
        val la = normNum(a)
        val lb = normNum(b)
        if (la == lb) return 1.0
        if (la.isEmpty() || lb.isEmpty()) return 0.0
        val n = la.length
        val m = lb.length
        val dp = IntArray(m + 1) { it }
        for (i in 1..n) {
            var prev = dp[0]
            dp[0] = i
            for (j in 1..m) {
                val cur = dp[j]
                dp[j] = if (la[i - 1] == lb[j - 1]) prev else 1 + min(prev, min(dp[j], dp[j - 1]))
                prev = cur
            }
        }
        return 1.0 - dp[m].toDouble() / maxOf(n, m)
    }

    private fun tokenScore(token: String, lang: String): Double =
        if (lang == "sna") ShonaLexicon.wordScore(token)
        else if (token.length >= 2) 4.0 else 1.0

    private fun preferForm(a: String, b: String): String {
        // When both represent the same number ("5" vs "five"), prefer the word form to match ASR flow.
        val aAlpha = a.all { it.isLetter() }
        val bAlpha = b.all { it.isLetter() }
        if (aAlpha != bAlpha && normNum(a) == normNum(b)) return if (aAlpha) a else b
        val aUpper = a.count { it.isUpperCase() }
        val bUpper = b.count { it.isUpperCase() }
        if (aUpper != bUpper) return if (aUpper > bUpper) a else b
        return a
    }

    private fun pickBest(votes: List<String>, lang: String): String {
        if (votes.size == 1) return votes[0]
        val groups = linkedMapOf<String, MutableList<String>>()
        for (v in votes) groups.getOrPut(normNum(v)) { mutableListOf() }.add(v)
        val majority = groups.values.maxByOrNull { it.size }
        if (majority != null && majority.size >= 2) {
            return majority.reduce { acc, next -> preferForm(acc, next) }
        }
        var best = votes[0]
        var bestScore = tokenScore(best, lang)
        for (i in 1 until votes.size) {
            val sc = tokenScore(votes[i], lang)
            if (sc > bestScore) {
                best = votes[i]
                bestScore = sc
            }
        }
        return best
    }

    private data class Alignment(
        val matched: Array<String?>,
        val insertions: Array<MutableList<String>>,
    )

    private fun alignToBackbone(base: List<String>, other: List<String>): Alignment {
        val n = base.size
        val m = other.size
        val indel = 0.85
        val dp = Array(n + 1) { DoubleArray(m + 1) }
        val bt = Array(n + 1) { ByteArray(m + 1) }
        for (i in 1..n) { dp[i][0] = i * indel; bt[i][0] = 1 }
        for (j in 1..m) { dp[0][j] = j * indel; bt[0][j] = 2 }
        for (i in 1..n) {
            for (j in 1..m) {
                var best = dp[i - 1][j - 1] + (1.0 - charSim(base[i - 1], other[j - 1]))
                var op: Byte = 0
                val del = dp[i - 1][j] + indel
                if (del < best) { best = del; op = 1 }
                val ins = dp[i][j - 1] + indel
                if (ins < best) { best = ins; op = 2 }
                dp[i][j] = best
                bt[i][j] = op
            }
        }
        val matched = arrayOfNulls<String>(n)
        val insertions = Array(n + 1) { mutableListOf<String>() }
        var i = n
        var j = m
        while (i > 0 || j > 0) {
            when (bt[i][j].toInt()) {
                0 -> { matched[i - 1] = other[j - 1]; i--; j-- }
                1 -> { i-- }
                else -> { insertions[i].add(other[j - 1]); j-- }
            }
        }
        for (list in insertions) list.reverse()
        return Alignment(matched, insertions)
    }

    private fun appendIfNotDup(out: MutableList<String>, token: String) {
        if (out.isNotEmpty() && normNum(out.last()) == normNum(token)) return
        out.add(token)
    }

    private fun fuseTwo(w1: List<String>, w2: List<String>, lang: String): String {
        val al = alignToBackbone(w1, w2)
        val out = mutableListOf<String>()
        for (i in 0..w1.size) {
            for (ins in al.insertions[i]) {
                if (ins.length >= 2 && tokenScore(ins, lang) >= 4.0) appendIfNotDup(out, ins)
            }
            if (i < w1.size) {
                val a = w1[i]
                val b = al.matched[i]
                if (b != null) {
                    val chosen = if (normNum(a) == normNum(b)) preferForm(a, b)
                    else if (tokenScore(a, lang) >= tokenScore(b, lang)) a else b
                    appendIfNotDup(out, chosen)
                } else if (a.length >= 2 && tokenScore(a, lang) >= 4.0) {
                    appendIfNotDup(out, a)
                }
            }
        }
        return out.joinToString(" ")
    }

    private fun fuseMulti(hyps: List<List<String>>, lang: String): String {
        // Choose backbone with best average lexicon plausibility (tie-break toward median length).
        val sortedLens = hyps.map { it.size }.sorted()
        val medianLen = sortedLens[sortedLens.size / 2]
        var baseIdx = 0
        var bestBackbone = Double.NEGATIVE_INFINITY
        for (idx in hyps.indices) {
            val h = hyps[idx]
            val meanScore = h.sumOf { tokenScore(it, lang) } / h.size.coerceAtLeast(1)
            val lenPenalty = kotlin.math.abs(h.size - medianLen) * 0.15
            val sc = meanScore - lenPenalty
            if (sc > bestBackbone) { bestBackbone = sc; baseIdx = idx }
        }
        val base = hyps[baseIdx]
        val alignments = hyps.indices.filter { it != baseIdx }.map { alignToBackbone(base, hyps[it]) }
        val out = mutableListOf<String>()
        for (i in 0..base.size) {
            // Keep insertions in gap i when at least 2 non-backbone passes agree there is missing speech.
            val nonEmptyGaps = alignments.map { it.insertions[i] }.filter { it.isNotEmpty() }
            if (nonEmptyGaps.size >= 2) {
                val gapFused = fuseTwo(nonEmptyGaps[0], nonEmptyGaps[1], lang)
                if (gapFused.isNotEmpty()) {
                    for (tok in gapFused.split(WHITESPACE)) {
                        if (tok.isNotEmpty()) appendIfNotDup(out, tok)
                    }
                }
            }
            if (i < base.size) {
                val votes = mutableListOf(base[i])
                for (al in alignments) al.matched[i]?.let(votes::add)
                if (votes.size >= 2) {
                    appendIfNotDup(out, pickBest(votes, lang))
                } else if (tokenScore(base[i], lang) >= 7.0) {
                    // Single-pass token kept only when strongly supported (proper noun or digit).
                    appendIfNotDup(out, base[i])
                }
            }
        }
        return out.joinToString(" ")
    }
}
