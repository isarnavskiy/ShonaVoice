package dev.nikita.voice

import java.text.Normalizer

/**
 * EveryVoice learned from Shona Bible readings and knows only the letters used there: no l, q or x,
 * no accented, Cyrillic or other letters. Spell every other letter with the closest letters the voice
 * knows, so any text can be read aloud instead of failing on one name or loanword.
 */
internal object EveryVoiceText {
    // Shona speakers pronounce loanword l as r (Lusaka → Rusaka); q and x are read as in English loans.
    private val latin = mapOf(
        'l' to "r", 'q' to "k", 'x' to "ks",
        'ß' to "ss", 'æ' to "e", 'œ' to "e", 'ø' to "o", 'ð' to "d", 'þ' to "t", 'đ' to "d", 'ħ' to "h",
        'ı' to "i", 'ł' to "r", 'ŋ' to "n'", 'ɲ' to "ny", 'ə' to "e", 'ɛ' to "e", 'ɔ' to "o", 'ʃ' to "sh",
        'ɓ' to "b", 'ɗ' to "d", 'ƙ' to "k", 'ƴ' to "y", 'ſ' to "s", 'ĸ' to "k", 'ɑ' to "a", 'ɪ' to "i",
        'ʊ' to "u", 'ʌ' to "a", 'θ' to "t", 'χ' to "h", 'ɣ' to "g", 'ɾ' to "r", 'ʁ' to "r",
    )

    // Russian, Ukrainian and Belarusian letters, spelled as a Shona reader would say them.
    private val cyrillic = mapOf(
        'а' to "a", 'б' to "b", 'в' to "v", 'г' to "g", 'д' to "d", 'е' to "e", 'ё' to "yo", 'ж' to "zh",
        'з' to "z", 'и' to "i", 'й' to "y", 'к' to "k", 'л' to "r", 'м' to "m", 'н' to "n", 'о' to "o",
        'п' to "p", 'р' to "r", 'с' to "s", 'т' to "t", 'у' to "u", 'ф' to "f", 'х' to "h", 'ц' to "ts",
        'ч' to "ch", 'ш' to "sh", 'щ' to "sh", 'ъ' to "", 'ы' to "i", 'ь' to "", 'э' to "e", 'ю' to "yu",
        'я' to "ya", 'і' to "i", 'ї' to "yi", 'є' to "ye", 'ґ' to "g", 'ў' to "u",
    )

    private val greek = mapOf(
        'α' to "a", 'β' to "v", 'γ' to "g", 'δ' to "d", 'ε' to "e", 'ζ' to "z", 'η' to "i", 'θ' to "t",
        'ι' to "i", 'κ' to "k", 'λ' to "r", 'μ' to "m", 'ν' to "n", 'ξ' to "ks", 'ο' to "o", 'π' to "p",
        'ρ' to "r", 'σ' to "s", 'ς' to "s", 'τ' to "t", 'υ' to "i", 'φ' to "f", 'χ' to "h", 'ψ' to "ps",
        'ω' to "o",
    )

    // Signs read as words; other signs become a short pause.
    private val signs = mapOf('&' to "ne", '@' to "pa", '+' to "purasi", '%' to "muzana", '$' to "dhora")

    /**
     * [supported] tells whether the voice has a token for a character. [script] spells a run of letters
     * from scripts without a table here (Chinese, Arabic, Hindi…) in Latin; on Android it is ICU's
     * transliterator and may return the text unchanged.
     */
    fun spell(text: String, supported: (Char) -> Boolean, script: (String) -> String = { it }): String {
        // NFKC turns ligatures, full-width forms and superscripts into plain characters.
        val plain = Normalizer.normalize(text, Normalizer.Form.NFKC)
        val out = StringBuilder(plain.length + 8)
        var i = 0
        while (i < plain.length) {
            if (plain[i].isLetter() && !known(plain[i], supported)) {
                var end = i
                while (end < plain.length && (plain[end].isLetter() || Character.getType(plain[end]) ==
                        Character.NON_SPACING_MARK.toInt()) && !known(plain[end], supported)) end++
                val run = plain.substring(i, end)
                val latin = runCatching { script(run) }.getOrDefault(run)
                // Spell the transliteration once more; letters still unknown are skipped.
                if (latin != run) append(out, latin, supported)
                else if (out.isNotEmpty() && !out.last().isWhitespace()) out.append(' ')
                i = end
                continue
            }
            val end = if (Character.isHighSurrogate(plain[i]) && i + 1 < plain.length) i + 2 else i + 1
            append(out, plain.substring(i, end), supported)
            i = end
        }
        return out.toString().replace(Regex("[ \\t]{2,}"), " ").trim()
    }

    private fun append(out: StringBuilder, piece: String, supported: (Char) -> Boolean) {
        for (original in piece) {
            val lower = original.lowercaseChar()
            // Ё and Й are letters of their own: map them before accents are stripped.
            if (!supported(original) && (lower in cyrillic || lower in greek || lower in latin)) {
                out.append(letter(original, supported))
                continue
            }
            for (c in Normalizer.normalize(original.toString(), Normalizer.Form.NFD)) {
                // Accents carry no sound the voice knows: é is read as e.
                if (Character.getType(c) == Character.NON_SPACING_MARK.toInt()) continue
                when {
                    supported(c) -> out.append(c)
                    c.isWhitespace() -> out.append(if (c == '\n' || c == '\r') c else ' ')
                    c.isLetter() -> out.append(letter(c, supported))
                    c in signs -> {
                        if (out.isNotEmpty() && !out.last().isWhitespace()) out.append(' ')
                        out.append(signs.getValue(c)).append(' ')
                    }
                    else -> if (out.isNotEmpty() && !out.last().isWhitespace()) out.append(' ')
                }
            }
        }
    }

    private fun known(c: Char, supported: (Char) -> Boolean): Boolean {
        if (supported(c) || !c.isLetter()) return true
        val base = Normalizer.normalize(c.toString(), Normalizer.Form.NFD)
            .filter { Character.getType(it) != Character.NON_SPACING_MARK.toInt() }
        if (base.isNotEmpty() && base.all { supported(it) || supported(it.lowercaseChar()) || supported(it.uppercaseChar()) }) return true
        val lower = base.lowercase()
        return lower.length == 1 && (lower[0] in latin || lower[0] in cyrillic || lower[0] in greek)
    }

    private fun letter(c: Char, supported: (Char) -> Boolean): String {
        val lower = c.lowercaseChar()
        val upper = c.isUpperCase()
        val spelled = when {
            supported(lower) -> return if (upper && supported(lower.uppercaseChar())) lower.uppercaseChar().toString() else lower.toString()
            supported(c.uppercaseChar()) -> return c.uppercaseChar().toString()
            else -> latin[lower] ?: cyrillic[lower] ?: greek[lower]
        } ?: return " " // A letter of a script the transliterator could not spell: skip it.
        val word = spelled.filter(supported).ifEmpty { spelled.filter { supported(it.uppercaseChar()) } }
        if (!upper || word.isEmpty()) return word
        val head = word[0].uppercaseChar()
        return (if (supported(head)) head.toString() else word[0].toString()) + word.substring(1)
    }
}
