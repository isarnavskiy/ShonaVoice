package dev.nikita.voice

/** Checks on recognized text before it is translated in continuous and simultaneous modes. */
internal object SpeechFilter {
    private val shonaVowels = "aeiou".toSet()
    private val russianVowels = "аеёиоуыэюя".toSet()

    /**
     * False for typical recognizer output on noise, breathing or the app's own echo: no vowel,
     * a single repeated letter, or far fewer letters than the audio could hold.
     */
    fun plausible(text: String, lang: String, seconds: Double): Boolean {
        val letters = text.lowercase().filter { it.isLetter() }
        if (letters.length < 2) return false
        // Letters of the other script mean the recognizer heard something else, often the app's own voice.
        val foreign = if (lang == "sna") letters.count { it in 'а'..'я' || it == 'ё' } else letters.count { it in 'a'..'z' }
        if (foreign > 0) return false
        val vowels = if (lang == "sna") shonaVowels else russianVowels
        if (letters.none { it in vowels }) return false
        val top = letters.groupingBy { it }.eachCount().values.max()
        if (letters.length >= 4 && top * 10 > letters.length * 6) return false
        if (seconds >= 3.0 && letters.length < 3) return false
        if (letters.length > seconds * 30 + 10) return false
        return true
    }

    // Explicit letter boundaries: \b is ASCII-only in some regex engines.
    private const val START = "(?<![\\p{L}])"
    private const val END = "(?![\\p{L}])"

    private val russianFixes = listOf(
        // MMS often drops one of a doubled consonant. These stems are unambiguous in Russian.
        Regex("(?iu)${START}рус(к)") to "русс$1",
        Regex("(?iu)${START}белорус(к)") to "белорусс$1",
        Regex("(?iu)${START}роси(я|и|ю|ей|йск)") to "росси$1",
        Regex("(?iu)${START}прогам") to "програм",
        Regex("(?iu)${START}програм(?!м)") to "программ",
        Regex("(?iu)${START}клас(?![сcт])") to "класс",
        Regex("(?iu)${START}груп(а|ы|е|у|ой|ам|ах|ами)$END") to "групп$1",
        Regex("(?iu)${START}сум(а|ы|е|у|ой)$END") to "сумм$1",
        Regex("(?iu)${START}адресс") to "адрес",
    )

    /** Repairs frequent spelling slips of the Russian recognizer that derail translation. */
    fun fixRussian(text: String): String {
        var result = text
        for ((pattern, replacement) in russianFixes) {
            result = pattern.replace(result) { match ->
                val fixed = replacement.replace("$1", match.groupValues.getOrElse(1) { "" })
                if (match.value.first().isUpperCase()) fixed.replaceFirstChar { it.uppercaseChar() } else fixed
            }
        }
        return result
    }

    private val letterDigitSplit = Regex("(?<=[A-Za-z])(?=\\d)")
    private val digitLetterSplit = Regex("(?<=\\d)(?=[A-Za-z])(?!st\\b|nd\\b|rd\\b|th\\b)", RegexOption.IGNORE_CASE)
    private val gradBeforeDigit = Regex("(?i)${START}grad(?=\\s+\\d)")

    /** Unambiguous Zimbabwean cities, provinces, countries and institutions that NLLB misreads in lowercase. */
    private val shonaProperNouns = mapOf(
        "harare" to "Harare",
        "rusape" to "Rusape",
        "kadoma" to "Kadoma",
        "chakari" to "Chakari",
        "chikwaka" to "Chikwaka",
        "bulawayo" to "Bulawayo",
        "mutare" to "Mutare",
        "gweru" to "Gweru",
        "kwekwe" to "Kwekwe",
        "masvingo" to "Masvingo",
        "chinhoyi" to "Chinhoyi",
        "chitungwiza" to "Chitungwiza",
        "marondera" to "Marondera",
        "bindura" to "Bindura",
        "hwange" to "Hwange",
        "kariba" to "Kariba",
        "zvishavane" to "Zvishavane",
        "chegutu" to "Chegutu",
        "shurugwi" to "Shurugwi",
        "norton" to "Norton",
        "gokwe" to "Gokwe",
        "beitbridge" to "Beitbridge",
        "karoi" to "Karoi",
        "chipinge" to "Chipinge",
        "nyanga" to "Nyanga",
        "chiredzi" to "Chiredzi",
        "mashonaland" to "Mashonaland",
        "matabeleland" to "Matabeleland",
        "manicaland" to "Manicaland",
        "midlands" to "Midlands",
        "zimbabwe" to "Zimbabwe",
        "russia" to "Russia",
        "rashiya" to "Russia",
        "moscow" to "Moscow",
        "moskva" to "Moscow",
        "africa" to "Africa",
        "afrika" to "Africa",
        "zambia" to "Zambia",
        "mozambique" to "Mozambique",
        "botswana" to "Botswana",
        "malawi" to "Malawi",
        "namibia" to "Namibia",
        "kenya" to "Kenya",
        "tanzania" to "Tanzania",
        "uganda" to "Uganda",
        "ethiopia" to "Ethiopia",
        "nigeria" to "Nigeria",
        "ghana" to "Ghana",
        "china" to "China",
        "india" to "India",
        "london" to "London",
        "dubai" to "Dubai",
        "johannesburg" to "Johannesburg",
        "pretoria" to "Pretoria",
        "opc" to "OPC",
        "zrp" to "ZRP",
        "zdf" to "ZDF",
        "zinara" to "ZINARA",
        "zesa" to "ZESA",
    )

    private val shonaProperRegex = Regex(
        "(?i)${START}(kwa|ku|mu|pa|ne|va|ve|che|ze|re|ye)?(${shonaProperNouns.keys.joinToString("|")})$END"
    )

    /**
     * Cleans lowercase MMS output on Shona: separates glued digits (grad5 -> grade 5, 10km -> 10 km)
     * and restores casing on Zimbabwean cities, countries and institutions (muharare -> muHarare,
     * kwarusape -> kwaRusape) so NLLB translates them as proper nouns rather than common words.
     */
    fun fixShona(text: String): String {
        var result = letterDigitSplit.replace(text, " ")
        result = digitLetterSplit.replace(result, " ")
        result = gradBeforeDigit.replace(result, "grade")
        result = shonaProperRegex.replace(result) { match ->
            val prefix = match.groupValues[1]
            val stem = match.groupValues[2].lowercase()
            val proper = shonaProperNouns[stem] ?: match.groupValues[2]
            prefix + proper
        }
        return result
    }
}
