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
    private val gradBeforeNumber = Regex(
        "(?i)${START}grad(?=\\s+(?:\\d|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)$END)"
    )
    private val greatInSchoolGrade = Regex(
        "(?i)${START}(kusvika|from|ndabva|kubva)\\s+great(?=\\s+(?:[1-7]|one|two|three|four|five|six|seven)$END)"
    )
    private val brokenTenBeforeUnit = Regex(
        "(?i)${START}(?:t\\s+0|1\\s+e\\s+0)(?=\\s+(?:km|kilometres?|kilometers?|komita|kilomita|metres?|meters?)$END)"
    )
    private val kmAfterDigit = Regex("(?i)(?<!\\d)(\\d+)\\s+(?:komita|kilomita)$END")
    private val omniTwoRegex = Regex("(?i)(?<![\\p{L}\\d])2\\s+wo$END")
    private val omniFiveRegex = Regex("(?i)(?<![\\p{L}\\d])5\\s+ive$END")
    private val omniOpicRegex = Regex("(?i)${START}(zveku|neku|ku|mu|pa)?opic$END")
    private val omniRasiaRegex = Regex("(?i)${START}(zveku|neku|ku|mu|pa)?rasia$END")
    private val omniMoPlaceRegex = Regex("(?i)${START}mo(harare|rusape|kadoma|zimbabwe)$END")
    private val omniKukoPlaceRegex = Regex("(?i)${START}kuko(harare|rusape|kadoma|opc)$END")
    // Zero-collision phonetic repairs verified against 404k secular Shona corpus words.
    private val ndobvaPrefixRegex = Regex("(?i)${START}(?:ndopva|ndopfa|nopva|dopva)(?=[a-z]{4,}|$END)")
    private val bakeryPhoneticRegex = Regex("(?i)${START}(zveku|neku|ku|mu|pa)?(?:bekari|bhekari)$END")
    private val boardingSchoolRegex = Regex("(?i)${START}(?:boading|bodin)\\s+(?:school|schuol)$END")
    private val boardingOnlyRegex = Regex("(?i)${START}boading$END")
    private val kilometresPhoneticRegex = Regex("(?i)${START}(?:kilomiters|kilomitas|kilomites)$END")
    private val differentiPhoneticRegex = Regex("(?i)${START}differenti$END")
    private val kwaRusapePhoneticRegex = Regex("(?i)${START}kwarisap[ei]$END")
    private val makuseniSeniRegex = Regex("(?i)${START}makuseniseni$END")
    private val bhururuPhoneticRegex = Regex("(?i)${START}bhuru\\s+rwangu$END")
    private val monthsPhoneticRegex = Regex(
        "(?i)(?<![\\p{L}])(\\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\\s+(?:monsi|mons|monz|manzi|manz)$END"
    )
    private val multiSpaceRegex = Regex(" {2,}")

    /** Full Shona simple and compound locative/associative prefixes (longest first). */
    private const val SHONA_PREFIXES =
        "zveku|dzeku|neku|paku|veku|weku|yeku|cheku|reku|seku|" +
        "zvemu|dzemu|nemu|pamu|vemu|wemu|yemu|chemu|remu|" +
        "zvekwa|dzekwa|nekwa|vekwa|wekwa|yekwa|chekwa|rekwa|" +
        "zvoku|dzoku|noku|voku|woku|yoku|choku|roku|" +
        "zvomu|dzomu|nomu|vomu|zvokwa|dzokwa|nokwa|vokwa|" +
        "kuku|kwa|ku|mu|pa|ne|na|va|ve|we|ye|che|ze|re|se|zve|dze"

    /** Locative forms of Chakari (0 collisions in 500k Shona corpus; bare 'chakare' means 'old' and is untouched). */
    private val locativeChakariRegex = Regex("(?i)${START}(zveku|neku|ku|mu|pa)chakare$END")

    /** Shona proclitics glued to unambiguous English Shonglish words (corpus-verified zero native collisions). */
    private val shonglishProcliticRegex = Regex(
        "(?i)${START}(zveku|neku|ku|mu|pa|ne|na|zve|dze|ve|we|ye|che|re)(" +
        "life|school|grade|boarding|company|bakery|hospital|clinic|office|bank|shop|store|market|" +
        "hotel|restaurant|station|airport|border|church|business|meeting|manager|director|doctor|" +
        "teacher|student|engineer|mechanic|police|army|military|academy|college|university|factory|" +
        "government|president|minister|project|contract|phone|whatsapp|internet|network|battery|" +
        "charger|ticket|passport|visa|document|documents|family|brother|sister|problem|problems|" +
        "different|perfect|months|years|kilometres|kilometers|minutes|hours|dollars|money|number|" +
        "paper|water|bread|sugar|village|town|city|country|house|home|room|road|street|bridge|truck" +
        ")$END"
    )

    /** Unambiguous Zimbabwean cities, suburbs, provinces, countries and institutions that NLLB misreads in lowercase. */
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
        "epworth" to "Epworth",
        "chivhu" to "Chivhu",
        "murewa" to "Murewa",
        "mutoko" to "Mutoko",
        "mvuma" to "Mvuma",
        "mvurwi" to "Mvurwi",
        "shamva" to "Shamva",
        "glendale" to "Glendale",
        "mazowe" to "Mazowe",
        "banket" to "Banket",
        "gutu" to "Gutu",
        "bikita" to "Bikita",
        "zaka" to "Zaka",
        "mwenezi" to "Mwenezi",
        "rutenga" to "Rutenga",
        "esigodini" to "Esigodini",
        "filabusi" to "Filabusi",
        "gwanda" to "Gwanda",
        "plumtree" to "Plumtree",
        "lupane" to "Lupane",
        "chimanimani" to "Chimanimani",
        "mbare" to "Mbare",
        "highfield" to "Highfield",
        "dzivarasekwa" to "Dzivarasekwa",
        "borrowdale" to "Borrowdale",
        "avondale" to "Avondale",
        "mufakose" to "Mufakose",
        "mabvuku" to "Mabvuku",
        "hatcliffe" to "Hatcliffe",
        "seke" to "Seke",
        "zengesa" to "Zengesa",
        "parirenyatwa" to "Parirenyatwa",
        "mpilo" to "Mpilo",
        "mashonaland" to "Mashonaland",
        "matabeleland" to "Matabeleland",
        "manicaland" to "Manicaland",
        "midlands" to "Midlands",
        "zimbabwe" to "Zimbabwe",
        "russia" to "Russia",
        "rashiya" to "Russia",
        "moscow" to "Moscow",
        "moskva" to "Moscow",
        "petersburg" to "Petersburg",
        "ukraine" to "Ukraine",
        "belarus" to "Belarus",
        "kazakhstan" to "Kazakhstan",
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
        "angola" to "Angola",
        "lesotho" to "Lesotho",
        "eswatini" to "Eswatini",
        "swaziland" to "Swaziland",
        "congo" to "Congo",
        "rwanda" to "Rwanda",
        "burundi" to "Burundi",
        "somalia" to "Somalia",
        "sudan" to "Sudan",
        "egypt" to "Egypt",
        "china" to "China",
        "india" to "India",
        "japan" to "Japan",
        "germany" to "Germany",
        "france" to "France",
        "britain" to "Britain",
        "england" to "England",
        "america" to "America",
        "canada" to "Canada",
        "australia" to "Australia",
        "brazil" to "Brazil",
        "london" to "London",
        "dubai" to "Dubai",
        "johannesburg" to "Johannesburg",
        "pretoria" to "Pretoria",
        "opc" to "OPC",
        "zrp" to "ZRP",
        "zdf" to "ZDF",
        "zinara" to "ZINARA",
        "zesa" to "ZESA",
        "zimra" to "ZIMRA",
        "zimsec" to "ZIMSEC",
        "zupco" to "ZUPCO",
        "econet" to "Econet",
        "netone" to "NetOne",
        "telecel" to "Telecel",
        "ecocash" to "EcoCash",
        "innbucks" to "InnBucks",
        "nssa" to "NSSA",
        "zacc" to "ZACC",
        "zbc" to "ZBC",
        "whatsapp" to "WhatsApp",
    )

    private val shonaProperRegex = Regex(
        "(?i)${START}($SHONA_PREFIXES)?(${shonaProperNouns.keys.joinToString("|")})$END"
    )

    /**
     * Cleans lowercase ASR output on Shona (OmniASR and MMS): separates glued digits (grad5 -> grade 5,
     * 10km -> 10 km), repairs OmniASR digit-word splits and zero-collision phonetic slips (2 wo -> two,
     * 5 ive -> five, kuopic -> kuOPC, kurasia -> kuRussia, ndopva... -> ndobva ..., bekari -> bakery,
     * boading school -> boarding school, two monsi -> two months), splits Shona proclitics glued to
     * English Shonglish words (nelife -> ne life), splits long glued OOV words via [ShonaLexicon]
     * (makoreanokwana -> makore anokwana, kukadomauko -> kuKadoma uko, iridifferent -> iri different),
     * and restores casing on Zimbabwean cities, countries and institutions.
     */
    fun fixShona(text: String): String {
        var result = letterDigitSplit.replace(text, " ")
        result = digitLetterSplit.replace(result, " ")
        result = omniTwoRegex.replace(result) { "two" }
        result = omniFiveRegex.replace(result) { "five" }
        result = omniOpicRegex.replace(result) { match -> "${match.groupValues[1]}OPC" }
        result = omniRasiaRegex.replace(result) { match -> "${match.groupValues[1]}Russia" }
        result = omniMoPlaceRegex.replace(result) { match ->
            "mu${shonaProperNouns[match.groupValues[1].lowercase()] ?: match.groupValues[1]}"
        }
        result = omniKukoPlaceRegex.replace(result) { match ->
            "ku${shonaProperNouns[match.groupValues[1].lowercase()] ?: match.groupValues[1]}"
        }
        result = gradBeforeNumber.replace(result) { "grade" }
        result = greatInSchoolGrade.replace(result) { match -> "${match.groupValues[1]} grade" }
        result = brokenTenBeforeUnit.replace(result) { "10" }
        result = kmAfterDigit.replace(result) { match -> "${match.groupValues[1]} km" }
        result = ndobvaPrefixRegex.replace(result) { "ndobva " }
        result = bakeryPhoneticRegex.replace(result) { match ->
            val p = match.groupValues[1]
            if (p.isNotEmpty()) "$p bakery" else "bakery"
        }
        result = boardingSchoolRegex.replace(result) { "boarding school" }
        result = boardingOnlyRegex.replace(result) { "boarding" }
        result = kilometresPhoneticRegex.replace(result) { "kilometres" }
        result = differentiPhoneticRegex.replace(result) { "different" }
        result = kwaRusapePhoneticRegex.replace(result) { "kwaRusape" }
        result = makuseniSeniRegex.replace(result) { "makuseni-seni" }
        result = bhururuPhoneticRegex.replace(result) { "bhururu wangu" }
        result = monthsPhoneticRegex.replace(result) { match -> "${match.groupValues[1]} months" }
        result = multiSpaceRegex.replace(result, " ").trim()
        result = locativeChakariRegex.replace(result) { match -> "${match.groupValues[1]}Chakari" }
        result = shonglishProcliticRegex.replace(result) { match ->
            val word = if (match.groupValues[2].equals("whatsapp", ignoreCase = true)) "WhatsApp" else match.groupValues[2]
            "${match.groupValues[1]} $word"
        }
        result = applyProperNouns(result)
        result = ShonaLexicon.splitGlued(result)
        result = applyProperNouns(result)
        return result
    }

    private fun applyProperNouns(text: String): String =
        shonaProperRegex.replace(text) { match ->
            val rawPrefix = match.groupValues[1]
            val prefix = if (rawPrefix.equals("kuku", ignoreCase = true)) rawPrefix.take(2) else rawPrefix
            val stem = match.groupValues[2].lowercase()
            val proper = shonaProperNouns[stem] ?: match.groupValues[2]
            prefix + proper
        }

    /**
     * Removes 1..3 overlapping boundary words at the start of [current] when they repeat the end of
     * [previous] (caused by the 450 ms chunk overlap in [MainActivity.retranslate]).
     */
    fun dedupeOverlap(previous: String, current: String): String {
        val prevWords = previous.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        val curWords = current.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        if (prevWords.isEmpty() || curWords.size <= 1) return current.trim()
        val maxK = minOf(3, prevWords.size, curWords.size - 1)
        for (k in maxK downTo 1) {
            var allMatch = true
            for (j in 0 until k) {
                val a = prevWords[prevWords.size - k + j].lowercase().filter { it.isLetterOrDigit() }
                val b = curWords[j].lowercase().filter { it.isLetterOrDigit() }
                if (a.isEmpty() || b.isEmpty()) { allMatch = false; break }
                if (a != b && !(a.length >= 4 && b.length >= 4 && levenshteinSim(a, b) >= 0.80)) {
                    allMatch = false
                    break
                }
            }
            if (allMatch) return curWords.drop(k).joinToString(" ")
        }
        return current.trim()
    }

    private fun levenshteinSim(a: String, b: String): Double {
        val n = a.length
        val m = b.length
        val dp = IntArray(m + 1) { it }
        for (i in 1..n) {
            var prev = dp[0]
            dp[0] = i
            for (j in 1..m) {
                val cur = dp[j]
                dp[j] = if (a[i - 1] == b[j - 1]) prev else 1 + minOf(prev, dp[j], dp[j - 1])
                prev = cur
            }
        }
        return 1.0 - dp[m].toDouble() / maxOf(n, m)
    }

    // Corpus-verified unambiguous English Shonglish cue words (zero native Shona collision).
    private val shonglishCueWords = setOf(
        "grade", "school", "boarding", "months", "month", "years", "year", "weeks", "week",
        "minutes", "minute", "hours", "hour", "days", "kilometres", "kilometers", "kilometre",
        "kilometer", "metres", "meters", "km", "bakery", "company", "perfect", "different",
        "military", "academy", "university", "college", "hospital", "clinic", "office", "police",
        "army", "business", "meeting", "manager", "director", "doctor", "teacher", "student",
        "engineer", "mechanic", "factory", "government", "president", "minister", "project",
        "contract", "phone", "whatsapp", "internet", "network", "battery", "charger", "ticket",
        "passport", "visa", "document", "documents", "family", "brother", "sister", "problem",
        "problems", "question", "answer", "money", "dollars", "dollar", "price", "market",
        "station", "airport", "border", "church", "hotel", "restaurant", "village", "town",
        "city", "country", "house", "home", "room", "road", "street", "bridge", "truck",
        "from", "after", "before", "until", "because", "maybe", "actually", "already", "always",
        "never", "really", "important", "possible", "difficult", "imagine", "life",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    )
    private val asciiTokenRegex = Regex("[A-Za-z0-9]+")

    /**
     * True when a Shona utterance contains clear English Shonglish insertions (>=2 unambiguous
     * English words, or >=1 English cue word alongside a number/digit). Used to route mixed
     * Shonglish speech through English (sn -> en -> ru) while keeping pure Shona direct.
     */
    fun isShonglish(text: String): Boolean {
        var hits = 0
        var hasDigit = false
        for (m in asciiTokenRegex.findAll(text)) {
            val tok = m.value.lowercase()
            if (tok.any { it in '0'..'9' }) hasDigit = true
            if (tok in shonglishCueWords) {
                hits++
                if (hits >= 2) return true
            }
        }
        return hits >= 1 && hasDigit
    }

    private data class GlossaryRule(val regex: Regex, val replacement: String, val keepPrefix: Boolean, val length: Int)
    private val singleLatinWord = Regex("[A-Za-z][A-Za-z0-9'-]*")
    private val glossarySplit = Regex("\\s*(?:=|->)\\s*")
    @Volatile private var glossaryRules: List<GlossaryRule> = emptyList()

    /**
     * Loads user-defined names and replacement rules (one per line: either `Name` or `wrong = right`).
     * Returns the number of active compiled rules.
     */
    fun setGlossary(raw: String): Int {
        val compiled = mutableListOf<GlossaryRule>()
        for (line in raw.lineSequence()) {
            if (compiled.size >= 200) break
            val clean = line.trim().take(200)
            if (clean.isEmpty() || clean.startsWith("#")) continue
            val parts = glossarySplit.split(clean, limit = 2)
            if (parts.size == 2) {
                val left = parts[0].trim()
                val right = parts[1].trim()
                if (left.isEmpty() || right.isEmpty()) continue
                val regex = runCatching { Regex("(?iu)${START}${Regex.escape(left)}$END") }.getOrNull() ?: continue
                compiled.add(GlossaryRule(regex, right, keepPrefix = false, length = left.length))
            } else {
                val term = clean
                val keepPrefix = singleLatinWord.matches(term)
                val regex = runCatching {
                    if (keepPrefix) Regex("(?i)${START}($SHONA_PREFIXES)?${Regex.escape(term)}$END")
                    else Regex("(?iu)${START}${Regex.escape(term)}$END")
                }.getOrNull() ?: continue
                compiled.add(GlossaryRule(regex, term, keepPrefix = keepPrefix, length = term.length))
            }
        }
        compiled.sortByDescending { it.length }
        glossaryRules = compiled
        return compiled.size
    }

    /** Applies user glossary rules using lambda replacement so `$` or `\` in user text can never throw. */
    fun applyGlossary(text: String): String {
        val rules = glossaryRules
        if (rules.isEmpty() || text.isBlank()) return text
        var result = text
        for (rule in rules) {
            result = rule.regex.replace(result) { match ->
                if (rule.keepPrefix) {
                    val rawPrefix = match.groupValues[1]
                    val prefix = if (rawPrefix.equals("kuku", ignoreCase = true)) rawPrefix.take(2) else rawPrefix
                    prefix + rule.replacement
                } else {
                    rule.replacement
                }
            }
        }
        return result
    }
}
