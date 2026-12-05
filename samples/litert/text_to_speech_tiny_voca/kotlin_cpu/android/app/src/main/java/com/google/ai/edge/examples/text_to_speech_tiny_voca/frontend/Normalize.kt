/*
 * Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Kotlin port of dizione src/dizione/normalize.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

internal sealed interface WrittenToken
internal data class WrittenWord(
    val text: String,
    val attach: Boolean = false,
    val raw: String = "",
    val spell: Boolean = false,
    val phones: Pronunciation? = null,
) : WrittenToken
internal data class Punctuation(val mark: String) : WrittenToken

internal class TextNormalizer(tables: Tables, private val isWord: (String) -> Boolean) {
    private val abbreviations = tables.rows("abbreviations.txt").associate { it[0] to (it[1] to it[2]) }
    private val chatRows = tables.rows("chat.txt")
    private val chat = chatRows.associate { it[0] to it.getOrElse(1) { "-" } }
    private val replies = chatRows.filter { it.getOrNull(2) == "alone" }.map { it[0] }.toSet()
    private val endings = tables.mapping("endings.txt")
    private val figures = Figures(tables, isWord, ::chatForm)

    private fun dayRange(match: MatchResult, text: String): String {
        fun name(spelling: String): String {
            val key = spelling.lowercase()
            return abbreviations[key]?.second ?: days[key] ?: spelling
        }
        val end = match.g(4).isNotEmpty() && beginsSentence(text.substring(match.end).pyLstrip())
        return "${name(match.g(1))} to ${name(match.g(3))}" + if (end) " ." else ""
    }

    private fun addressPart(part: String): String {
        val lower = part.lowercase()
        if (part.length > 1 && isWord(lower) && (part.length > 2 || lower in shortWords)) return part
        return if (part.length <= 3) spelled(part) else part
    }

    private fun spokenAddress(core: String): String {
        val pieces = rx("""[A-Za-z]+|\d+|.""").findAll(core).map { it.value }.toList()
        val mail = '@' in core
        var host = false
        val out = ArrayList<String>()
        for ((index, piece) in pieces.withIndex()) {
            val following = pieces.getOrElse(index + 1) { "" }
            if (piece == "@") host = true
            val lower = piece.lowercase()
            when {
                piece.decimal() -> out.add(NumberWords.addressDigits(piece))
                !piece.alpha() -> out.add(separators[piece].orEmpty())
                index > 0 && pieces[index - 1] == "." && (host || !mail) &&
                    (following in setOf("", "/", ":", "?", "#") || (piece.length <= 3 && (lower in endings || !isWord(lower)))) ->
                    out.add(if (endings[lower] == "word") lower else spelled(piece))
                else -> {
                    val letters = StringBuilder()
                    for (part in rx("""[A-Z]?[a-z]+|[A-Z]+(?![a-z])""").findAll(piece).map { it.value }) {
                        val spoken = addressPart(part)
                        if (spoken.startsWith(SPELL)) {
                            letters.append(part)
                            continue
                        }
                        if (letters.isNotEmpty()) {
                            out.add(spelled(letters.toString()))
                            letters.clear()
                        }
                        out.add(spoken)
                    }
                    if (letters.isNotEmpty()) out.add(spelled(letters.toString()))
                }
            }
        }
        return out.filter { it.isNotEmpty() }.joinToString(" ")
    }

    private fun address(match: MatchResult): String {
        val whole = match.value
        val text = whole.trimEnd('.', ',', ';', ':', '!', '?', ')')
        val tail = whole.substring(text.length)
        if (match.g(3).isNotEmpty()) {
            val ending = match.g(6)
            val known = ending.lowercase() in endings
            val marked = match.g(4).isNotEmpty() || match.g(7).isNotEmpty() || '_' in match.g(5)
            if (!(known || (marked && ending.length <= 5 && (ending.lower() || ending.upper()) && !isWord(ending.lowercase())))) {
                return whole
            }
        }
        val core = rx("""^(?:https?://)?(?:www\.)?""").replaceFirst(text, "").trimEnd('/')
        return " ${spokenAddress(core)} $tail"
    }

    private fun chatForm(match: MatchResult): String {
        val said = chat[match.value.lowercase()] ?: return match.value
        if (said == "-") return " "
        return said.words().joinToString(" ", " ", " ") { if (it.startsWith('*')) spelled(it.drop(1)) else it }
    }

    private fun inline(match: MatchResult, found: MutableList<Pair<String, Pronunciation>>): String {
        val symbols = match.g(2).words()
        if (symbols.isEmpty() || symbols.all { it.length == 1 && it[0].code < 128 }) return match.value
        val phones = try {
            if (Convert.isArpabet(symbols)) Convert.convert("", symbols) else Phones.parse(match.g(2))
        } catch (_: IllegalArgumentException) {
            return match.value
        }
        val code = INLINE_BASE + found.size
        found.add(match.g(1) to phones)
        return " $INLINE${String(Character.toChars(code))}$INLINE "
    }

    private fun dotted(match: MatchResult, text: String): String {
        val letters = match.value.replace(".", "")
        val spoken = when (letters.lowercase()) {
            "eg" -> "for example"
            "ie" -> "that is"
            else -> spelled(letters.uppercase())
        }
        val end = beginsSentence(text.substring(match.end).pyLstrip()) && match.value.endsWith('.')
        return " $spoken" + if (end) " . " else " "
    }

    private fun abbreviation(match: MatchResult, text: String): String {
        val token = match.g(1)
        val stop = match.g(2).isNotEmpty()
        val key = token.lowercase()
        val following = text.substring(match.end)
        val next = rx("""\s*([A-Za-z]+|\d)""").prefix(following)?.g(1)
        val capitalNext = next?.nextAfter(0)?.upper() == true
        val prefix = text.substring(0, match.start)
        val capitalBefore = rx("""[A-Z][a-z]+\s+$""").containsMatchIn(prefix)
        if (key in setOf("st", "dr") && token[0].isUpperCase()) {
            if (capitalNext && (stop || key == "dr")) return if (key == "st") " saint " else " doctor "
            if (capitalBefore && stop) {
                return (if (key == "st") " street" else " drive") + if (following.pyStrip().isEmpty()) " ." else " "
            }
            return match.value
        }
        val (kind, words) = abbreviations[key] ?: return match.value
        val numberNext = next?.decimal() == true
        when {
            kind == "title" -> if (!(token[0].isUpperCase() && (capitalNext || stop))) return match.value
            kind == "number" -> {
                val previous = rx("""([A-Za-z]+)\.?\s+$""").find(prefix)?.g(1)?.lowercase()
                if (!(stop && (numberNext || (key == "no" && previous in numbered)))) return match.value
            }
            !stop || (kind == "small" && token.upper()) -> return match.value
            key in ambiguousAbbreviations && !token[0].isUpperCase() && !numberNext ->
                if (!(key in setOf("max", "min", "est") && next?.firstOrNull()?.isLowerCase() == true)) return match.value
        }
        val spoken = if (key == "est" && !numberNext) "estimated" else words
        val end = kind != "title" && (following.pyStrip().isEmpty() || (capitalNext && next.lowercase() in sentenceStarters))
        return " $spoken" + if (end) " . " else " "
    }

    private fun rewrite(input: String, inlineForms: MutableList<Pair<String, Pronunciation>>): String {
        var text = figures.beforeNfkc(input)
            .replace("²", " squared ").replace("³", " cubed ").nfkc()
            .replace("⁄", "/").replace("−", " minus ")
        if (text.any { it.code >= 128 }) {
            text = accented.replace(text) {
                "{" + accentDecides.getValue(it.g(1).lowercase()) + (if (it.g(2).isNotEmpty()) " Z" else "") + "}"
            }
            text = buildString(text.length) { text.eachCodePoint { append(plainLetter(it)) } }
        }
        text = rx("""(?<=\d)–(?=\d)""").replace(text, "-")
        text = dayRangePattern.replace(text) { dayRange(it, text) }
        for ((old, new) in quotes) text = text.replace(old, new)
        text = rx("""([A-Za-z']+)?\{([^{}]*)\}""").replace(text) { inline(it, inlineForms) }
        text = text.replace('{', '(').replace('}', ')')
        text = addressPattern.replace(text, ::address)
        text = text.replace("→", " to ")
        text = emoji.replace(text, " ")
        text = emoticon.replace(text, " ")
        text = rx("""\.{3,}""").replace(text, "…")
        text = rx("""(?<=\d)\s-\s(?=\d[\d.,]*\s?=)""").replace(text, " minus ")
        text = rx("""(?<![\d.,/-])(\d[\d.,]*)-(?=\d[\d.,]*=)""").replace(text) { it.g(1) + " minus " }
        text = rx("""-{2,}|\s-\s""").replace(text, "—")
        text = rx("""(?iu)\bw/o\b""").replace(text, " without ")
        text = rx("""(?iu)\bw/(?=\s|$)""").replace(text, " with ")
        text = rx("""(?iu)\bn/a\b""").replace(text, " not applicable ")
        text = text.replace("'n'", " 'n ")
        if (rx("[<>≥≤≠]|!=").containsMatchIn(text)) text = markComparisons(text)
        if (digit.containsMatchIn(text)) text = figures.rewrite(text)
        return signs(text)
    }

    private fun signs(input: String): String {
        var text = namedLetters(input)
        if ('<' in text || '>' in text) text = joinedComparisons(text)
        text = rx("""(?<![\w-])($sizes)-($sizes)(?![\w-])""").replace(text) {
            " ${spelled(it.g(1))} to ${spelled(it.g(2))} "
        }
        text = rx("""#(?=\d)""").replace(text, " number ")
        text = rx("""#(?=[A-Z]{1,4}-?\d)""").replace(text, " number ")
        text = rx("""#(?=[A-Za-z])""").replace(text, " hashtag ")
        text = rx("""~(?=\s?\d)""").replace(text, " about ")
        text = rx("""(?<=[\w\s$END_SPELL$IS])(>=|<=|!=)(?=[\w\s$SPELL])""").replace(text) {
            compared(it, text, comparisons.getValue(it.g(1)))
        }
        text = rx("""(?<=\d) Ti\b""").replace(text, " " + spelled("TI"))
        text = rx("""\b([Rr])ef\.\s?[Nn]o\.(?=\s)""").replace(text) { it.g(1) + "eference number" }
        if ('.' in text) text = rx("""\b((?:[A-Za-z]\.){2,})""").replace(text) { dotted(it, text) }
        text = rx("""\b([A-Za-z]{1,6})\b(\.?)(?![A-Za-z'’])""").replace(text) { abbreviation(it, text) }
        if (digit.containsMatchIn(text)) {
            text = gluedPattern.replace(text, figures::glued)
            text = rx("""(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|(?<![\w.])\.\d+""").replace(text) {
                figures.remainingNumber(it, text)
            }
        }
        text = rx("""(?<=[A-Za-z])/(?=[A-Za-z])""").replace(text, " ")
        text = rx("""(?<=\d)$IS?\s?[<>]\s?(?=\d)|(?<=\s)[<>](?=\s)""").replace(text) {
            compared(it, text, if ('<' in it.value) "less than" else "greater than")
        }
        text = symbolPattern.replace(text) {
            val words = symbolWords.getValue(it.value)
            if (it.value in setOf("≥", "≤", "≠")) compared(it, text, words) else " $words "
        }
        return text.replace(IS, "")
    }

    private fun wordTokens(raw: String, allCaps: Boolean, previous: String, following: Boolean, fresh: Boolean): List<WrittenWord> {
        val lower = raw.lowercase()
        val chat = chat[lower]
        if (chat != null && (raw.length > 1 || raw.lower()) && lower !in replies) {
            return chatWords(chat, raw)
        }
        if (raw in roman && previous.firstOrNull()?.isUpperCase() == true) {
            val number = roman.getValue(raw)
            val words = if (previous.lowercase() in cardinalAfter) NumberWords.cardinal(number) else "the " + NumberWords.ordinal(number)
            return words.words().map { WrittenWord(it, raw = raw) }
        }
        val possessive = lower.endsWith("'s")
        val stem = if (possessive) raw.dropLast(2) else raw
        if (stem.length == 1 && stem.alpha()) {
            val label = stem == "A" && previous.isNotEmpty() && (!following || (!fresh && previous.lowercase() in labelled))
            if (stem in setOf("a", "A", "I", "i") && !possessive && !label) {
                return listOf(WrittenWord(stem.lowercase(), raw = raw))
            }
            return listOf(WrittenWord(lower, raw = raw, spell = true))
        }
        if (stem.length > 2 && stem.first() in "SsZz" && lower.toSet().size == 1 && (allCaps || !stem.upper())) {
            return listOf(WrittenWord(lower, raw = raw, phones = Phones.notes(lower.take(1))))
        }
        if (stem.upper() && stem.alpha() && stem.length in 2..5 && (!allCaps || !isWord(stem.lowercase())) &&
            (stem in initialisms || !isWord(stem.lowercase()))) {
            return listOf(WrittenWord(lower, raw = raw, spell = true))
        }
        if (!raw.replace("'", "").alpha()) return emptyList()
        val capitals = rx("""[a-z]+(?:[A-Z][a-z]+)*[A-Z]{2,}(?:'s)?""").matches(raw)
        if (capitals || !isWord(lower)) {
            if (!capitals) unstretched(lower).firstOrNull(isWord)?.let {
                return listOf(WrittenWord(it, raw = raw))
            }
            val pieces = rx("""[A-Z]?[a-z']+|[A-Z]+(?![a-z])""").findAll(raw).map { it.value }.toList()
            if (pieces.size > 1 && pieces.joinToString("") == raw) {
                val out = ArrayList<WrittenWord>()
                for (part in pieces) {
                    val named = capitals && part.upper() && part in initialisms
                    val sayLetters = part.length == 1 || named || (part.upper() && !isWord(part.lowercase()))
                    if (capitals && out.lastOrNull()?.spell == true && (sayLetters || part == "'s")) {
                        val last = out.last()
                        out[out.lastIndex] = last.copy(text = last.text + part.lowercase(), raw = last.raw + part)
                    } else out.add(WrittenWord(part.lowercase(), out.isNotEmpty(), part, sayLetters))
                }
                return out
            }
        }
        return listOf(WrittenWord(lower, raw = raw))
    }

    fun tokens(input: String): List<WrittenToken> {
        val inlineForms = ArrayList<Pair<String, Pronunciation>>()
        val text = rewrite(input, inlineForms)
        val runs = rx("[A-Za-z]{2,}").findAll(text).map { it.value }.toList()
        val allCaps = runs.size >= 3 && runs.count { it.upper() } >= 0.6 * runs.size
        val out = ArrayList<WrittenToken>()
        val short = ArrayList<Int>()
        val possibleReplies = ArrayList<Int>()
        var attach = false
        var previous = ""
        var fresh = true
        for (match in tokenPattern.findAll(text)) {
            val spelled = match.optional(1)
            val inline = match.optional(2)
            var word = match.optional(3)
            val number = match.optional(4)
            val hyphen = match.optional(5)
            val other = match.optional(6)
            val before = text.previousBefore(match.start).ifEmpty { " " }
            val following = text.nextAfter(match.end)
            if (hyphen != null) {
                attach = out.lastOrNull() is WrittenWord && !pythonSpace(before[0]) && following.hasAlnum()
                continue
            }
            val new = when {
                spelled != null -> listOf(WrittenWord(spelled.replace(" ", "").lowercase(), raw = spelled, spell = true))
                inline != null -> {
                    val (written, phones) = inlineForms[inline.codePointAt(0) - INLINE_BASE]
                    listOf(WrittenWord(written.lowercase(), raw = written, phones = phones))
                }
                word != null -> {
                    if (word.startsWith('\'') && word.lowercase() !in leadingApostrophe) {
                        out.add(Punctuation("'"))
                        word = word.drop(1)
                    } else if (word.startsWith('\'') && !isWord(word.lowercase())) {
                        word = word.drop(1)
                    }
                    val tail = text.substring(match.end)
                    val more = rx("""\s*[A-Za-z]""").prefix(tail) != null
                    val words = wordTokens(word, allCaps, previous, more, fresh)
                    previous = word
                    if (word in shortSounds && words.size == 1 && (pythonSpace(before[0]) || before in openingPunctuation) &&
                        rx("""[.!?…,;:—"')]*(?:\s|$)""").prefix(tail) != null) short.add(out.size)
                    if (word.lowercase() in replies && (word.length > 1 || word.lower()) && words.size == 1 &&
                        (pythonSpace(before[0]) || before in setOf("\"", "'")) &&
                        rx("""(?:[.?…,;—]*["']?(?:\s|$)|!+["']?\s*$)""").prefix(tail) != null) possibleReplies.add(out.size)
                    words
                }
                number != null -> NumberWords.number(number).words().map { WrittenWord(it, raw = number) }
                other != null && other in Phones.punctuation -> {
                    if (!(other == "'" && before.hasAlnum() && following.hasAlnum())) out.add(Punctuation(other))
                    if (other in setOf(".", "!", "?", ";", "…")) fresh = true
                    attach = false
                    continue
                }
                else -> emptyList()
            }
            for ((index, token) in new.withIndex()) {
                out.add(if (index == 0 && attach) token.copy(attach = true) else token)
            }
            attach = false
            fresh = fresh && new.isEmpty()
        }
        for (place in short) {
            var start = place
            var end = place + 1
            while (start > 0 && sameClause(out[start - 1])) start--
            while (end < out.size && sameClause(out[end])) end++
            val alone = out.subList(start, end).filterIsInstance<WrittenWord>().all {
                it.text in sounds || (it.phones != null && it.text.toSet().size == 1)
            }
            if (alone) {
                val token = out[place] as WrittenWord
                out[place] = token.copy(phones = Phones.notes(token.text.take(1)))
            }
        }
        for (place in possibleReplies.asReversed()) {
            if (isReply(out, place)) {
                val raw = (out[place] as WrittenWord).raw
                out.removeAt(place)
                out.addAll(place, chatWords(chat.getValue(raw.lowercase()), raw))
            }
        }
        return out
    }

    companion object {
        private val digit = rx("""\d""")
        private val shortSounds = setOf("Ss", "ss", "Zz", "zz")
        private val openingPunctuation = setOf("\"", "'", "(")
        private val transparentPunctuation = openingPunctuation + ")"
        private val initialisms = "US IT AI ID UN EU UK LA AD BC AM PM OS PE PA MA LED SAT RIP ER".words().toSet()
        private val sounds = "sh shh ss zz hm hmm mm tsk psst pfft hmph psh pssh".words().toSet()
        private val cardinalAfter = ("war chapter part book volume act scene section phase type class level stage title article " +
            "appendix world").words().toSet()
        private val labelled = ("plan vitamin grade type option class section part team group exhibit appendix point model series " +
            "hepatitis level").words().toSet()
        private val numbered = ("ref reference serial account order invoice tracking part model phone tel fax id room flight case " +
            "ticket policy licence license booking customer vat tax reg registration").words().toSet()
        private val ambiguousAbbreviations = setOf("mar", "sun", "sat", "jan", "dec", "max", "min", "est", "no")
        private val roman = mapOf("II" to 2, "III" to 3, "IV" to 4, "VI" to 6, "VII" to 7, "VIII" to 8,
            "IX" to 9, "XI" to 11, "XII" to 12, "XIII" to 13, "XIV" to 14, "XV" to 15, "XVI" to 16, "XVIII" to 18, "XX" to 20)
        private val leadingApostrophe = setOf("'em", "'tis", "'twas", "'til", "'cause", "'bout", "'round", "'n")
        private val shortWords = "my to in on of go up no do me we us it is at by be so or an as if he hi ok".words().toSet()
        private const val sizes = "XXXL|XXL|XXS|XL|XS|S|M|L"
        private val separators = mapOf("." to "dot", "/" to "slash", "@" to "at", "-" to "dash", "_" to "underscore",
            ":" to "colon", "=" to "equals", "&" to "and", "+" to "plus")
        private val days = mapOf("mon" to "Monday", "tue" to "Tuesday", "wed" to "Wednesday", "thu" to "Thursday",
            "fri" to "Friday", "sat" to "Saturday", "sun" to "Sunday")
        private const val dayPattern = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Thurs|Thur|Tues|Mon|Tue|Wed|Thu|Fri|Sat|Sun"
        private val dayRangePattern = rx("""\b($dayPattern|$monthPattern)\b(\.?)\s?[-–]\s?($dayPattern|$monthPattern)\b(\.?)""")
        private val addressPattern = rx(
            """((?:https?://|www\.)[^\s<>"']+)|([\w.+-]+@[\w-]+(?:\.[\w-]+)+)|((?<![\w@./-])(/?(?:[\w~-]+/)+)?([\w-]+(?:\.[\w-]+)*)\.([A-Za-z][A-Za-z0-9]{0,9})(?![\w-])(/[^\s<>"']*)?)"""
        )
        private val emoji = rx("""[\x{1F000}-\x{1FAFF}☀-➿←-⇿⬀-⯿️‍⃣]+""")
        private val emoticon = rx(
            """(?<![A-Za-z0-9])(?:[:;=]['^-]?[DPpOo3|/\\*\]\[}{><]+|[)(\]\[][-^']?[:;=]|<3+|</3|\^_?\^|-_-|[oO]_[oO]|>_<|T_T|\\o/|:'[()])(?![A-Za-z0-9])""" +
                """|[:;]['^-]?[)(]+|(?<![A-Za-z0-9)])=['^-]?[)(]+|=['^-]?[)(]+(?![A-Za-z0-9(.$-])|(?<=[A-Za-z]{2})<3+(?![.,]?\d)"""
        )
        private val accentDecides = mapOf("résumé" to "R EH1 Z AH0 M EY2", "resumé" to "R EH1 Z AH0 M EY2", "exposé" to "EH2 K S P OW0 Z EY1",
            "rosé" to "R OW0 Z EY1", "pâté" to "P AA0 T EY1", "maté" to "M AA1 T EY2", "saké" to "S AA1 K EY2", "lamé" to "L AA0 M EY1")
        private val accented = rx("""(?iu)\b(${accentDecides.keys.joinToString("|")})(s?)\b""")
        private val letterForms = mapOf("ß" to "ss", "æ" to "ae", "Æ" to "Ae", "œ" to "oe", "Œ" to "Oe",
            "ø" to "o", "Ø" to "O", "đ" to "d", "ł" to "l", "Ł" to "L")
        private val quotes = ("‘’‚‛\u0060´".map { it to '\'' } + "“”„‟«»".map { it to '"' } +
            listOf('–' to '—', '―' to '—', '[' to '(', ']' to ')'))
        private val comparisons = mapOf(">=" to "greater than or equal to", "<=" to "less than or equal to", "!=" to "not equal to")
        private val symbolWords = mapOf(
            "&" to "and", "@" to "at", "+" to "plus", "=" to "equals", "%" to "percent", "×" to "times", "÷" to "divided by",
            "±" to "plus or minus", "©" to "copyright", "§" to "section", "°" to "degrees", "≥" to "greater than or equal to",
            "≤" to "less than or equal to", "≠" to "not equal to", "≈" to "approximately", "∞" to "infinity", "√" to "square root of", "π" to "pi",
        )
        private val symbolPattern = rx("[" + symbolWords.keys.joinToString("") + "]")
        private val gluedPattern = rx("""(?<![\w'.])(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+(?![\w']|\.\d)""")
        private val tokenPattern = rx("""$SPELL([A-Za-z ]+)$END_SPELL|$INLINE(.)$INLINE|('?[A-Za-z]+(?:'[A-Za-z]+)*)|(\d+)|(-)|(\S)""")

        private fun plainLetter(char: String): String {
            if (char[0].code < 128 || !char.alpha()) return char
            letterForms[char]?.let { return it }
            val base = char.nfkd().filter { Character.getType(it) !in setOf(
                Character.NON_SPACING_MARK.toInt(), Character.COMBINING_SPACING_MARK.toInt(), Character.ENCLOSING_MARK.toInt()
            ) }
            return if (base.all { it.code < 128 } && base.alpha()) base else char
        }

        private fun unstretched(word: String): List<String> {
            if (!rx("""(.)\1\1""").containsMatchIn(word)) return emptyList()
            fun cut(doubleInside: Boolean, doubleFinal: Boolean): String = rx("""(.)\1{2,}""").replace(word) {
                val doubled = if (it.end == word.length) doubleFinal else doubleInside
                it.g(1).repeat(if (doubled) 2 else 1)
            }
            val liked = rx("""([lfsz])\1\1+$""").containsMatchIn(word) || word.toSet() == setOf('m') ||
                rx("""(.)\1{2,}$""").replace(word) { it.g(1) } == "to"
            return listOf(cut(true, liked), cut(true, !liked), cut(false, liked), cut(false, !liked)).distinct()
        }

        private fun chatWords(spoken: String, raw: String): List<WrittenWord> {
            if (spoken == "-") return emptyList()
            return spoken.words().map {
                if (it.startsWith('*')) WrittenWord(it.drop(1).lowercase(), raw = raw, spell = true)
                else WrittenWord(it.lowercase(), raw = it)
            }
        }

        private fun sameClause(token: WrittenToken): Boolean =
            token is WrittenWord || (token as Punctuation).mark in transparentPunctuation

        private fun isReply(tokens: List<WrittenToken>, place: Int): Boolean {
            val marks = ArrayList<String>()
            for (step in listOf(-1, 1)) {
                var index = place + step
                while ((tokens.getOrNull(index) as? Punctuation)?.mark in transparentPunctuation) index += step
                when (val token = tokens.getOrNull(index)) {
                    null -> marks.add("")
                    is WrittenWord -> return false
                    is Punctuation -> {
                        marks.add(token.mark)
                        val beyond = tokens.getOrNull(index + step)
                        if (token.mark == "," && beyond is WrittenWord && beyond.text.length == 1 && beyond.text != "i") return false
                    }
                }
            }
            return marks != listOf(",", ",")
        }

        private val angles = rx(
            """(?<![\w)$END_SPELL$IS])<[A-Za-z0-9/!?][^<>(){}+*;|\n]*>""" +
                """|(?<=[\w$END_SPELL$IS])<[^<>(){}+*;|\n]{1,80}>(?![\w$])|</?[A-Za-z][\w-]+/?>"""
        )
        private val comparedPattern = rx("""([ \t]?)(>=|<=|!=|[<>≥≤≠])\1""")
        private val valueBefore = rx("""(?:(?<![\w.,])\d[\d.,]*%?|(?<![\w'’.-])[A-Za-z]|[)\]])$""")
        private val valueAfter = rx("""(?:[-+]?[$£€¥₹]?\d[\d.,]*%?(?!\w)|\.\d|[A-Za-z](?![\w'’])|[(\[])""")
        private val clauseOpeners = ("if elif while when whenever where whether that because since as and or but so then think thinks " +
            "thought know knows say says said suppose assume means implies hence thus therefore although though " +
            "unless until once else also clearly obviously indeed here now again first next finally similarly otherwise however moreover")
            .words().toSet()

        private fun withoutAngles(input: String): String {
            var text = input
            while ('<' in text && '>' in text) {
                val marked = angles.replace(text) { "\uE005" + it.value.drop(1).dropLast(1) + "\uE005" }
                if (marked == text) break
                text = marked
            }
            return text
        }

        private fun markComparisons(text: String): String {
            val plain = withoutAngles(text)
            return comparedPattern.replace(text) { match ->
                val before = plain.substring(0, match.start)
                val after = plain.substring(match.end)
                val value = valueBefore.find(before)
                val sign = match.groups[2]!!
                if (plain[sign.range.first] != sign.value[0] || value == null || valueAfter.prefix(after) == null) {
                    return@replace match.value
                }
                var start = value.start
                if (value.value in setOf(")", "]")) {
                    var depth = 0
                    while (start >= 0) {
                        if (before[start] in ")]") depth++
                        if (before[start] in "([") depth--
                        if (depth == 0) break
                        start--
                    }
                    while (start > 0 && (before.previousBefore(start).hasAlnum() || before[start - 1] in "_.")) {
                        start -= before.previousBefore(start).length
                    }
                }
                val word = rx("""[A-Za-z']+$""").find(before.substring(0, maxOf(start, 0)).pyRstrip())?.value?.lowercase()
                if (word != null && word !in clauseOpeners) match.value else IS + match.value
            }
        }

        private fun compared(match: MatchResult, text: String, words: String): String {
            val marked = match.value.startsWith(IS) || text.substring(0, match.start).trimEnd(' ').endsWith(IS)
            return if (marked) " is $words " else " $words "
        }

        private val joinedComparison = rx("""(?<=[\w)$END_SPELL$IS])[<>](?=[\w($SPELL]|\.\d| minus \d)""")
        private val figureBefore = rx("""(?<![\w.,])\d[\d.,]*%?$""")
        private val figureAfter = rx("""(?:\d[\d.,]*%?(?!\w)|\.\d| minus \d)""")
        private val letterBefore = rx("""(?:(?<![\w'’.])[A-Za-z]|[)$END_SPELL])$""")
        private val letterAfter = rx("""(?:[A-Za-z](?![\w'’])|[($SPELL])""")

        private fun joinedComparisons(text: String): String {
            val plain = withoutAngles(text)
            return joinedComparison.replace(text) { match ->
                val before = text.substring(0, match.start).trimEnd(IS[0])
                val after = text.substring(match.end)
                if (plain[match.start].toString() != match.value ||
                    !(figureBefore.containsMatchIn(before) || figureAfter.prefix(after) != null ||
                        (letterBefore.containsMatchIn(before) && letterAfter.prefix(after) != null))) match.value
                else compared(match, text, if (match.value == "<") "less than" else "greater than")
            }
        }

        private const val sign = """[<>+*/^≤≥≠≈×÷±]"""
        private const val spacedSign = " [<>+*≤≥≠≈×÷±] "
        private const val noPhrase = """(?![\w'’-]|\s+(?!(?:and|or|then|if|when|where|while|for|is|are|was|but|so|in|to)\b)[A-Za-z])"""
        private val letterPlaces = listOf(
            """(?<![\w'’.-])([Aakur])(?=$IS?\s?[<>!=]?=)""",
            """[<>!=]?=\s?([Aakur])$noPhrase""",
            """(?<![\w'’.-])([Aakur])(?=$IS?$sign(?:[\w($]|\.\d))""",
            """(?<=[\w)$IS]$sign)(?<![Ww]/)([Aakur])(?![\w'’-])""",
            """(?<![\w'’.-])([Aakur])(?=$IS?$spacedSign(?:[A-Za-z]|\d[\d.,]*)(?![\w'’]))""",
            """(?<![\w'’.])(?:[A-Za-z]|\d[\d.,]*)$IS?$spacedSign([Aakur])$noPhrase""",
            """(?<=\()([Aakur])(?=\)|, )""",
            """(?<=, )([Aakur])(?=\))""",
            """(?:(?<=\s)|^)([akur])(?=\)\s)""",
        ).map(::rx)

        private fun namedLetters(text: String): String {
            if (text.none { it in "=<>+*/^()≤≥≠≈×÷±" }) return text
            val plain = withoutAngles(text)
            val places = letterPlaces.flatMap { it.findAll(plain).map { match -> match.groups[1]!!.range.first }.toList() }.toSet()
            if (places.isEmpty()) return text
            return buildString(text.length) {
                for ((index, char) in text.withIndex()) {
                    if (index in places) append(spelled(char.uppercase())) else append(char)
                }
            }
        }
    }
}
