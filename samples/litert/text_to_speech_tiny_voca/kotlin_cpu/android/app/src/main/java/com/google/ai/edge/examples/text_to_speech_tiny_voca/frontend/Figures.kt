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
// Kotlin port of number rewriting in dizione src/dizione/normalize.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import java.math.BigInteger
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.big
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.cardinal
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.decimalComma
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.decimalInt
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.digits
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.duration
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.minor
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.number
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.ordinal
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.pairs
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.versionPart
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NumberWords.year

internal val months = "January February March April May June July August September October November December".words()
internal val monthNumber = months.withIndex().associate { (index, name) -> name.lowercase().take(3) to index + 1 }
internal val monthPattern = months.joinToString("|") + "|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec"
internal val sentenceStarters = ("the he she it i we they this that there but and in on at a an if when what why how who my our " +
    "you then so now after before however").words().toSet()

internal fun startingWord(text: String): String? =
    rx("""[A-Za-z']+""").prefix(text)?.value

internal fun beginsSentence(text: String): Boolean =
    text.isEmpty() || (text.nextAfter(0).upper() && startingWord(text)?.lowercase() in sentenceStarters)

internal class Figures(
    tables: Tables,
    private val isWord: (String) -> Boolean,
    private val chatForm: (MatchResult) -> String,
) {
    private val unitRows = tables.rows("units.txt")
    private val units = unitRows.filter { it.getOrNull(3) != "exact" }.associate { it[0].lowercase() to (it[1] to it[2]) }
    private val exactUnits = unitRows.filter { it.getOrNull(3) == "exact" }.associate { it[0] to (it[1] to it[2]) }
    private val unitNames = (units.keys + exactUnits.keys).sortedWith(compareByDescending<String> { it.length }.thenBy { it })
        .joinToString("|") { Regex.escape(it) }
    private val unit = rx(
        """(?iu)(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:[-–](\d[\d,]*(?:\.\d+)?))?\s?($unitNames)(?![A-Za-z])(\.(?=\s+(?-i:[a-z])))?"""
    )
    private val area = rx("""(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|m|ft|mi|yd|in)([²³])""")
    private val areaPlain = rx("""(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|m|ft)([23])(?![\w])""")

    private data class Currency(val one: String, val many: String, val cent: String, val cents: String)
    private data class DateContext(val dayFirst: Boolean, val dated: Boolean)

    fun beforeNfkc(text: String): String = area.replace(vulgarPattern.replace(text, ::vulgar), ::square)

    private fun amount(symbol: String, whole: String, fraction: String, scale: String): String {
        val names = currencies.getValue(symbol)
        if (scale.isNotEmpty()) {
            val scaleName = scaleLetters[scale.lowercase()] ?: scale.lowercase()
            val figures = whole + if (fraction.isEmpty()) "" else ".$fraction"
            return "${number(figures)} $scaleName ${names.many}"
        }
        if (fraction.isNotEmpty() && (fraction.length > 2 || names.cent.isEmpty())) {
            return "${number("$whole.$fraction")} ${names.many}"
        }
        val amount = big(whole)
        val change = if (fraction.isEmpty()) 0 else decimalInt(fraction.padEnd(2, '0'))
        val parts = ArrayList<String>()
        if (amount.signum() != 0 || change == 0) {
            parts.add(cardinal(amount) + " " + if (amount == BigInteger.ONE) names.one else names.many)
        }
        if (change != 0 && names.cent.isNotEmpty()) {
            parts.add(cardinal(change) + " " + if (change == 1) names.cent else names.cents)
        }
        return parts.joinToString(" and ")
    }

    private fun continental(match: MatchResult): String {
        val groups = match.g(1).split('.')
        if (groups.size == 4 && groups.all { decimalInt(it) <= 255 }) return match.value
        return groups.joinToString(",") + "." + match.g(2)
    }

    private fun money(match: MatchResult, after: Boolean): String {
        val whole = match.g(if (after) 2 else 4).replace(",", "").replace(" ", "")
        val fraction = match.g(if (after) 3 else 5)
        val symbol = match.g(if (after) 4 else 2)
        val scale = if (after) "" else match.g(6)
        val prefix = if (match.g(1).isNotEmpty() || (!after && match.g(3).isNotEmpty())) " minus " else " "
        return prefix + amount(symbol, whole, fraction, scale) + " "
    }

    private fun halfDay(match: MatchResult, text: String, dotted: String, plain: String): String {
        if (dotted.isEmpty() && plain.isEmpty()) return ""
        val following = text.substring(match.end).pyLstrip()
        val closes = dotted.isNotEmpty() && match.value.endsWith('.') && beginsSentence(following)
        return spelled(dotted.ifEmpty { plain }.uppercase() + "M") + if (closes) " . " else " "
    }

    private fun time(match: MatchResult, text: String): String {
        val hour = decimalInt(match.g(1))
        val minute = decimalInt(match.g(2))
        val second = match.optional(3)
        val half = match.g(4).ifEmpty { match.g(5) }
        val before = beforeWords(text, match.start, 3)
        if (second != null && half.isEmpty() && before.lastOrNull() != "at") {
            return " ${duration(hour, minute, decimalInt(second))} "
        }
        if (hour > 24 && second == null && half.isEmpty()) {
            val after = rx("""\s*([A-Za-z]+)""").prefix(text.substring(match.end))?.g(1)?.lowercase()
            if (before.any { it in durationWords } || after in durationWords) return " ${duration(0, hour, minute)} "
            return " ${cardinal(hour)} ${if (minute < 10) "oh " else ""}${cardinal(minute)} "
        }
        if (hour > 24) return match.value
        val initial = cardinal(hour)
        var words = when {
            minute != 0 -> initial + (if (minute < 10) " oh " else " ") + cardinal(minute)
            half.isNotEmpty() -> initial
            hour == 0 -> "midnight"
            hour > 12 -> "$initial hundred"
            else -> "$initial o'clock"
        }
        if (second != null) {
            val seconds = decimalInt(second)
            words += " and ${cardinal(seconds)} " + if (seconds == 1) "second" else "seconds"
        }
        return " $words " + halfDay(match, text, match.g(4), match.g(5))
    }

    private fun dotTimes(match: MatchResult, text: String): String {
        val suffix = text.substring(match.end)
        if (decimalInt(match.g(1)) > 23 || decimalInt(match.g(4)) > 23 ||
            beforeWords(text, match.start).none { it in clockWords } ||
            rx("""(?iu)\s?(?:%|percent|million|billion|$unitNames)(?![A-Za-z])""").prefix(suffix) != null) return match.value
        return "${match.g(1)}:${match.g(2)}${match.g(3)}${match.g(4)}:${match.g(5)}"
    }

    private fun ratio(match: MatchResult, text: String): String {
        val first = match.g(1)
        val second = match.g(2)
        if (first.length <= 2 && second.length == 2 && second[0] in '0'..'5') {
            val after = rx("""\s*([A-Za-z]+)""").prefix(text.substring(match.end))?.g(1)?.lowercase()
            if (beforeWords(text, match.start, 3).none { it in ratioWords } && after !in ratioWords) return match.value
        }
        return " ${number(first)} to ${number(second)} "
    }

    private fun date(month: Int, day: Int, yearText: String = "", the: Boolean = false): String? {
        if (month !in 1..12 || day !in 1..31) return null
        val name = months[month - 1]
        val base = if (the) "the ${ordinal(day)} of $name" else "$name ${ordinal(day)}"
        if (yearText.isEmpty()) return " $base "
        val year = decimalInt(yearText)
        val spokenYear = if (yearText.length == 4) year(year) else (if (year < 10) "oh " else "") + cardinal(year)
        return " $base $spokenYear "
    }

    private fun slashDate(match: MatchResult, dayFirst: Boolean): String {
        val first = decimalInt(match.g(1))
        val second = decimalInt(match.g(2))
        val swap = (first > 12 || dayFirst) && second <= 12
        return (if (swap) date(second, first, match.g(3)) else date(first, second, match.g(3))) ?: match.value
    }

    private fun dotDate(match: MatchResult): String {
        val day = decimalInt(match.g(1))
        val month = decimalInt(match.g(2))
        return (if (month > 12 && day <= 12) date(day, month, match.g(3)) else date(month, day, match.g(3))) ?: match.value
    }

    private fun dayMonth(match: MatchResult): String {
        val month = match.g(2)
        val spoken = date(monthNumber.getValue(month.lowercase().take(3)), decimalInt(match.g(1)), match.g(4), true)
            ?: return match.value
        return spoken + if (match.g(3).isNotEmpty() && month in months) ". " else ""
    }

    private fun daysOfMonth(match: MatchResult): String {
        val monthFirst = match.g(1).nextAfter(0).alpha()
        val month = match.g(if (monthFirst) 1 else 3)
        val first = decimalInt(match.g(if (monthFirst) 2 else 1))
        val second = decimalInt(match.g(if (monthFirst) 3 else 2))
        if (first !in 1..31 || second !in 1..31) return match.value
        val name = months[monthNumber.getValue(month.lowercase().take(3)) - 1]
        val words = if (monthFirst) "$name ${ordinal(first)} to ${ordinal(second)}"
            else "the ${ordinal(first)} to the ${ordinal(second)} of $name"
        val year = match.g(4).let { if (it.isEmpty()) "" else " ${year(decimalInt(it))}" }
        return " $words$year "
    }

    private fun shortDate(match: MatchResult, text: String, dates: DateContext): String? {
        val firstText = match.g(1)
        val secondText = match.g(2)
        if (firstText.length > 2 || secondText.length > 2) return null
        val first = decimalInt(firstText)
        val second = decimalInt(secondText)
        val before = beforeWords(text, match.start)
        if (first in 1..12 && second in 20..49 && "card" in before) {
            return " ${months[first - 1]} ${year(2000 + second)} "
        }
        val last = before.lastOrNull()
        val classic = first < second && second in classicFractions
        val zero = (firstText.length == 2 && firstText.startsWith('0')) || (secondText.length == 2 && secondText.startsWith('0'))
        if (!(zero || (first in 13..31 && second <= 12 && (first != 24 || second != 7)) ||
                (last in dateBefore && (!classic || last == "on")) || (dates.dated && !classic && first != second))) return null
        return if (first > 12 || (dates.dayFirst && second <= 12)) date(second, first) else date(first, second)
    }

    private fun fraction(match: MatchResult, text: String, dates: DateContext): String {
        shortDate(match, text, dates)?.let { return it }
        val top = big(match.g(1))
        val bottom = big(match.g(2))
        if ((top == BigInteger.valueOf(24) && bottom == BigInteger.valueOf(7)) || top == bottom) {
            return " ${cardinal(top)} ${cardinal(bottom)} "
        }
        if (top.signum() == 0 || top >= BigInteger.valueOf(100) || bottom <= BigInteger.ONE || bottom > BigInteger.valueOf(100)) {
            return " ${cardinal(top)} over ${cardinal(bottom)} "
        }
        return " ${NumberWords.fraction(top.toInt(), bottom.toInt())} "
    }

    private fun mixedFraction(match: MatchResult): String {
        val top = decimalInt(match.g(2))
        val bottom = decimalInt(match.g(3))
        if (top !in 1 until bottom) return match.value
        return " ${number(match.g(1))} and ${NumberWords.fraction(top, bottom, true)} "
    }

    private fun vulgar(match: MatchResult): String {
        val (top, bottom) = match.g(2).nfkc().split('⁄').map(::decimalInt)
        val whole = match.optional(1) ?: return " $top/$bottom "
        return " ${cardinal(whole)} and ${NumberWords.fraction(top, bottom, true)} "
    }

    private fun phone(match: MatchResult): String =
        match.groupValues.drop(1).filter { it.isNotEmpty() }.joinToString(", ", " ", " ") {
            if (it == "800") "eight hundred" else digits(it, "oh")
        }

    private fun measure(match: MatchResult, text: String): String {
        val unit = match.g(3)
        val names = exactUnits[unit] ?: units[unit.lowercase()] ?: return match.value
        val following = match.groups[3]!!.range.last + 1
        if (unit.length == 1 && text.getOrNull(following) in setOf('-', '\'', '/')) return match.value
        val value = decimalComma(match.g(1))
        val upper = match.optional(2)
        if (upper != null) return " ${number(value)} to ${number(decimalComma(upper))} ${names.second} "
        return " ${number(value)} ${if (value in singular) names.first else names.second} "
    }

    private fun square(match: MatchResult): String {
        val unit = match.g(2)
        val (one, many) = if (unit == "in") "inch" to "inches" else exactUnits[unit] ?: units.getValue(unit)
        val kind = if (match.g(3) in setOf("²", "2")) "square" else "cubic"
        val value = decimalComma(match.g(1))
        return " ${number(value)} $kind ${if (value in singular) one else many} "
    }

    private fun counted(text: String, end: Int): Boolean {
        val word = rx("""\s*([A-Za-z]+)""").prefix(text.substring(end))?.g(1)?.lowercase() ?: return false
        return word in countedWords || (word.length > 3 && word.endsWith('s') && !word.endsWith("ss") &&
            word !in notCounted && isWord(word.dropLast(1)))
    }

    fun remainingNumber(match: MatchResult, text: String): String {
        val value = match.value
        val plain = value.replace(",", "")
        if ('.' !in plain && ',' !in value && !plain.startsWith('0') && plain.length > 2) {
            val kind = identifier(text, match.start)
            val limit = referenceLength[kind] ?: 7
            if (plain.length >= limit && !(kind == null && plain.endsWith("000")) &&
                !(kind == "enter" && plain.length == 4 && decimalInt(plain) in 1900..2099) &&
                !(kind in setOf(null, "phone", "weak") && counted(text, match.end))) {
                return " ${digits(plain, if (kind == "phone") "oh" else "zero")} "
            }
        }
        if ('.' !in plain && ',' !in value && plain.length == 4 && !plain.startsWith('0')) {
            val year = decimalInt(plain)
            val prefix = text.substring(0, match.start)
            val before = rx("[A-Za-z]+").findAll(prefix.takeLast(24)).lastOrNull()?.value?.lowercase()
            val after = rx("""\s*([A-Za-z]+)""").prefix(text.substring(match.end))?.g(1)?.lowercase()
            val counted = after != null && rx("""(?:[^s]s|people|men|women|children|feet|miles)$""").containsMatchIn(after)
            val dated = before in yearContext || before?.take(3) in monthNumber
            val model = rx("""(?<![A-Za-z])([A-Z]{2,5}) $""").find(prefix)?.g(1)
            if (model != null && model !in capitalWords && !counted) return " ${pairs(year)} "
            if (year in 1100..1999 || (year in 2000..2099 && (dated || !counted))) return " ${year(year)} "
        }
        return " ${number(value)} "
    }

    private fun readsAsWord(letters: String): Boolean {
        val lower = letters.lowercase()
        return lower.length >= 3 && isWord(lower) &&
            (lower.length > 3 || listOf("s", "es", "ed", "ing").any { isWord(lower + it) })
    }

    private fun alnum(group: String, zero: String): String =
        runs.findAll(group).joinToString(" ") { if (it.value.decimal()) digits(it.value, zero) else spelled(it.value) }

    private fun digitGroups(groups: List<String>, zero: String = "zero"): String =
        if (groups.all { NumberWords.short(it) && it.length <= 2 }) groups.joinToString(" , ") { cardinal(it) }
        else groups.joinToString(" , ") { digits(it, zero) }

    private fun codeWords(groups: List<String>, match: MatchResult, text: String): String? {
        val token = groups.joinToString("-")
        if (!token.any(Char::isDigit)) return null
        val kinds = groups.map { group ->
            when {
                group.decimal() -> 'd'
                group.any(Char::isDigit) -> 'm'
                group.upper() -> 'u'
                else -> 'l'
            }
        }
        if (kinds.all { it == 'd' }) {
            if (groups.size == 2) {
                val years = groups.all { it.length == 4 && decimalInt(it) in 1000..2100 }
                if (!(match.g(1).isNotEmpty() || groups.any { it.length > 1 && it.startsWith('0') } ||
                        (groups.minOf { it.length } >= 4 && !years) ||
                        identifier(text, match.start) in setOf("strong", "pin"))) return null
            }
            return digitGroups(groups)
        }
        if (groups.size == 2 && kinds[1] == 'd' && kinds[0] in "ul") {
            val (letters, number) = groups
            if ((kinds[0] == 'l' && letters.length > 1) || readsAsWord(letters)) return null
            return if (NumberWords.short(number)) "${spelled(letters)} ${cardinal(number)}" else "${spelled(letters)} , ${digits(number)}"
        }
        if (groups.size == 2 && kinds[0] == 'd' && (kinds[1] == 'l' || groups[1].length == 1 ||
                rx("""\d+[A-Za-z]+""").matches(groups[1]))) return null
        if (kinds.zip(groups).any { (kind, group) -> (kind == 'l' && group.length > 2) ||
                (kind == 'm' && rx("""\d+(?:s|st|nd|rd|th)""").matches(group)) }) return null
        if (token.none(Char::isUpperCase) && ('l' in kinds || 'm' in kinds)) return null
        return kinds.zip(groups).joinToString(" , ") { (kind, group) ->
            when {
                kind == 'd' -> digits(group)
                kind == 'm' -> alnum(group, "zero")
                group.length > 3 && isWord(group.lowercase()) -> group
                group.length <= 5 -> spelled(group)
                else -> group
            }
        }
    }

    private fun code(match: MatchResult, text: String): String {
        val words = codeWords(match.g(2).split('-'), match, text) ?: return match.value
        return (if (match.g(1).isEmpty()) " " else " number ") + words + " "
    }

    private fun grouped(match: MatchResult, text: String): String {
        val plus = match.g(1).isNotEmpty()
        var lead = match.optional(2)
        val core = (match.optional(3) ?: match.g(5)).split(' ')
        var trail = match.optional(4)
        var head = ""
        var tail = ""
        if (lead in capitalWords) {
            head = "$lead "
            tail = if (trail != null) " $trail" else ""
            lead = null
            trail = null
        }
        val kind = identifier(text, match.start)
        val pure = core.all { it.decimal() }
        if (pure && !plus && lead == null) {
            val following = text.substring(match.end)
            val amount = counted(text, match.end) ||
                rx("""(?iu)\s?(?:$unitNames)(?![A-Za-z])""").prefix(following) != null
            if (kind == null && !core[0].startsWith('0') && core[0].length <= 3 &&
                core.drop(1).all { it.length == 3 } && (core.last() == "000" || (amount && core.size > 2))) {
                return head + core.joinToString(",") + tail
            }
            if (!(kind != null || (core[0].length > 1 && core[0].startsWith('0')) ||
                    (core.size > 2 && core.any { it.length > 2 }))) return match.value
        } else if (!pure && lead == null && !plus && kind == null) return match.value
        val zero = if (plus || kind == "phone" || (pure && core[0].startsWith('0') &&
                core.sumOf { it.length } >= 10)) "oh" else "zero"
        var spoken = if (pure) digitGroups(core, zero) else core.joinToString(" , ") {
            if (it.decimal()) digits(it, zero) else alnum(it, zero)
        }
        if (lead != null) spoken = "${spelled(lead)} , $spoken"
        if (trail != null) spoken = "$spoken , ${spelled(trail)}"
        return head + (if (plus) " plus " else " ") + spoken + " " + tail
    }

    fun glued(match: MatchResult): String = runs.findAll(match.value).joinToString(" ", " ", " ") { found ->
        val run = found.value
        when {
            run.decimal() -> if (NumberWords.short(run)) cardinal(run) else digits(run)
            run.length == 1 || ((run.upper() || run.length <= 3) && !readsAsWord(run)) -> spelled(run)
            else -> run
        }
    }

    fun rewrite(input: String): String {
        var text = formulaEnd.replace(input) { it.value.dropLast(1) + "\uE004" }
        text = continentalPattern.replace(text, ::continental)
        text = commaAfterSign.replace(text) { "${it.g(1)}.${it.g(2)}" }
        text = commaBeforeSign.replace(text) { "${it.g(1)}.${it.g(2)}" }
        text = moneyPattern.replace(text) { money(it, false) }
        text = rangeBeforeSign.replace(text) { "${it.g(1)} to " }
        text = moneyAfter.replace(text) { money(it, true) }
        text = rx("""(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?¢""").replace(text) {
            " ${number(it.g(1))} ${if (it.g(1) == "1") "cent" else "cents"} "
        }

        val clock = """\d{1,2}:[0-5]\d(?:\s?[AaPp]\.?[Mm]\.?)?|\b\d{1,2}\s?[AaPp]\.?[Mm]\.?"""
        text = rx("""($clock)\s($zones)\b""").replace(text) { "${it.g(1)} ${spelled(it.g(2))}" }
        text = rx("""(?<![\d.,:])(\d{1,2})\.([0-5]\d)(?=\s?[AaPp]\.?[Mm]\b)""").replace(text) { "${it.g(1)}:${it.g(2)}" }
        text = rx("""(?<![\d.,:])(\d{1,2})\.(00|15|30|45)(\s?(?:to|until|till|and|[-—])\s?)(\d{1,2})\.(00|15|30|45)(?!\d|\.\d)""")
            .replace(text) { dotTimes(it, text) }
        text = rx("""($clock)\s?[-—]\s?(?=\d{1,2}(?::[0-5]\d|\s?[AaPp]\.?[Mm]\b))""").replace(text) { "${it.g(1)} to " }
        text = ratioPattern.replace(text) { ratio(it, text) }
        text = rx("""(?<![\d:])(\d{1,2}):([0-5]\d)(?::([0-5]\d))?$halfDayPattern?(?![\d:])""").replace(text) { time(it, text) }
        text = rx("""(?<![\d.:,])(\d{1,2})$halfDayPattern(?![A-Za-z])""").replace(text) {
            " ${cardinal(it.g(1))} " + halfDay(it, text, it.g(2), it.g(3))
        }

        val seen = rx("""(?<![\d/.])(\d{1,2})/(\d{1,2})(?:/(?:\d{4}|\d{2}))?(?![\d/])""")
            .findAll(text).map { decimalInt(it.g(1)) to decimalInt(it.g(2)) }.filter { it != (24 to 7) }.toList()
        val dates = DateContext(
            seen.any { (a, b) -> a > 12 && b <= 12 } && seen.none { (a, b) -> b > 12 && a <= 12 },
            rx("""(?<![\d/])\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})(?![\d/])""").containsMatchIn(text),
        )
        text = rx("""(?<![\d-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-])""").replace(text) {
            date(decimalInt(it.g(2)), decimalInt(it.g(3)), it.g(1)) ?: it.value
        }
        text = rx("""(?<![\d/])(\d{4})/(\d{1,2})/(\d{1,2})(?![\d/])""").replace(text) {
            date(decimalInt(it.g(2)), decimalInt(it.g(3)), it.g(1)) ?: it.value
        }
        text = rx("""(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d|\.\d)""").replace(text, ::dotDate)
        text = rx("""(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\d/])""").replace(text) { slashDate(it, dates.dayFirst) }
        text = rx("""\b($monthPattern)\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s?[-—]\s?(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?![\d:])""")
            .replace(text, ::daysOfMonth)
        text = rx("""(?<![\d.,/:-])(\d{1,2})(?:st|nd|rd|th)?\s?[-—]\s?(\d{1,2})(?:st|nd|rd|th)?\s+($monthPattern)\b(?:,?\s+(\d{4}))?""")
            .replace(text, ::daysOfMonth)
        text = rx("""\b($monthPattern)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?(?![\d:])""").replace(text) {
            date(monthNumber.getValue(it.g(1).lowercase().take(3)), decimalInt(it.g(2)), it.g(3)) ?: it.value
        }
        text = rx("""(?<![\d.,/:-])(\d{1,2})(?:st|nd|rd|th)?\s+($monthPattern)\b(\.(?=\s+[a-z\d]))?(?:,?\s+(\d{4}))?""")
            .replace(text, ::dayMonth)

        text = rx("""(?<![\d-])(?:\+?(1)[-.\s])?\(?(\d{3})\)?[-.\s](\d{3})[-.\s](\d{4})(?![\d-])""").replace(text, ::phone)
        text = rx("""(?<![\w.,-])(\d{3})-(\d{4})(?![\w-])""").replace(text, ::phone)
        text = rx("""(?<![\w.])([vV])?(\d+(?:\.\d+){2,})(?:-(\d+)(?![\w-]|\.\d))?(?![\w])""").replace(text) {
            val prefix = it.optional(1)?.let { letter -> spelled(letter) + " " }.orEmpty()
            val tail = it.optional(3)?.let { build -> " dash " + number(build) }.orEmpty()
            " " + prefix + it.g(2).split('.').joinToString(" point ", transform = ::versionPart) + tail + " "
        }
        text = rx("""(?<![\w.])([vV])(\d+)\.(\d{2,3})(?!\d|\.\d|\w)""").replace(text) {
            " ${spelled(it.g(1))} ${cardinal(it.g(2))} point ${minor(it.g(3))} "
        }
        text = rx("""(?iu)\b($versioned)(\.?\s(?:(?:from|to)\s)?)(\d+)\.(\d{2,3})(?:(\s(?:to|or|and)\s)(\d+)\.(\d{2,3}))?(?!\d|\.\d|\s?%|\s(?:percent|million|billion)\b)""")
            .replace(text) {
                val tail = if (it.g(5).isEmpty()) "" else "${it.g(5)}${cardinal(it.g(6))} point ${minor(it.g(7))}"
                "${it.g(1)}${it.g(2)}${cardinal(it.g(3))} point ${minor(it.g(4))}$tail "
            }
        text = codePattern.replace(text) { code(it, text) }
        text = slashed.replace(text) { " ${digitGroups(it.g(1).split('/'))} " }
        text = groupedPattern.replace(text) { grouped(it, text) }

        text = rx("""(?<![\w.])-(?=\d)""").replace(text, " minus ")
        text = rx("""(?:(?<=\d)\s?[xX×]|×)\s?(?=\d[\d.,]*\s?(?:$lengths)\b)""").replace(text, " by ")
        text = rx("""(?<=\d)\s[xX×]\s(?=\d)""").replace(text, " times ")
        text = rx("""(?<![\w/'])[A-Za-z0-9/]*[0-9/][A-Za-z0-9/]*(?![\w/'])""").replace(text, chatForm)
        text = rx("""(?<![\w.])'?(\d{2}|\d{4})'?s\b""").replace(text) {
            val value = it.g(1)
            val decade = if (value.length == 4) year(decimalInt(value)) else cardinal(value)
            " ${NumberWords.plural(decade)} "
        }
        text = rx("""(?<![\w.])(\d+)(?:st|nd|rd|th)\b""").replace(text) { " ${ordinal(it.g(1))} " }
        text = rx("""(?<![\w.])(144|240|360|480|540|576|720|900|1080|1440|2160|4320)([pi])\b""").replace(text) {
            " ${pairs(decimalInt(it.g(1)))} ${spelled(it.g(2))} "
        }
        text = rx("""(\d[\d,]*(?:\.\d+)?)\s?%""").replace(text) { " ${number(it.g(1))} percent " }
        text = areaPlain.replace(text, ::square)
        text = unit.replace(text) { measure(it, text) }
        text = rx("""(?<![\d/.,-])(\d+) (\d)/(2|3|4|5|6|8|10|16)(?![\d/]|\.\d)""").replace(text, ::mixedFraction)
        text = rx("""(?<![\d/.])(\d+)/(\d+)(?![\d/]|\.\d)""").replace(text) { fraction(it, text, dates) }
        text = rx("""(?<![\w.,-])(\d{4})[-–](\d{4})(?![\w.,-])""").replace(text) {
            " ${year(decimalInt(it.g(1)))} to ${year(decimalInt(it.g(2)))} "
        }
        text = rx("""(?<![\w.,-])(\d+)[-–](\d+)(?![\w-]|[.,]\d)""").replace(text) {
            " ${number(it.g(1))} to ${number(it.g(2))} "
        }
        text = rx("""(?<![\w.])(\d+)x\b""").replace(text) { " ${number(it.g(1))} times " }
        return rx("""(?<=\d)\^(?=\d)""").replace(text, " to the power of ")
    }

    companion object {
        private val phoneWords = "call dial ring phone telephone tel mobile cell fax hotline text sms whatsapp".words().toSet()
        private val phoneLinks = "to on at or us me him her them back".words().toSet()
        private val pinWords = "code pin extension ext passcode password zip postcode cvv cvc otp".words().toSet()
        private val strongWords = "number id reference ref serial account tracking booking confirmation".words().toSet()
        private val weakWords = ("order ticket invoice case claim policy receipt transaction parcel shipment container payment " +
            "reservation membership customer batch lot item job issue bug request").words().toSet()
        private val linkWords = "is was are were ends ending in with starts starting begins beginning".words().toSet()
        private val notCounted = ("is was has does goes ships arrives departs leaves shows needs blocks remains includes contains " +
            "says reads starts ends closes opens runs takes comes this his its us as yes plus minus less").words().toSet()
        private val countedWords = "people men women children feet miles".words().toSet()
        private val dateBefore = ("on dated due until till by since from before after for shipped delivered arriving arrives arrive " +
            "arrived expires expired ends ending starts starting begins beginning monday tuesday wednesday " +
            "thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun").words().toSet()
        private val classicFractions = setOf(2, 3, 4, 5, 6, 8, 10, 16, 32, 64, 100)
        private val ratioWords = "ratio ratios scale odds aspect mix split proportion".words().toSet()
        private val durationWords = "lasted took duration runtime recording video clip track lap pace length long".words().toSet()
        private val clockWords = ("window slot open opens opening hours shift session served service available booked appointment " +
            "delivery arrive arrives arriving").words().toSet()
        private val yearContext = ("in since by from until till before after during around circa of year early late mid summer winter " +
            "spring fall autumn class").words().toSet()
        private val capitalWords = ("IN ON AT TO OF BY OR IS AS IF NO SO WE HE MY ME DO GO UP AN AM PM BE IT US THE AND FOR BUT NOT " +
            "ALL").words().toSet()
        private val referenceLength = mapOf("phone" to 3, "pin" to 3, "strong" to 4, "enter" to 4, "weak" to 5)
        private val singular = setOf("1", "1.0")
        private val runs = rx("""[A-Za-z]+|\d+""")
        private const val zones = "ET|CT|MT|PT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|GMT|UTC|BST|CET|CEST|IST|AEST|AEDT|JST"
        private const val lengths = "mm|cm|km|m|ft|in|inch|inches|feet|foot|metres?|meters?|yards?|yd|px|pixels?"
        private const val versioned = "version|ver|release|firmware|patch|kernel|build|python|node|nodejs|ios|ipados|macos|watchos|tvos|android|" +
            "chrome|firefox|safari|java|php|ruby|rust|swift|kotlin|golang|django|rails|react|angular|vue|docker|" +
            "kubernetes|ubuntu|debian|fedora|windows|linux|postgres|postgresql|mysql|redis|numpy|pytorch|tensorflow|cuda|" +
            "xcode|gcc|clang|unity|minecraft|typescript|bluetooth|usb|hdmi|opengl|vulkan|directx|upgrade[ds]?|update[ds]?|downgrade[ds]?"
        private const val halfDayPattern = """(?:\s?([AaPp])\.[Mm]\.?|\s?([AaPp])[Mm]\b)"""
        private const val currencyCodes = "USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY"
        private const val signAfter = """[$£€¥₹](?![\w$£€¥₹])|(?:$currencyCodes)(?![A-Za-z])"""
        private val currencies = buildMap {
            put("$", Currency("dollar", "dollars", "cent", "cents"))
            put("£", Currency("pound", "pounds", "penny", "pence"))
            put("€", Currency("euro", "euros", "cent", "cents"))
            put("¥", Currency("yen", "yen", "", ""))
            put("₹", Currency("rupee", "rupees", "paisa", "paise"))
            put("USD", getValue("$"))
            put("EUR", getValue("€"))
            put("GBP", getValue("£"))
            put("JPY", getValue("¥"))
            put("INR", getValue("₹"))
            put("CHF", Currency("Swiss franc", "Swiss francs", "centime", "centimes"))
            put("CAD", Currency("Canadian dollar", "Canadian dollars", "cent", "cents"))
            put("AUD", Currency("Australian dollar", "Australian dollars", "cent", "cents"))
            put("CNY", Currency("yuan", "yuan", "", ""))
        }
        private val scaleLetters = mapOf("k" to "thousand", "m" to "million", "b" to "billion", "bn" to "billion", "t" to "trillion")
        private val moneyPattern = rx(
            """(?:(?<![\w.])(-)\s?)?([$£€¥₹]|(?<![A-Za-z])(?:$currencyCodes)(?![A-Za-z]))\s?(-)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s?(thousand|million|billion|trillion|bn|[kKmMbB])(?![A-Za-z]))?"""
        )
        private val moneyAfter = rx(
            """(?:(?<![\w.])(-)\s?)?(?<![\w.,^])(\d{1,3}(?:,\d{3})+|[1-9]\d{0,2}(?: \d{3})+|\d+)(?:\.(\d+))?\s?($signAfter)"""
        )
        private val rangeBeforeSign = rx("""(?<![\w.,-])(\d[\d,]*(?:\.\d+)?)-(?=\d[\d,]*(?:\.\d+)?\s?(?:$signAfter))""")
        private val continentalPattern = rx("""(?<![\w.,])([1-9]\d{0,2}(?:\.\d{3})+),(\d{1,2})(?!\d|[.,]\d)""")
        private val commaAfterSign = rx("""((?:[$£€¥₹]|(?<![A-Za-z])(?:$currencyCodes))\s?-?\d+),(\d{1,2})(?!\d|[.,]\d)""")
        private val commaBeforeSign = rx("""(?<![\w.,])(\d+),(\d{1,2})(?=\s?(?:%|$signAfter))""")
        private val formulaEnd = rx(
            """(?<![\w$])(?<!\d\s)\$(?:(?=[^\s\d$.,;:!?)])[^$\n]{0,80}|(?=\d)[^$\n]{0,80}[=^_\\{}+*/<>][^$\n]{0,80}|(?=\s)[^$\n]{0,80}[=^_\\{}+*<>][^$\n]{0,80})\d\s?\$(?![\w$])"""
        )
        private val vulgarPattern = rx("""(?<![\d.,/])(?:(\d+)\s?)?([½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒])""")
        private val ratioPattern = rx("""(?<![\d:.,])(\d{1,3}):(\d{1,3}(?:,\d{3})+|\d+)(?![\d:]|[.,]\d)""")
        private val codePattern = rx("""(?<![\w.,/-])(#)?([A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)(?![\w-]|[.,]\d)""")
        private val slashed = rx("""(?<![\w.,/-])(\d+(?:/\d+){2,})(?![\w/]|[.,]\d)""")
        private const val core = """[A-Z0-9]*\d[A-Z0-9]*(?: [A-Z0-9]*\d[A-Z0-9]*)+"""
        // The optional trailing letters depend on a matched leading code.
        private val groupedPattern = rx("""(?<![\w.,:/#+-])(\+)?(?:([A-Z]{2}) ($core)(?: ([A-Z]{2})(?![\w]))?|($core))(?![\w]|[.,:/-]\d|\s?[%°])""")

        private fun identifier(text: String, position: Int): String? {
            val words = beforeWords(text, position)
            val last = words.lastOrNull() ?: return null
            if (last in phoneWords || (last in phoneLinks && words.dropLast(1).takeLast(2).any { it in phoneWords })) return "phone"
            val key = words.drop(1).lastOrNull { it !in linkWords } ?: words[0]
            return when (key) {
                in phoneWords -> "phone"
                in pinWords -> "pin"
                in strongWords -> "strong"
                in weakWords -> "weak"
                else -> if (last == "enter") "enter" else null
            }
        }
    }
}
