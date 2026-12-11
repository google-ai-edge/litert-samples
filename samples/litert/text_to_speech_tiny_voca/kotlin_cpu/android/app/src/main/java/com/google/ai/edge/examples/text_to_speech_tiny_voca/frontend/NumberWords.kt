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
// Kotlin port of dizione src/dizione/normalize.py number helpers at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import java.math.BigInteger

internal object NumberWords {
    private val ones = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen " +
        "fifteen sixteen seventeen eighteen nineteen").words()
    private val tens = "twenty thirty forty fifty sixty seventy eighty ninety".words()
    private val scales = "thousand million billion trillion quadrillion quintillion".words()
    private val ordinals = mapOf(
        "one" to "first", "two" to "second", "three" to "third", "five" to "fifth",
        "eight" to "eighth", "nine" to "ninth", "twelve" to "twelfth",
    )
    private val thousand = BigInteger.valueOf(1000)
    private val scaleBounds = (1..scales.size + 1).map { thousand.pow(it) }

    fun decimalInt(text: String): Int = decimalAscii(text).toInt()
    fun big(text: String): BigInteger = BigInteger(decimalAscii(text))

    private fun decimalAscii(text: String): String = buildString(text.length) {
        text.eachCodePoint {
            val digit = Character.digit(it.codePointAt(0), 10)
            append(if (digit >= 0) ('0' + digit).toString() else it)
        }
    }

    fun cardinal(text: String): String = cardinal(big(text))
    fun cardinal(number: Int): String = cardinal(BigInteger.valueOf(number.toLong()))
    fun cardinal(number: BigInteger): String {
        if (number.signum() < 0) return "minus " + cardinal(number.negate())
        if (number < thousand) return belowThousand(number.toInt())
        if (number >= scaleBounds.last()) return digits(number.toString())
        var remaining = number
        val words = ArrayList<String>()
        for (i in scales.indices.reversed()) {
            val (count, rest) = remaining.divideAndRemainder(scaleBounds[i])
            if (count.signum() != 0) words.add(belowThousand(count.toInt()) + " " + scales[i])
            remaining = rest
        }
        if (remaining.signum() != 0) words.add(belowThousand(remaining.toInt()))
        return words.joinToString(" ")
    }

    private fun belowThousand(number: Int): String = when {
        number < 20 -> ones[number]
        number < 100 -> tens[number / 10 - 2] + if (number % 10 == 0) "" else " " + ones[number % 10]
        else -> ones[number / 100] + " hundred" + if (number % 100 == 0) "" else " " + belowThousand(number % 100)
    }

    fun ordinal(value: String): String = ordinal(big(value))
    fun ordinal(value: Int): String = ordinal(BigInteger.valueOf(value.toLong()))
    private fun ordinal(value: BigInteger): String {
        val all = cardinal(value)
        val last = all.substringAfterLast(' ')
        val ending = ordinals[last] ?: if (last.endsWith('y')) last.dropLast(1) + "ieth" else last + "th"
        return all.dropLast(last.length) + ending
    }

    fun digits(text: String, zero: String = "zero"): String = buildList {
        text.eachCodePoint { char ->
            val value = Character.digit(char.codePointAt(0), 10)
            if (value >= 0) add(if (char == "0") zero else ones[value])
        }
    }.joinToString(" ")

    fun year(number: Int): String {
        if (number !in 1000..2999) return cardinal(number)
        val high = number / 100
        val low = number % 100
        return when {
            low == 0 -> if (high % 10 == 0) cardinal(number) else cardinal(high) + " hundred"
            high == 20 && low < 10 -> "two thousand " + ones[low]
            low < 10 -> cardinal(high) + " oh " + ones[low]
            else -> cardinal(high) + " " + cardinal(low)
        }
    }

    fun pairs(number: Int): String {
        val high = number / 100
        val low = number % 100
        return when {
            number !in 100..9999 || (low == 0 && (high < 10 || high % 10 == 0)) -> cardinal(number)
            low == 0 -> cardinal(high) + " hundred"
            low < 10 -> cardinal(high) + " oh " + ones[low]
            else -> cardinal(high) + " " + cardinal(low)
        }
    }

    fun number(text: String): String {
        val clean = text.replace(",", "")
        val whole = clean.substringBefore('.')
        val fraction = clean.substringAfter('.', "")
        if (fraction.isNotEmpty()) return (if (whole.isNotEmpty()) cardinal(whole) else "") + " point " + digits(fraction)
        return if ((whole.length > 1 && whole.startsWith('0')) || whole.length > 18) digits(whole) else cardinal(whole)
    }

    fun duration(hours: Int, minutes: Int, seconds: Int): String {
        val parts = listOf(hours to "hour", minutes to "minute", seconds to "second").mapNotNull { (count, name) ->
            if (count == 0) null else "${cardinal(count)} $name" + if (count == 1) "" else "s"
        }
        return when (parts.size) {
            0 -> "zero seconds"
            1 -> parts.first()
            else -> parts.dropLast(1).joinToString(", ") + " and " + parts.last()
        }
    }

    fun plural(words: String): String {
        val last = words.substringAfterLast(' ')
        return words.dropLast(last.length) + if (last.endsWith('y')) last.dropLast(1) + "ies" else last + "s"
    }

    fun fraction(top: Int, bottom: Int, article: Boolean = false): String {
        val (one, many) = when (bottom) {
            2 -> "half" to "halves"
            4 -> "quarter" to "quarters"
            else -> ordinal(bottom).let { it to (it + "s") }
        }
        if (top != 1) return "${cardinal(top)} $many"
        return (if (article) if (one.first() in "aeiou") "an " else "a " else "one ") + one
    }

    fun versionPart(part: String): String = if (part.length > 2) digits(part) else number(part)
    fun minor(part: String): String = if (part.startsWith('0')) digits(part, "oh") else cardinal(part)
    fun short(text: String): Boolean = !text.startsWith('0') && (text.length <= 2 || text.drop(1).all { it == '0' })

    fun decimalComma(text: String): String =
        if (rx("""\d+,\d{1,2}""").matches(text)) text.replace(',', '.') else text

    fun addressDigits(text: String): String = when {
        text.length <= 2 && !(text.length == 2 && text.startsWith('0')) -> cardinal(text)
        text.length == 4 && decimalInt(text) in 1900..2099 -> year(decimalInt(text))
        else -> digits(text)
    }
}

internal const val SPELL = "\uE000"
internal const val END_SPELL = "\uE001"
internal const val INLINE = "\uE003"
internal const val INLINE_BASE = 0xE100
internal const val IS = "\uE006"
internal fun spelled(letters: String): String = "$SPELL$letters$END_SPELL"
internal fun beforeWords(text: String, position: Int, count: Int = 4): List<String> {
    val context = text.substring(maxOf(0, position - 80), position)
    val clause = rx("""[.!?;…]\s|[()"]""").split(context).last()
    return rx("[A-Za-z]+").findAll(clause).map { it.value.lowercase() }.toList().takeLast(count)
}
