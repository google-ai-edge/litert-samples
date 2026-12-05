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
// Kotlin support for the Python text conventions in dizione src/dizione/normalize.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4 and tiny-voca src/tiny_voca/infer.py at b4603fc4e2baf08b1f91ea3d6ce8591e8eacffe7. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import java.text.Normalizer
import java.util.concurrent.ConcurrentHashMap
import java.util.regex.Pattern

internal const val SPACE_CLASS = "\u0009-\u000D\u001C-\u0020\u0085\u00A0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000"
private const val WORD_CLASS = "\\p{L}\\p{N}_"
private const val DIGIT_CLASS = "\\p{Nd}"
private val patterns = ConcurrentHashMap<String, Regex>()
private val spaces = Regex("[$SPACE_CLASS]+")
private val alpha = Regex("\\p{L}+")
private val alnum = Regex("[\\p{L}\\p{N}]")
private val digits = Regex("\\p{Nd}+")
private val cased = Regex("[\\p{Lu}\\p{Ll}\\p{Lt}]")
private val notUppercase = Regex("[\\p{Ll}\\p{Lt}]")
private val notLowercase = Regex("[\\p{Lu}\\p{Lt}]")

// Explicit classes give the same word boundaries on the JVM and the Android ICU regex engine.
internal fun rx(pattern: String): Regex = patterns.getOrPut(pattern) {
    val caseInsensitive = pattern.startsWith("(?iu)")
    // Pass Unicode case as a Java flag because Android uses ICU inline syntax.
    val flags = Pattern.UNIX_LINES or
        (if (caseInsensitive) Pattern.CASE_INSENSITIVE or Pattern.UNICODE_CASE else 0)
    val result = StringBuilder()
    var inClass = false
    var index = if (caseInsensitive) "(?iu)".length else 0
    while (index < pattern.length) {
        val char = pattern[index++]
        if (char == '\\' && index < pattern.length) {
            val escape = pattern[index++]
            val contents = when (escape) {
                'w' -> WORD_CLASS
                'd' -> DIGIT_CLASS
                's' -> SPACE_CLASS
                else -> null
            }
            when {
                contents != null -> if (inClass) result.append(contents) else result.append("[$contents]")
                escape == 'S' && !inClass -> result.append("[^$SPACE_CLASS]")
                escape == 'b' && !inClass -> result.append(
                    "(?:(?<=[$WORD_CLASS])(?![$WORD_CLASS])|(?<![$WORD_CLASS])(?=[$WORD_CLASS]))"
                )
                else -> result.append('\\').append(escape)
            }
        } else {
            if (char == '[') inClass = true
            if (char == ']') inClass = false
            result.append(char)
        }
    }
    Pattern.compile(result.toString(), flags).toRegex()
}

internal fun MatchResult.g(group: Int): String = groupValues[group]
internal fun MatchResult.optional(group: Int): String? = groups[group]?.value
internal val MatchResult.start: Int get() = range.first
internal val MatchResult.end: Int get() = range.last + 1
internal fun Regex.prefix(text: String): MatchResult? = find(text)?.takeIf { it.start == 0 }

internal fun String.words(): List<String> = trim(::pythonSpace).let { if (it.isEmpty()) emptyList() else spaces.split(it) }
internal fun String.pyStrip(): String = trim(::pythonSpace)
internal fun String.pyLstrip(): String = trimStart(::pythonSpace)
internal fun String.pyRstrip(): String = trimEnd(::pythonSpace)
internal fun pythonSpace(char: Char): Boolean = char in '\u0009'..'\u000D' || char in '\u001C'..' ' ||
    char in "\u0085\u00A0\u1680\u2028\u2029\u202F\u205F\u3000" || char in '\u2000'..'\u200A'
internal fun String.alpha(): Boolean = alpha.matches(this)
internal fun String.hasAlnum(): Boolean = alnum.containsMatchIn(this)
internal fun String.decimal(): Boolean = digits.matches(this)
internal fun String.upper(): Boolean = cased.containsMatchIn(this) && !notUppercase.containsMatchIn(this)
internal fun String.lower(): Boolean = cased.containsMatchIn(this) && !notLowercase.containsMatchIn(this)
internal fun String.startsAny(vararg prefixes: String): Boolean = prefixes.any { startsWith(it) }
internal fun String.endsAny(vararg suffixes: String): Boolean = suffixes.any { endsWith(it) }
internal fun String.nfkc(): String = Normalizer.normalize(this, Normalizer.Form.NFKC)
internal fun String.nfkd(): String = Normalizer.normalize(this, Normalizer.Form.NFKD)
internal fun String.nextAfter(utf16: Int): String =
    if (utf16 >= length) "" else substring(utf16, utf16 + Character.charCount(codePointAt(utf16)))
internal fun String.previousBefore(utf16: Int): String =
    if (utf16 <= 0) "" else substring(utf16 - Character.charCount(codePointBefore(utf16)), utf16)
internal inline fun String.eachCodePoint(action: (String) -> Unit) {
    var offset = 0
    while (offset < length) {
        val char = nextAfter(offset)
        action(char)
        offset += char.length
    }
}
