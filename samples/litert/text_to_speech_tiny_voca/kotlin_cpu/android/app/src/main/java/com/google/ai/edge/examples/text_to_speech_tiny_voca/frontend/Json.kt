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
// Original JSON reader from the verified Kotlin front end for the tiny-voca phonemizer assets.
// SPDX-License-Identifier: Apache-2.0
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import java.io.Reader

internal object Json {
    fun read(reader: Reader): Any? = parse(reader.readText())
    fun parse(text: String): Any? = Parser(text).parse()

    private class Parser(private val text: String) {
        private var position = 0

        fun parse(): Any? {
            val result = value()
            space()
            require(position == text.length) { "Extra JSON input at $position" }
            return result
        }

        private fun space() {
            while (position < text.length && text[position] in " \t\n\r") position++
        }

        private fun take(char: Char): Boolean {
            space()
            if (text.getOrNull(position) != char) return false
            position++
            return true
        }

        private fun expect(char: Char) {
            require(take(char)) { "Expected '$char' at $position" }
        }

        private fun value(): Any? {
            space()
            return when (text.getOrNull(position)) {
                '"' -> string()
                '{' -> obj()
                '[' -> array()
                't' -> literal("true", true)
                'f' -> literal("false", false)
                'n' -> literal("null", null)
                '-', in '0'..'9' -> number()
                else -> error("Expected JSON value at $position")
            }
        }

        private fun literal(word: String, value: Any?): Any? {
            require(text.startsWith(word, position)) { "Expected $word at $position" }
            position += word.length
            return value
        }

        private fun string(): String {
            expect('"')
            return buildString {
                while (position < text.length) {
                    val char = text[position++]
                    if (char == '"') return@buildString
                    if (char != '\\') {
                        require(char >= ' ') { "Unescaped control character at $position" }
                        append(char)
                        continue
                    }
                    require(position < text.length) { "Incomplete JSON escape" }
                    append(when (val escaped = text[position++]) {
                        '"', '\\', '/' -> escaped
                        'b' -> '\b'
                        'f' -> '\u000C'
                        'n' -> '\n'
                        'r' -> '\r'
                        't' -> '\t'
                        'u' -> {
                            require(position + 4 <= text.length) { "Incomplete JSON Unicode escape" }
                            text.substring(position, position + 4).toInt(16).toChar().also { position += 4 }
                        }
                        else -> error("Invalid JSON escape at $position")
                    })
                }
                error("Unterminated JSON string")
            }
        }

        private fun obj(): Map<String, Any?> {
            expect('{')
            val result = linkedMapOf<String, Any?>()
            if (!take('}')) {
                do {
                    val key = string()
                    expect(':')
                    result[key] = value()
                } while (take(','))
                expect('}')
            }
            return result
        }

        private fun array(): List<Any?> {
            expect('[')
            val result = ArrayList<Any?>()
            if (!take(']')) {
                do {
                    result.add(value())
                } while (take(','))
                expect(']')
            }
            return result
        }

        private fun number(): Number {
            val start = position
            if (text[position] == '-') position++
            val first = text.getOrNull(position)
            require(first != null && first in '0'..'9') { "Expected digits at $position" }
            if (first == '0') position++ else numberDigits()
            var fractional = false
            if (text.getOrNull(position) == '.') {
                position++
                fractional = true
                numberDigits()
            }
            if (text.getOrNull(position) == 'e' || text.getOrNull(position) == 'E') {
                position++
                if (text.getOrNull(position) == '+' || text.getOrNull(position) == '-') position++
                fractional = true
                numberDigits()
            }
            val number = text.substring(start, position)
            return if (fractional) number.toDouble() else number.toLongOrNull() ?: number.toDouble()
        }

        private fun numberDigits() {
            val start = position
            while (position < text.length && text[position] in '0'..'9') position++
            require(position > start) { "Expected digits at $position" }
        }
    }

    fun encode(value: Any?): String = buildString { write(value) }

    private fun StringBuilder.write(value: Any?) {
        when (value) {
            null -> append("null")
            is String -> {
                append('"')
                for (char in value) {
                    when (char) {
                        '"' -> append("\\\"")
                        '\\' -> append("\\\\")
                        '\n' -> append("\\n")
                        '\r' -> append("\\r")
                        '\t' -> append("\\t")
                        else -> if (char < ' ') append("\\u").append(char.code.toString(16).padStart(4, '0')) else append(char)
                    }
                }
                append('"')
            }
            is Number, is Boolean -> append(value)
            is IntArray -> value.joinTo(this, ",", "[", "]")
            is Iterable<*> -> {
                append('[')
                value.forEachIndexed { index, item ->
                    if (index > 0) append(',')
                    write(item)
                }
                append(']')
            }
            is Map<*, *> -> {
                append('{')
                value.entries.forEachIndexed { index, entry ->
                    if (index > 0) append(',')
                    write(entry.key as String)
                    append(':')
                    write(entry.value)
                }
                append('}')
            }
            else -> error("Value has no JSON representation")
        }
    }
}

@Suppress("UNCHECKED_CAST")
internal fun Any?.obj(): Map<String, Any?> = this as Map<String, Any?>
internal fun Any?.array(): List<Any?> = this as List<*>
internal fun Any?.string(): String = this as String
internal fun Any?.int(): Int = (this as Number).toInt()
internal fun Any?.double(): Double = (this as Number).toDouble()
internal fun Any?.ints(): IntArray = array().map { it.int() }.toIntArray()
