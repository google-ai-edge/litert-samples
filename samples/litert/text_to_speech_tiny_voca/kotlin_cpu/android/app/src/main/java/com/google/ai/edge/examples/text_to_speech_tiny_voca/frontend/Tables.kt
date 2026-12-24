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
// Kotlin port of dizione src/dizione/tables.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import java.io.InputStream

internal class Tables(private val open: (String) -> InputStream) {
    fun rows(name: String): List<List<String>> = open(name).bufferedReader(Charsets.UTF_8).useLines { lines ->
        lines.map { it.pyStrip() }.filter { it.isNotEmpty() && !it.startsWith('#') }
            .map { line -> columns.split(line).map { it.pyStrip() } }.toList()
    }

    fun mapping(name: String): Map<String, String> = rows(name).associate { it[0] to it.getOrElse(1) { "" } }

    data class Form(val kind: String, val phones: List<Pronunciation>, val final: Pronunciation?)

    fun forms(name: String): Map<String, Form> = rows(name).associate { fields ->
        require(fields.size in 3..4 && fields[1] in classes) { "Invalid form in $name" }
        val forms = fields[2].split('|').map(Phones::parse)
        if (forms.size > 1) {
            require(fields[1] == "p" && forms.size == fields[0].words().size) { "Invalid phrase in $name" }
        }
        fields[0] to Form(fields[1], forms, fields.getOrNull(3)?.let(Phones::parse))
    }

    data class Entry(val phones: Pronunciation?, val arpa: List<String>?) {
        fun resolve(word: String, aligner: Aligner): Pronunciation =
            phones ?: arpa!!.let { Convert.convert(word, it, aligner.align(word, it)) }

        companion object {
            fun parse(text: String): Entry {
                val symbols = text.words()
                return if (Convert.isArpabet(symbols)) Entry(null, symbols) else Entry(Phones.parse(text), null)
            }
        }
    }

    companion object {
        private val columns = Regex("""\t+| {2,}""")
        private val classes = setOf("u", "uf", "ur", "s", "ss", "si", "pf", "p")
    }
}
