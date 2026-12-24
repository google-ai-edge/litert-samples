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
// Kotlin port of the English front-end paths in tiny-voca src/tiny_voca/infer.py and src/tiny_voca/text.py at b4603fc4e2baf08b1f91ea3d6ce8591e8eacffe7. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import java.io.File
import java.io.InputStream
import java.io.Reader

/** A spoken substring with parallel model phoneme ids and stress. */
data class PhonemeChunk(val text: String, val ids: IntArray, val stress: IntArray)

/** Zero-padded arrays, in the kit's order and length. Kotlin Int is a signed 32-bit value. */
data class ModelInputs(val tokens: IntArray, val stress: IntArray)

data class SelfTestDifference(val line: Int, val text: String, val expectedJson: String, val actualJson: String)
data class SelfTestResult(val texts: Int, val differences: Int, val firstDifferences: List<SelfTestDifference>)

class TinyVocaFrontend private constructor(private val engine: Phonemizer) {
    /** Split the submitted text in reading order and phonemize each pronounceable chunk. */
    fun chunks(text: String): List<PhonemeChunk> = buildList {
        fun read(piece: String) {
            val phones = try {
                engine.phonemize(piece)
            } catch (_: NothingToPronounce) {
                return
            }
            if (phones.ids.size <= MODEL_WIDTH) {
                add(phones)
                return
            }
            val smaller = shorter(piece)
            require(smaller.isNotEmpty()) { "One word is too long to speak: ${piece.take(40)}" }
            for (part in smaller) read(part)
        }
        for (sentence in sentences(finished(text))) read(sentence)
    }

    /** Phonemize one supplied chunk verbatim, including all its sentence boundaries. */
    fun phonemize(text: String): PhonemeChunk = engine.phonemize(text)

    /** Place the chunk's ids and stress at the start of the two kit arrays. */
    fun pack(chunk: PhonemeChunk): ModelInputs {
        require(chunk.ids.size == chunk.stress.size) { "Phoneme ids and stress must have equal lengths" }
        require(chunk.ids.size <= MODEL_WIDTH) { "Chunk exceeds $MODEL_WIDTH phoneme ids" }
        return ModelInputs(chunk.ids.copyOf(MODEL_WIDTH), chunk.stress.copyOf(MODEL_WIDTH))
    }

    /** Reads the JSONL emitted by the pinned Python oracle, without closing the caller's reader. */
    fun selfTest(oracle: Reader): SelfTestResult {
        var count = 0
        var differences = 0
        val first = ArrayList<SelfTestDifference>()
        for (line in oracle.buffered().lineSequence()) {
            val row = Json.parse(line).obj()
            val text = row.getValue("text").string()
            val expected = row.getValue("chunks").array()
            val actual = chunks(text)
            var equal = expected.size == actual.size && expected.zip(actual).all { (value, chunk) ->
                val fields = value.obj()
                fields.getValue("text") == chunk.text &&
                    fields.getValue("ids").ints().contentEquals(chunk.ids) &&
                    fields.getValue("stress").ints().contentEquals(chunk.stress)
            }
            val kit = row["kit"]?.obj()
            val inputs = if (kit != null) pack(phonemize(text)) else null
            if (kit != null && inputs != null) {
                equal = equal && kit.getValue("tokens").ints().contentEquals(inputs.tokens) &&
                    kit.getValue("stress").ints().contentEquals(inputs.stress)
            }
            count++
            if (!equal) {
                differences++
                if (first.size < 10) first.add(SelfTestDifference(count, text, line, Json.encode(record(text, actual, inputs))))
            }
        }
        return SelfTestResult(count, differences, first)
    }

    internal fun record(text: String, kit: Boolean): Map<String, Any?> =
        record(text, chunks(text), if (kit) pack(phonemize(text)) else null)

    private fun record(text: String, chunks: List<PhonemeChunk>, kit: ModelInputs?): Map<String, Any?> = buildMap {
        put("text", text)
        put("chunks", chunks.map { mapOf("text" to it.text, "ids" to it.ids, "stress" to it.stress) })
        if (kit != null) put("kit", mapOf("tokens" to kit.tokens, "stress" to kit.stress))
    }

    companion object {
        const val MODEL_WIDTH = 256

        /**
         * Loads assets once. The opener returns a fresh stream per relative path such as
         * phonemizer/lexicon.tsv or data/letters.txt. The loader closes the streams.
         */
        @JvmStatic
        fun load(openAsset: (String) -> InputStream): TinyVocaFrontend =
            TinyVocaFrontend(Phonemizer({ openAsset("phonemizer/$it") }, Tables { openAsset("data/$it") }))

        @JvmStatic
        fun load(assetDirectory: File): TinyVocaFrontend = load { File(assetDirectory, it).inputStream() }

        @JvmStatic
        fun load(phonemizerDirectory: File, tablesDirectory: File): TinyVocaFrontend =
            load { path ->
                val base = if (path.startsWith("phonemizer/")) phonemizerDirectory else tablesDirectory
                File(base, path.substringAfter('/')).inputStream()
            }

        private val spaces = Regex("[$SPACE_CLASS\uFEFF]+")
        private val trailingSpace = Regex("[$SPACE_CLASS\uFEFF]+$")
        private val sentenceEnd = rx("""(?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-Z0-9])""")
        private val notAnEnd = Regex(
            """(?i)(?<![A-Za-z0-9_])(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m|[A-Z])\.$"""
        )
        private val clauseEnd = rx("""(?<=[,;:—])\s+""")
        private val closing = "\"'”’)]»".toCharArray()

        internal fun sentences(text: String): List<String> = buildList {
            var current = ""
            for (part in sentenceEnd.split(spaces.replace(text, " ").pyStrip())) {
                current = if (current.isEmpty()) part else "$current $part"
                if (!notAnEnd.containsMatchIn(current)) {
                    if (current.hasAlnum()) add(current)
                    current = ""
                }
            }
            if (current.hasAlnum()) add(current)
        }

        internal fun finished(text: String): String {
            val body = trailingSpace.replace(text, "")
            if (body.isEmpty()) return text
            val last = spaces.split(body).last()
            val marked = if (last.hasAlnum()) {
                last.trimEnd(*closing).lastOrNull() in setOf('.', '!', '?', '…', ',', ';', ':')
            } else last.any { it in ".!?…" } || last in setOf(",", ";", ":")
            return if (marked) text else "$body."
        }

        internal fun shorter(text: String): List<String> {
            val clauses = clauseEnd.split(text)
            if (clauses.size > 1) return clauses
            val words = text.split(' ')
            if (words.size < 2) return emptyList()
            val half = (words.size + 1) / 2
            return listOf(words.take(half).joinToString(" "), words.drop(half).joinToString(" "))
        }
    }
}
