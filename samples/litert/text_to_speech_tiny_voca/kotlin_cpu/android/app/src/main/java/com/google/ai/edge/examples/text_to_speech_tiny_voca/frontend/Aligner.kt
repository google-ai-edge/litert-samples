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
// Kotlin port of the runtime aligner in dizione src/dizione/align.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

internal fun arpaBase(symbol: String): String = symbol.trimEnd('0', '1', '2')

internal class Aligner(data: Map<String, Any?>) {
    private val scores = data.mapValues { (_, runs) -> runs.obj().mapValues { (_, score) -> score.double() } }

    fun align(word: String, phones: List<String>): List<String>? {
        val maxRun = 4
        val letters = word.length
        if (phones.isEmpty() || letters > maxRun * phones.size) return null
        val low = -1e18
        val best = Array(phones.size + 1) { DoubleArray(letters + 1) { low } }
        val step = Array(phones.size + 1) { IntArray(letters + 1) }
        best[0][0] = 0.0
        for ((index, symbol) in phones.withIndex()) {
            val table = scores[arpaBase(symbol)]
            val previous = best[index]
            val row = best[index + 1]
            for (end in 0..letters) {
                for (length in 0..minOf(maxRun, end)) {
                    val start = end - length
                    if (previous[start] <= low) continue
                    val score = table?.get(word.substring(start, end)) ?: (-14.0 - 2.0 * kotlin.math.abs(length - 1))
                    val value = previous[start] + score
                    if (value > row[end]) {
                        row[end] = value
                        step[index + 1][end] = length
                    }
                }
            }
        }
        if (best.last()[letters] <= low) return null
        val runs = Array(phones.size) { "" }
        var end = letters
        for (position in phones.indices.reversed()) {
            val start = end - step[position + 1][end]
            runs[position] = word.substring(start, end)
            end = start
        }
        return runs.asList()
    }
}
