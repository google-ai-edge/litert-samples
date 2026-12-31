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
// Kotlin port of dizione src/dizione/sentence.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

internal data class SpokenWord(
    val word: String,
    var phones: Pronunciation,
    val kind: String = "c",
    val final: Pronunciation? = null,
    val attach: Boolean = false,
)

internal object Sentence {
    private val split = mapOf("ɑːɹ" to "ɑː", "ɔːɹ" to "ɔː", "oːɹ" to "oː", "ɪɹ" to "ɪ", "ɛɹ" to "ɛ", "ʊɹ" to "ʊ")
    private val rhotic = setOf("ɚ", "ɜː", "aɪɚ")
    private val noLinkBefore = setOf("and", "or", "if")
    private val flapBeforeVowel = setOf("it", "at")

    private fun unstress(phones: Pronunciation): Pronunciation = phones.map { it.copy(stress = 0) }

    fun promote(phones: Pronunciation): Pronunciation {
        if (phones.any { it.stress == 1 }) return phones
        val secondary = phones.indexOfLast { it.stress == 2 }
        val target = if (secondary >= 0) secondary else phones.indexOfFirst { it.symbol in Phones.vowels }
        return phones.mapIndexed { index, phone -> if (index == target) phone.copy(stress = 1) else phone }
    }

    fun stressClause(words: List<SpokenWord>) {
        var primaryFollows = false
        for (index in words.indices.reversed()) {
            val word = words[index]
            fun promoted() = word.final ?: promote(word.phones)
            word.phones = when (word.kind) {
                "u" -> unstress(word.phones)
                "uf" -> if (index == words.lastIndex) promoted() else unstress(word.phones)
                "ur" -> if (primaryFollows) unstress(word.phones) else promoted()
                "s" -> if (primaryFollows) word.phones else promoted()
                "si" -> when {
                    !primaryFollows -> promoted()
                    index == 0 -> word.phones
                    else -> unstress(word.phones)
                }
                "pf" -> if (index == words.lastIndex) promoted() else word.phones
                else -> word.phones
            }
            primaryFollows = primaryFollows || word.phones.any { it.stress == 1 }
        }
        if (words.none { word -> word.phones.any { it.stress != 0 } }) {
            words.lastOrNull { word -> word.phones.any { it.symbol in Phones.vowels } }?.let {
                it.phones = promote(it.phones)
            }
        }
    }

    fun joinClause(words: List<SpokenWord>) {
        for (index in 0 until words.lastIndex) {
            val word = words[index]
            val following = words[index + 1]
            if (word.phones.isEmpty() || following.phones.firstOrNull()?.symbol !in Phones.vowels) continue
            val (last, stress) = word.phones.last()
            word.phones = when {
                word.word.substringAfterLast(' ') == "the" && last == "ə" -> word.phones.dropLast(1) + Phone("ɪ", stress)
                word.word.substringAfterLast(' ') == "to" && last == "ə" -> word.phones.dropLast(1) + Phone("ʊ", stress)
                following.word.substringBefore(' ') in noLinkBefore -> continue
                last in split -> word.phones.dropLast(1) + listOf(Phone(split.getValue(last), stress), Phone("ɹ"))
                last in rhotic -> word.phones + Phone("ɹ")
                last == "t" && word.word in flapBeforeVowel && word.phones.size > 1 &&
                    word.phones[word.phones.lastIndex - 1].symbol in Phones.vowels -> word.phones.dropLast(1) + Phone("ɾ")
                else -> continue
            }
        }
    }

    fun groups(words: List<SpokenWord>): List<Pronunciation> {
        val out = ArrayList<MutableList<Phone>>()
        for (word in words) {
            if (word.attach && out.isNotEmpty()) out.last().addAll(word.phones)
            else out.add(word.phones.toMutableList())
        }
        return out.filter { it.isNotEmpty() }
    }
}
