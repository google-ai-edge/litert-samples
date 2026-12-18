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
// Kotlin port of dizione src/dizione/symbols.py and tiny-voca src/tiny_voca/text.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4 and b4603fc4e2baf08b1f91ea3d6ce8591e8eacffe7 respectively. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

internal data class Phone(val symbol: String, val stress: Int = 0)
internal typealias Pronunciation = List<Phone>

internal object Phones {
    val punctuation = ", . ? ! ; : \" ' ( ) — …".split(' ').toSet()
    val vowels = "ə ɐ ɚ ᵻ ɪ i iː ɛ æ ʌ ɑː ɔ ɔː ʊ uː ɜː eɪ aɪ ɔɪ oʊ aʊ iə oː ɑːɹ ɔːɹ oːɹ ɪɹ ɛɹ ʊɹ aɪɚ aɪə əl n̩".split(' ').toSet()
    val consonants = "p b t d k ɡ f v θ ð s z ʃ ʒ h m n ŋ l ɹ j w tʃ dʒ ɾ ʔ".split(' ')
    val phoneSymbols = consonants.toSet() + vowels
    val ids = (listOf("<pad>", "<bos>", "<eos>", "<sp>", "<unk>") + punctuation + consonants + vowels)
        .withIndex().associate { (index, symbol) -> symbol to index }

    fun parse(text: String): Pronunciation = text.words().map { unit ->
        val stress = when (unit[0]) { 'ˈ' -> 1; 'ˌ' -> 2; else -> 0 }
        val symbol = if (stress == 0) unit else unit.substring(1)
        require(symbol in phoneSymbols) { "Unknown phone $symbol" }
        require(stress == 0 || symbol in vowels) { "Stress on consonant $symbol" }
        Phone(symbol, stress)
    }

    fun notes(vararg symbols: String): Pronunciation = symbols.map { Phone(it) }
}

// This exception is used for empty spoken sentences in tiny-voca's sentence loop.
internal class NothingToPronounce : IllegalArgumentException("The text has nothing to pronounce")
