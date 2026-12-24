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
// Kotlin port of dizione src/dizione/morphology.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

internal object Morphology {
    private val shortStem = rx("""(?:^|[^aeiou])[aeiou](?:[bcdfgklmnprstvz]|th)$""")
    private val sibilants = setOf("s", "z", "ʃ", "ʒ", "tʃ", "dʒ")
    private val voiceless = setOf("p", "t", "k", "f", "θ", "ʔ")
    private val rhotic = setOf("ɚ", "ɜː", "aɪɚ", "ʊɹ")
    private val split = mapOf("ɑːɹ" to "ɑː", "ɔːɹ" to "ɔː", "oːɹ" to "oː", "ɪɹ" to "ɪ", "ɛɹ" to "ɛ")
    private const val CONSONANT_LETTERS = "bcdfghjklmnpqrstvwxz"
    private val endings = listOf(
        "fully:f əl i", "lessly:l ə s l i", "ness:n ə s", "less:l ə s", "ments:m ə n t s", "ment:m ə n t",
        "ful:f əl", "ship:ʃ ˌɪ p", "hood:h ˌʊ d", "like:l ˌaɪ k", "dom:d ə m", "ish:ɪ ʃ", "able:ə b əl",
        "ism:ɪ z ə m", "ist:ɪ s t", "wards:w ɚ d z", "ward:w ɚ d", "age:ɪ dʒ", "ers:ɚ z", "er:ɚ",
        "est:ɪ s t", "y:i",
    ).map { it.substringBefore(':') to Phones.parse(it.substringAfter(':')) }

    private data class Prefix(val spelling: String, val plain: Pronunciation, val stressed: Pronunciation)

    private val prefixes = listOf(
        "under:ˌʌ n d ɚ", "over:ˌoʊ v ɚ", "anti:ˌæ n t i", "semi:s ˌɛ m i", "non:n ˌɑː n", "out:ˌaʊ t",
        "dis:d ɪ s|d ˌɪ s", "mis:m ɪ s|m ˌɪ s", "un:ʌ n|ˌʌ n", "in:ɪ n|ˌɪ n", "re:ɹ ᵻ|ɹ ˌiː", "pre:p ɹ ˌiː",
    ).map { row ->
        val forms = row.substringAfter(':')
        Prefix(row.substringBefore(':'), Phones.parse(forms.substringBefore('|')), Phones.parse(forms.substringAfter('|')))
    }
    private val british = ("isation:ization ising:izing ised:ized ises:izes ise:ize yse:yze " +
        "our:or ourable:orable ours:ors oured:ored ouring:oring tre:ter tres:ters bre:ber ence:ense ogue:og mme:m " +
        "lled:led lling:ling ller:ler oul:ol ae:e enqui:inqui")
        .split(' ').map { it.substringBefore(':') to it.substringAfter(':') }

    private fun join(stem: Pronunciation, ending: Pronunciation): Pronunciation {
        if (stem.isEmpty() || ending.isEmpty()) return stem + ending
        val (last, stress) = stem.last()
        val (first, firstStress) = ending.first()
        var body = stem
        if (first in Phones.vowels) {
            body = when {
                last in split -> stem.dropLast(1) + listOf(Phone(split.getValue(last), stress), Phone("ɹ"))
                last in rhotic -> stem + Phone("ɹ")
                last == "t" && stem.size > 1 && (stem[stem.lastIndex - 1].symbol in Phones.vowels ||
                    stem[stem.lastIndex - 1].symbol == "ɹ") && firstStress == 0 &&
                    !(first == "ə" && ending.getOrNull(1)?.symbol == "n") -> stem.dropLast(1) + Phone("ɾ")
                last == "i" && first != "ɪ" -> stem.dropLast(1) + Phone("ɪ", stress)
                else -> stem
            }
        } else if (last == "i" && first in setOf("n", "l", "f", "m")) {
            body = stem.dropLast(1) + Phone("ɪ", stress)
        } else if (last == "n" && first in setOf("k", "ɡ")) {
            body = stem.dropLast(1) + Phone("ŋ")
        }
        return body + ending
    }

    fun plural(stem: Pronunciation): Pronunciation = join(stem, when (stem.last().symbol) {
        in sibilants -> Phones.notes("ᵻ", "z")
        in voiceless -> Phones.notes("s")
        else -> Phones.notes("z")
    })

    private fun past(stem: Pronunciation): Pronunciation = join(stem, when (stem.last().symbol) {
        "t", "d", "ɾ" -> Phones.notes("ᵻ", "d")
        in voiceless, "s", "ʃ", "tʃ" -> Phones.notes("t")
        else -> Phones.notes("d")
    })

    private fun adverb(stem: Pronunciation): Pronunciation =
        join(stem, if (stem.last().symbol in setOf("əl", "l")) Phones.notes("i") else Phones.notes("l", "i"))

    private fun stems(body: String): List<String> {
        val out = mutableListOf(body)
        if (body.length > 2 && body.last() == body[body.lastIndex - 1] && body.last() in CONSONANT_LETTERS) {
            out.add(body.dropLast(1))
        }
        if (body.isNotEmpty() && body.last() in CONSONANT_LETTERS + "u") {
            out.add(if (shortStem.containsMatchIn(body)) 0 else out.size, body + "e")
        }
        if (body.endsWith('i') && body.length > 2) out.add(body.dropLast(1) + "y")
        return out
    }

    fun compound(first: Pronunciation, second: Pronunciation): Pronunciation =
        join(first, second.map { if (it.stress == 1) it.copy(stress = 2) else it })

    fun derive(
        word: String,
        lookup: (String) -> Pronunciation?,
        part: (String) -> Pronunciation?,
        depth: Int = 0,
    ): Pronunciation? {
        fun stem(spelling: String): Pronunciation? {
            if (spelling.length < 2) return null
            return lookup(spelling) ?: if (depth < 2) derive(spelling, lookup, part, depth + 1) else null
        }

        fun first(candidates: List<String>, build: (Pronunciation) -> Pronunciation?): Pronunciation? {
            for (spelling in candidates) {
                val found = stem(spelling)
                if (!found.isNullOrEmpty()) return build(found)
            }
            return null
        }

        if (word.endsWith("'s")) return first(listOf(word.dropLast(2)), ::plural)
        if (word.endsWith("s'")) return first(listOf(word.dropLast(1))) { it }
        if (word.endsWith("ies") && word.length > 4) first(listOf(word.dropLast(3) + "y"), ::plural)?.let { return it }
        if (word.endsWith("ves") && word.length > 4) {
            first(listOf(word.dropLast(3) + "f", word.dropLast(3) + "fe")) {
                if (it.last().symbol == "f") join(it.dropLast(1) + Phone("v"), Phones.notes("z")) else null
            }?.let { return it }
        }
        if (word.endsWith("es") && word.length > 3 && word[word.lastIndex - 2] in "sxzh") {
            first(listOf(word.dropLast(2)), ::plural)?.let { return it }
        }
        if (word.endsWith('s') && !word.endsAny("ss", "us", "is") && word.length > 3) {
            first(listOf(word.dropLast(1)), ::plural)?.let { return it }
        }
        if (word.endsWith("ied") && word.length > 4) first(listOf(word.dropLast(3) + "y"), ::past)?.let { return it }
        if (word.endsWith("ed") && word.length > 3) first(stems(word.dropLast(2)), ::past)?.let { return it }
        if (word.endsWith("ing") && word.length > 4) {
            first(stems(word.dropLast(3))) { join(it, Phones.notes("ɪ", "ŋ")) }?.let { return it }
        }
        if (word.endsWith("ily") && word.length > 4) first(listOf(word.dropLast(3) + "y"), ::adverb)?.let { return it }
        if (word.endsWith("ly") && word.length > 3) {
            val body = word.dropLast(2)
            val candidates = if (word.endsAny("bly", "ply")) listOf(body, body + "le", word.dropLast(1) + "e") else listOf(body)
            first(candidates, ::adverb)?.let { return it }
        }
        for ((spelling, phones) in endings) {
            if (!word.endsWith(spelling) || word.length - spelling.length <= 2) continue
            val body = word.dropLast(spelling.length)
            if (spelling == "y" && body.last() !in CONSONANT_LETTERS) continue
            val candidates = when {
                phones.first().symbol in Phones.vowels -> stems(body)
                body.endsWith('i') -> listOf(body.dropLast(1) + "y", body)
                else -> listOf(body)
            }
            first(candidates) { join(it, phones) }?.let { return it }
        }
        for ((spelling, plain, stressed) in prefixes) {
            if (!word.startsWith(spelling) || word.length - spelling.length <= 2) continue
            val found = stem(word.drop(spelling.length))
            if (found.isNullOrEmpty()) continue
            val primary = found.firstOrNull { it.symbol in Phones.vowels }?.stress == 1
            return join(if (primary) plain else stressed, found)
        }
        for ((old, replacement) in british) {
            if (old in word) stem(word.replaceFirst(old, replacement))?.let { return it }
        }
        if (depth == 0) {
            var bestScore = 0
            var best: Pair<Pronunciation, Pronunciation>? = null
            for (cut in 4 until word.length - 3) {
                val left = part(word.substring(0, cut))
                val right = part(word.substring(cut))
                if (!left.isNullOrEmpty() && !right.isNullOrEmpty()) {
                    val score = minOf(cut, word.length - cut)
                    if (score > bestScore) {
                        bestScore = score
                        best = left to right
                    }
                }
            }
            if (best != null) return compound(best.first, best.second)
        }
        return null
    }
}
