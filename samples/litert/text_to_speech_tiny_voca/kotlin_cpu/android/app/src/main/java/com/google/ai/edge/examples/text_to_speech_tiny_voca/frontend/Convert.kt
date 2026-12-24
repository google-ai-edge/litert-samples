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
// Kotlin port of dizione src/dizione/convert.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

internal object Convert {
    private val consonants = "B:b CH:tʃ D:d DH:ð F:f G:ɡ HH:h JH:dʒ K:k L:l M:m N:n NG:ŋ P:p R:ɹ S:s SH:ʃ T:t TH:θ V:v W:w Y:j Z:z ZH:ʒ"
        .split(' ').associate { it.substringBefore(':') to it.substringAfter(':') }
    private val fullVowels = "AA:ɑː AE:æ AH:ʌ AO:ɔː AW:aʊ AY:aɪ EH:ɛ ER:ɜː EY:eɪ IH:ɪ IY:iː OW:oʊ OY:ɔɪ UH:ʊ UW:uː"
        .split(' ').associate { it.substringBefore(':') to it.substringAfter(':') }
    private val sibilants = setOf("S", "Z", "SH", "ZH", "CH", "JH")
    private val vowelLetters = "aeiouy"
    private val forceSpellings = "forc ford sword worn torn sworn borne shorn pork divorc".split(' ')
    private val prefixes = setOf("dis", "mis", "un", "in", "re", "non", "over", "pre")
    private val weakPrefixes = arrayOf("be", "de", "re", "pre")
    private val ireEndings = setOf("ing", "ings", "ingly", "able", "y", "er", "ers", "est")
    private val stressDigits = setOf('0', '1', '2')

    fun isArpabet(symbols: List<String>): Boolean = symbols.isNotEmpty() && symbols.all {
        it in consonants || (it.lastOrNull() in stressDigits && it.dropLast(1) in fullVowels)
    }

    private class Word(val word: String, symbols: List<String>, alignment: List<String>?) {
        val bases = symbols.map(::arpaBase)
        val stress = symbols.map { it.last().digitToIntOrNull() ?: 0 }
        val aligned = alignment != null
        val runs = alignment ?: List(symbols.size) { "" }
        val count = symbols.size
        private val starts = runs.runningFold(0) { offset, run -> offset + run.length }

        init {
            require(bases.all { it in consonants || it in fullVowels }) { "Invalid ARPABET pronunciation" }
        }

        fun base(index: Int) = bases.getOrNull(index)
        fun vowel(index: Int) = base(index) in fullVowels
        fun unstressed(index: Int) = vowel(index) && stress[index] == 0
        fun letters(index: Int) = runs[index].filter { it in vowelLetters }
        fun before(index: Int) = if (aligned) word.substring(0, starts[index]) else ""
        fun after(index: Int) = if (aligned) word.substring(starts[index + 1]) else ""
        fun ends(index: Int, vararg symbols: String) = bases.subList(index + 1, count) == symbols.asList()
        fun firstVowel(index: Int) = (0 until index).none(::vowel)
        fun nextVowelStress(index: Int) = (index + 1 until count).firstOrNull(::vowel)?.let(stress::get) ?: 0
        fun weakPrefix(index: Int) = aligned && firstVowel(index) && letters(index) == "e" &&
            word.startsAny(*weakPrefixes) && before(index) in setOf("b", "d", "r", "pr")
    }

    private fun northOrForce(word: Word, i: Int, beforeVowel: Boolean): String {
        if (!word.aligned) return "ɔː"
        val spelled = word.letters(i)
        if (spelled in setOf("oa", "oo", "ou")) return "oː"
        if (spelled != "o") return "ɔː"
        val run = word.runs[i]
        val rest = (run.substring(run.indexOf('o') + 1) + word.after(i)).drop(1)
        if (!beforeVowel) {
            if (rest.startsWith('e')) return "oː"
            if (word.before(i).endsWith('p') && rest.startsWith('t')) return "oː"
            return if (forceSpellings.any { it in word.word }) "oː" else "ɔː"
        }
        if (rest.startsWith('r')) return "ɔː"
        return if (rest in setOf("y", "ies", "ied", "a", "as", "ah", "er", "ers") ||
            rest.startsAny("ia", "io", "iu", "ing", "age")) "oː" else "ɔː"
    }

    private fun weakI(w: Word, i: Int): String {
        val next = w.base(i + 1)
        val next2 = w.base(i + 2)
        if (next == "F" && next2 == "AH" && w.base(i + 3) == "L") return "i"
        if ((next == "T" && next2 == "IY") || (next == "B" && next2 in setOf("AH", "L")) ||
            (next == "F" && next2 == "AY")) return "ᵻ"
        if (next == "T" && w.ends(i, "T") && w.base(i - 1) in setOf("R", "ER") && w.word.endsWith("ite")) return "ᵻ"
        return "ɪ"
    }

    private fun weakE(w: Word, i: Int): String {
        val next = w.base(i + 1)
        val previous = w.base(i - 1)
        return when {
            next == "T" && (w.ends(i, "T") || w.ends(i, "T", "S")) ->
                when (previous) { "L" -> "ə"; "R" -> "ᵻ"; else -> "ɪ" }
            next == "S" && (w.ends(i, "S", "T") || w.ends(i, "S", "T", "L", "IY")) -> "ɪ"
            next == "JH" -> "ɪ"
            next == "K" && w.base(i + 2) == "T" -> "ɛ"
            next == "D" && w.ends(i, "D") -> "ɪ"
            else -> "ə"
        }
    }

    private fun inflection(w: Word, i: Int): Boolean {
        if (i + 1 >= w.count || (w.aligned && 'e' !in w.runs[i] + w.runs[i + 1])) return false
        val next = w.base(i + 1)
        val previous = w.base(i - 1)
        return (next == "D" && previous in setOf("T", "D") && (w.ends(i, "D") || w.ends(i, "D", "L", "IY"))) ||
            (next == "Z" && previous in sibilants && w.ends(i, "Z"))
    }

    private fun firstSyllable(w: Word, i: Int): String? {
        if (!w.aligned || !w.firstVowel(i) || w.nextVowelStress(i) == 0) return null
        val word = w.word
        if (i == 0 && word.startsWith('e')) {
            if (word.startsWith("ex")) return "ɛ"
            if (word.length > 2 && word[1] in "nms" && word[2] !in vowelLetters && word[2] != word[1]) return "ɛ"
            return "ɪ"
        }
        if (w.weakPrefix(i)) {
            if (word.startsWith("pre") || (word.startsWith("be") && word.getOrNull(2) in setOf('c', 'g'))) return "ɪ"
            return "ᵻ"
        }
        if (w.letters(i) == "i" && word.startsWith("di") && word.length > 3 &&
            word[2] !in vowelLetters && word[2] != 's' && word[3] in vowelLetters) return "ᵻ"
        return null
    }

    private fun reduced(w: Word, i: Int): String {
        val name = w.bases[i]
        val spelled = w.letters(i)
        val next = w.base(i + 1)
        val previous = w.base(i - 1)
        if (name == "IH" && next == "NG") return "ɪ"
        if (inflection(w, i)) return "ᵻ"
        if (name == "AH") {
            if (previous == "Y" && 'u' in w.runs[i - 1] + w.runs[i]) return "ʊ"
            if (i == 0 && w.word.startsWith('a')) return "ɐ"
            if (i == 0 && next == "N" && w.word.startsWith("un")) return "ʌ"
            if (spelled == "a" && w.before(i) in prefixes && w.runs[i].startsWith('a')) return "ɐ"
        }
        firstSyllable(w, i)?.let { return it }
        if (spelled == "e" && next in setOf("K", "G") && w.runs[i + 1].startsWith('x') && w.nextVowelStress(i) != 0) return "ɛ"
        if (spelled in setOf("i", "ai", "ui", "y")) return weakI(w, i)
        if (spelled == "e") return weakE(w, i)
        if (spelled == "a") {
            if (next == "JH" || (next == "N" && w.base(i + 2) == "JH")) return "ɪ"
            if (next == "S" && w.ends(i, "S") && w.word.endsWith("ace")) return "ɪ"
            if (name == "IH" && !(next == "T" && w.ends(i, "T"))) return "ɪ"
            return "ə"
        }
        if (name == "AH" && next == "M" && w.ends(i, "M") && w.word.endsWith("ome")) return "ʌ"
        return if (name == "IH" && spelled !in setOf("o", "u", "ou")) "ɪ" else "ə"
    }

    private fun unstressedIy(w: Word, i: Int): Phone {
        val next = w.base(i + 1)
        if (next == null || w.ends(i, "Z") || w.ends(i, "D")) return Phone("i")
        if (w.vowel(i + 1)) return Phone(if (next == "IH" && w.base(i + 2) == "NG") "i" else "ɪ")
        if (w.weakPrefix(i)) return if (w.nextVowelStress(i) == 1) Phone("ᵻ") else Phone("iː", 2)
        return Phone("ɪ")
    }

    fun convert(word: String, symbols: List<String>, alignment: List<String>? = null): Pronunciation {
        val w = Word(word, symbols, alignment)
        val out = ArrayList<Phone>()
        fun emit(symbol: String, stress: Int = 0) { out.add(Phone(symbol, stress)) }
        var i = 0
        while (i < w.count) {
            val name = w.bases[i]
            val stress = w.stress[i]
            val next = w.base(i + 1)
            if (name !in fullVowels) {
                if (name == "Y" && next == "AH" && w.unstressed(i + 1) && w.base(i - 1) in setOf("N", "L") &&
                    w.base(i + 2) != "L" && (!w.aligned || 'i' in w.runs[i] + w.runs[i + 1])) {
                    emit("iə")
                    i += 2
                } else {
                    emit(consonants.getValue(name))
                    i++
                }
                continue
            }
            val beforeVowel = w.vowel(i + 2)
            when {
                name == "ER" -> {
                    emit(if (stress != 0) "ɜː" else "ɚ", stress)
                    if (next == "R") i++
                    if (w.vowel(i + 1)) emit("ɹ")
                }
                next == "R" && name == "AW" -> {
                    emit("aʊ", stress)
                    emit("ɚ")
                    if (beforeVowel) emit("ɹ")
                    i++
                }
                next == "R" && name in setOf("AA", "AO", "IH", "IY", "EH", "UH", "UW", "AY") -> {
                    val (quality, single) = when (name) {
                        "AA" -> "ɑː" to "ɑːɹ"
                        "AO" -> northOrForce(w, i, beforeVowel).let { it to (it + "ɹ") }
                        "IH", "IY" -> (if (stress != 0 && w.letters(i) in setOf("e", "eo")) "iə" else "ɪ") to "ɪɹ"
                        "EH" -> {
                            val doubled = (w.runs[i + 1] + w.after(i + 1)).startsWith("rr") ||
                                (w.runs[i].endsWith('r') && w.runs[i + 1].startsWith('r'))
                            (if (w.letters(i) == "a" && doubled) "æ" else "ɛ") to "ɛɹ"
                        }
                        "UH", "UW" -> "ʊɹ" to "ʊɹ"
                        else -> (if (!w.aligned || w.after(i + 1) in ireEndings) "aɪɚ" else "aɪ") to "aɪɚ"
                    }
                    if (beforeVowel) {
                        emit(quality, stress)
                        emit("ɹ")
                    } else emit(single, stress)
                    i++
                }
                name == "AY" && next == "ER" && w.unstressed(i + 1) -> {
                    if (w.runs[i + 1] == "er" && w.runs[i] != "i") emit("aɪ", stress)
                    else {
                        emit("aɪɚ", stress)
                        i++
                        if (w.vowel(i + 1)) emit("ɹ")
                    }
                }
                name == "AY" && next == "AH" && w.unstressed(i + 1) -> {
                    emit("aɪə", stress)
                    i++
                }
                name == "IY" && next == "AH" && w.unstressed(i + 1) && !w.weakPrefix(i) -> {
                    val after = w.base(i + 2)
                    if (stress != 1 && (after in setOf("L", "D", "T") || (after == "N" && w.base(i + 3) == "S"))) emit("ɪ")
                    else {
                        emit("iə", stress)
                        i++
                    }
                }
                stress == 0 && name == "AH" && next == "N" && w.base(i - 1) == "T" && w.base(i + 2) != "T" &&
                    out.size >= 2 && out.last().symbol == "t" && out[out.lastIndex - 1].symbol in Phones.vowels &&
                    out[out.lastIndex - 1].stress != 0 -> {
                    out[out.lastIndex] = out.last().copy(symbol = "ʔ")
                    emit("n̩")
                    i++
                }
                stress == 0 && name == "AH" && next == "W" && w.base(i + 2) == "AH" && w.unstressed(i + 2) &&
                    'u' in w.runs[i] + w.runs[i + 1] -> {
                    emit("uː")
                    i++
                }
                stress == 0 && name == "AH" && next == "L" && i > 0 && !(w.vowel(i + 2) && w.stress[i + 2] != 0) -> {
                    when {
                        w.letters(i) == "i" && w.vowel(i + 2) -> emit("ɪ")
                        w.base(i - 1) == "Y" && 'u' in w.runs[i - 1] + w.runs[i] -> emit("ʊ")
                        else -> { emit("əl"); i++ }
                    }
                }
                stress == 0 && name in setOf("AH", "IH") -> emit(reduced(w, i))
                name == "IY" && (stress == 0 || (stress == 2 && next == null)) -> out.add(unstressedIy(w, i))
                stress == 0 && name == "AE" && i == 0 && w.word.startsAny("ad", "acc") && next in setOf("D", "K") -> emit("ɐ")
                name in setOf("AA", "AO") && w.letters(i) == "a" && w.before(i).endsAny("w", "qu") && next == "N" -> emit("ɔ", stress)
                name == "AO" && w.letters(i) == "o" -> emit("ɔ", stress)
                else -> emit(fullVowels.getValue(name), stress)
            }
            i++
        }
        flap(out)
        for (index in 0 until out.lastIndex) {
            if (out[index].symbol == "n" && out[index + 1].symbol in setOf("k", "ɡ")) out[index] = Phone("ŋ")
        }
        settle(out)
        return out
    }

    private fun flap(out: MutableList<Phone>) {
        for (index in 1 until out.lastIndex) {
            if (out[index].symbol != "t") continue
            val before = out[index - 1].symbol
            val (after, stress) = out[index + 1]
            if ((before !in Phones.vowels && before != "ɹ") || before in setOf("n̩", "əl") ||
                after !in Phones.vowels || after == "n̩") continue
            val finalO = after == "oʊ" &&
                (index + 2 == out.size || (index + 3 == out.size && out[index + 2].symbol == "z"))
            if (stress != 0 && !finalO) continue
            if (after in setOf("ə", "ɚ") && out.getOrNull(index + 2)?.symbol == "n") continue
            out[index] = out[index].copy(symbol = "ɾ")
        }
    }

    fun settleStress(phones: Pronunciation): Pronunciation = phones.toMutableList().also(::settle)

    private fun settle(out: MutableList<Phone>) {
        val vowels = out.indices.filter { out[it].symbol in Phones.vowels }
        val primaries = vowels.filter { out[it].stress == 1 }
        for (index in primaries.dropLast(1)) out[index] = out[index].copy(stress = 2)
        for ((position, index) in vowels.withIndex()) {
            if (out[index].stress != 2) continue
            if (vowels.getOrNull(position - 1)?.let { out[it].stress } == 1 ||
                vowels.getOrNull(position + 1)?.let { out[it].stress } == 1) {
                out[index] = out[index].copy(stress = 0)
            }
        }
    }
}
