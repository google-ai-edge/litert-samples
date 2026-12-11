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
// Kotlin port of dizione src/dizione/engine.py and src/dizione/__init__.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import java.io.InputStream
import java.util.LinkedHashMap

internal class Phonemizer(
    open: (String) -> InputStream,
    tables: Tables,
) {
    private val lexicon = open("lexicon.tsv").bufferedReader(Charsets.UTF_8).useLines { lines ->
        val result = HashMap<String, String>()
        for (line in lines) {
            if (line.isEmpty()) continue
            val tab = line.indexOf('\t')
            require(tab > 0) { "Expected a word and a tab in lexicon.tsv" }
            result[line.substring(0, tab)] = line.substring(tab + 1)
        }
        result
    }
    private val aligner = Aligner(json(open, "align.json"))
    private val model = GraphemeModel(json(open, "g2p.json"), open("g2p.npz"))
    private val homographs = Homographs(json(open, "homographs.json"), tables)
    private val functions = tables.forms("function_words.txt")
    private val phrases = tables.forms("phrases.txt")
    private val phraseLength = phrases.keys.maxOfOrNull { it.words().size } ?: 1
    private val exceptionRows = tables.rows("exceptions.txt")
    private val exceptions = exceptionRows.filter { it[0].words().size == 1 }
        .associate { it[0].lowercase() to Tables.Entry.parse(it[1]) }
    private val names = exceptionRows.filter { it[0].words().size > 1 }.associate { fields ->
        val key = fields[0].lowercase().words()
        val values = fields[1].split('|').map(Tables.Entry::parse)
        require(key.size == values.size) { "Expected one pronunciation per word in ${fields[0]}" }
        key.joinToString(" ") to values
    }
    private val nameStarts = names.keys.map { it.substringBefore(' ') }.toSet()
    private val nameLength = names.keys.maxOfOrNull { it.words().size } ?: 1
    private val letters = tables.mapping("letters.txt").mapValues { (_, value) -> Phones.parse(value) }
    private val normalizer = TextNormalizer(tables, ::isWord)

    private val cache = object : LinkedHashMap<String, Pronunciation>(256, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Pronunciation>?): Boolean = size > 8192
    }

    fun phonemize(text: String): PhonemeChunk {
        require(text.pyStrip().isNotEmpty()) { "Text must not be empty" }
        val tokens = normalizer.tokens(text)
        val written = tokens.map {
            when (it) {
                is Punctuation -> it.mark
                is WrittenWord -> it.raw.ifEmpty { it.text.ifEmpty { "x" } }
            }
        }
        val ids = arrayListOf(1)
        val stress = arrayListOf(0)
        var hasPhone = false
        fun append(symbol: String, level: Int = 0) {
            ids.add(Phones.ids.getValue(symbol))
            stress.add(level)
        }

        val words = ArrayList<WrittenWord>()
        val places = ArrayList<Int>()
        fun flush() {
            if (words.isEmpty()) return
            val units = units(words, places, written)
            Sentence.stressClause(units)
            Sentence.joinClause(units)
            for (pronunciation in Sentence.groups(units)) {
                if (ids.last() >= 17 || ids.last() == 4) append("<sp>")
                for (phone in pronunciation) {
                    if (phone.symbol in Phones.phoneSymbols) append(phone.symbol, phone.stress) else append("<unk>")
                    hasPhone = true
                }
            }
            words.clear()
            places.clear()
        }

        for ((index, token) in tokens.withIndex()) {
            when (token) {
                is Punctuation -> {
                    flush()
                    if (ids.last() != Phones.ids.getValue(token.mark)) append(token.mark)
                }
                is WrittenWord -> {
                    words.add(token)
                    places.add(index)
                }
            }
        }
        flush()
        if (!hasPhone) throw NothingToPronounce()
        append("<eos>")
        return PhonemeChunk(text, ids.toIntArray(), stress.toIntArray())
    }

    private fun isWord(word: String): Boolean = word in lexicon || word in functions || word in exceptions
    private fun known(word: String): Pronunciation? =
        exceptions[word]?.resolve(word, aligner) ?: lexicon[word]?.let(Phones::parse)

    private fun ordinary(word: String): Pronunciation? =
        if (word.length >= 3 && regularEndings.any { word + it in lexicon }) known(word) else null

    private fun spell(word: String): Pronunciation {
        val lower = word.lowercase()
        val possessive = lower.endsWith("'s")
        val spelling = if (possessive) lower.dropLast(2) else lower
        val names = spelling.mapNotNull { letters[it.toString()] }
        val out = names.flatMapIndexed { index, name ->
            if (index == names.lastIndex) name else name.map { if (it.stress != 0) it.copy(stress = 2) else it }
        }
        return if (possessive && out.isNotEmpty()) Morphology.plural(out) else out
    }

    private fun guess(word: String): Pronunciation {
        val spelling = model.spellable(word)
        val symbols = model.predict(spelling)
        for ((index, symbol) in symbols.withIndex()) {
            if (symbol == "R" && symbols.getOrNull(index - 1)?.lastOrNull() !in stressDigits &&
                symbols.getOrNull(index + 1)?.lastOrNull() !in stressDigits) symbols[index] = "ER0"
        }
        if (symbols.none { it.last() in stressDigits }) return spell(word)
        return Sentence.promote(Convert.convert(spelling, symbols, aligner.align(spelling, symbols)))
    }

    private fun fromParts(word: String): Pronunciation? {
        if (word.endsWith("'s") && word.length > 3) return fromParts(word.dropLast(2))?.let(Morphology::plural)
        if (leigh.containsMatchIn(word)) return word(leigh.replace(word, "ley"))
        for (tail in listOf("viruses", "virus")) {
            if (!word.endsWith(tail) || word.length - tail.length <= 2) continue
            val second = known(tail) ?: continue
            val first = word(word.dropLast(tail.length))
            return Sentence.promote(Convert.settleStress(Morphology.compound(first, second)))
        }
        return null
    }

    private fun word(word: String): Pronunciation = synchronized(cache) {
        cache[word]?.let { return@synchronized it }
        val phones = known(word) ?: Morphology.derive(word, ::known, ::ordinary)?.let(Convert::settleStress)
            ?: fromParts(word) ?: if (word.endsWith("'s") && word.length > 3) Morphology.plural(guess(word.dropLast(2)))
            else guess(word)
        cache[word] = phones
        phones
    }

    private fun units(words: List<WrittenWord>, places: List<Int>, written: List<String>): List<SpokenWord> {
        val out = ArrayList<SpokenWord>()
        var index = 0
        while (index < words.size) {
            val token = words[index]
            if (token.phones != null || token.spell) {
                out.add(SpokenWord(token.text, token.phones ?: spell(token.text), "p", attach = token.attach))
                index++
                continue
            }
            val nameSize = if (token.text in nameStarts) tableSpan(words, index, nameLength, names.keys) else 0
            if (nameSize > 0) {
                val spellings = words.subList(index, index + nameSize).map { it.text }
                val name = names.getValue(spellings.joinToString(" "))
                for ((position, entry) in name.withIndex()) {
                    val spelling = spellings[position]
                    out.add(SpokenWord(spelling, entry.resolve(spelling, aligner), "p", attach = token.attach && position == 0))
                }
                index += nameSize
                continue
            }
            val phraseSize = tableSpan(words, index, phraseLength, phrases.keys)
            if (phraseSize > 0) {
                val spellings = words.subList(index, index + phraseSize).map { it.text }
                val key = spellings.joinToString(" ")
                val form = phrases.getValue(key)
                if (form.phones.size == 1) {
                    out.add(SpokenWord(key, form.phones.single(), form.kind, form.final, token.attach))
                } else {
                    for ((position, phones) in form.phones.withIndex()) {
                        out.add(SpokenWord(spellings[position], phones, form.kind, attach = token.attach && position == 0))
                    }
                }
                index += phraseSize
                continue
            }
            val form = functions[token.text]
            val unit = when {
                homographs.covers(token.text) && token.text !in exceptions -> SpokenWord(
                    token.text, homographs.pronounce(token.text, written, places[index], token.attach), attach = token.attach
                )
                form != null -> SpokenWord(token.text, form.phones.single(), form.kind, form.final, token.attach)
                else -> SpokenWord(token.text, word(token.text), attach = token.attach)
            }
            out.add(unit)
            index++
        }
        return out
    }

    private fun tableSpan(words: List<WrittenWord>, at: Int, longest: Int, table: Set<String>): Int {
        for (size in minOf(longest, words.size - at) downTo 2) {
            val span = words.subList(at, at + size)
            if (span.drop(1).any { it.phones != null || it.spell || it.attach }) continue
            if (span.joinToString(" ") { it.text } in table) return size
        }
        return 0
    }

    companion object {
        private fun json(open: (String) -> InputStream, name: String) =
            open(name).bufferedReader(Charsets.UTF_8).use { Json.read(it).obj() }

        private val leigh = rx("""(?<=[a-z]{2})leigh(?=s?$)""")
        private val regularEndings = listOf("s", "es", "ed", "ing")
        private val stressDigits = setOf('0', '1', '2')
    }
}
