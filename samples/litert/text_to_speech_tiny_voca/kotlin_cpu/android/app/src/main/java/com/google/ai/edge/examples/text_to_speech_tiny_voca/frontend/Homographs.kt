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
// Kotlin port of dizione src/dizione/homographs.py at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4. Apache-2.0.
package com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend

import kotlin.math.abs

internal class Homographs(data: Map<String, Any?>, tables: Tables) {
    private data class Sense(val id: String, val role: String, val phones: String)
    private data class Classifier(val bias: Double, val weights: Map<String, Double>) {
        fun evidence(features: List<String>): Double {
            var sum = 0.0
            var compensation = 0.0
            for (name in features) {
                val value = weights[name] ?: continue
                val next = sum + value
                compensation += if (abs(sum) >= abs(value)) (sum - next) + value else (value - next) + sum
                sum = next
            }
            return sum + compensation
        }
    }
    private data class Entry(val senses: List<Sense>, val binary: Classifier?, val classifiers: List<Classifier>)
    private data class Condition(val name: String, val words: Set<String>)
    private data class Rule(val sense: String, val conditions: List<Condition>)

    private fun classifier(bias: Any?, weights: Any?): Classifier =
        Classifier(bias.double(), weights.obj().mapValues { (_, value) -> value.double() })

    private val words = data.getValue("words").obj().mapValues { (_, value) ->
        val entry = value.obj()
        val senses = entry.getValue("senses").array().map { row ->
            val sense = row.obj()
            Sense(sense.getValue("id").string(), sense.getValue("role").string(), sense.getValue("phones").string())
        }
        val model = entry.getValue("model").obj()
        val bias = model.getValue("bias")
        val weights = model.getValue("weights")
        if (model.getValue("kind") == "noun-verb") Entry(senses, classifier(bias, weights), emptyList())
        else Entry(senses, null, bias.array().zip(weights.array(), ::classifier))
    }
    private val pooled = data.getValue("pooled").obj().let { classifier(it.getValue("bias"), it.getValue("weights")) }
    private val pluralBases = data["plural_bases"]?.array()?.map { it.string() }?.toSet().orEmpty()
    private val rules = tables.rows("homograph_rules.txt").groupBy({ it[0] }) { row ->
        require(row.size == 3) { "Invalid homograph rule" }
        require(words[row[0]]?.senses?.any { it.id == row[1] } == true) { "Unknown sense in homograph rule" }
        val conditions = row[2].split(';').map { clause ->
            val trimmed = clause.pyStrip()
            val name = trimmed.substringBefore(':')
            val allowed = trimmed.substringAfter(':', "").words().toSet()
            require(name in setOf("aux", "before", "next", "near", "first", "joined") &&
                (name == "first") == allowed.isEmpty()) { "Invalid homograph rule condition: $trimmed" }
            Condition(name, allowed)
        }
        Rule(row[1], conditions)
    }

    fun covers(word: String): Boolean = word in words || (word.endsWith('s') && word.dropLast(1) in pluralBases)

    fun pronounce(word: String, tokens: List<String>, index: Int, joined: Boolean): Pronunciation {
        val inflected = word !in words
        val entry = words.getValue(if (inflected) word.dropLast(1) else word)
        val sense = if (inflected && entry.senses.firstOrNull { it.role == "n" }?.id == "adj") {
            entry.senses.first { it.role == "v" }
        } else choose(if (inflected) word.dropLast(1) else word, entry, tokens, index, joined)
        val phones = Phones.parse(sense.phones)
        return if (inflected) Morphology.plural(phones) else phones
    }

    private fun choose(word: String, entry: Entry, tokens: List<String>, index: Int, joined: Boolean): Sense {
        var start = index
        while (start > 0 && tokens[start - 1] !in sentenceEnd) start--
        var end = index
        while (end < tokens.size && tokens[end] !in sentenceEnd) end++
        val sentence = tokens.subList(start, minOf(end + 1, tokens.size))
        val position = index - start
        for (rule in rules[word].orEmpty()) {
            if (rule.conditions.all { holds(it, sentence, position, joined) }) {
                return entry.senses.first { it.id == rule.sense }
            }
        }
        val names = features(sentence, position)
        val scores = if (entry.binary != null) {
            val shared = names.filter { it.startsWith('t') || it == "first" || it == "cap" }
            var verb = pooled.bias + pooled.evidence(shared)
            verb += entry.binary.bias + entry.binary.evidence(names)
            entry.senses.map { if (it.role == "v") verb else -verb }
        } else entry.classifiers.map { it.bias + it.evidence(names) }
        return entry.senses[scores.indices.maxBy { scores[it] }]
    }

    private fun holds(condition: Condition, tokens: List<String>, index: Int, joined: Boolean): Boolean {
        val (name, words) = condition
        return when (name) {
            "first" -> index == 0
            "joined" -> joined && index > 0 && tokens[index - 1].lowercase() in words
            "aux" -> left(tokens, index, skipForAux) in words
            "before" -> left(tokens, index, skipForBefore) in words
            "next" -> tokens.getOrElse(index + 1) { "</s>" }.lowercase() in words
            else -> window(tokens, index).any { it.lowercase() in words }
        }
    }

    private fun left(tokens: List<String>, index: Int, skip: Set<String>): String {
        for (position in index - 1 downTo maxOf(index - 5, 0)) {
            val token = tokens[position]
            if (tag(token) in skip) continue
            val lower = token.lowercase()
            return when {
                lower.endsWith("'ll") -> "will"
                lower.endsWith("'ve") -> "have"
                else -> lower
            }
        }
        return "<s>"
    }

    private fun window(tokens: List<String>, index: Int): List<String> =
        tokens.subList(maxOf(0, index - 6), minOf(tokens.size, index + 7))

    private fun features(tokens: List<String>, index: Int): List<String> {
        fun at(offset: Int): String = tokens.getOrElse(index + offset) { if (offset < 0) "<s>" else "</s>" }
        val p2 = at(-2)
        val p1 = at(-1)
        val n1 = at(1)
        val n2 = at(2)
        val tp2 = tag(p2)
        val tp1 = tag(p1)
        val tn1 = tag(n1)
        val tn2 = tag(n2)
        return buildList {
            addAll(listOf("tp1=$tp1", "tp2=$tp2", "tn1=$tn1", "tn2=$tn2",
                "tp2p1=$tp2+$tp1", "tp1n1=$tp1+$tn1", "tn1n2=$tn1+$tn2"))
            if (index == 0) add("first")
            else if (tokens[index].nextAfter(0).upper()) add("cap")
            add("p1=" + p1.lowercase())
            add("p2=" + p2.lowercase())
            add("n1=" + n1.lowercase())
            add("n2=" + n2.lowercase())
            val target = tokens[index].lowercase()
            val nearby = window(tokens, index).filter { it.nextAfter(0).alpha() }.map { it.lowercase() }.toSortedSet()
            nearby.remove(target)
            for (word in nearby) add("w=$word")
        }
    }

    private fun tag(token: String): String {
        if (token == "<s>" || token == "</s>") return token
        val first = token.nextAfter(0)
        if (!first.alpha()) return if (first.decimal()) "NUM" else "PUNCT"
        val lower = token.lowercase()
        tags[lower]?.let { return it }
        for ((ending, name) in ends) {
            if (lower.endsWith(ending) && lower.length > ending.length + 1) return name
        }
        if (lower.endsWith('s') && !lower.endsWith("ss") && lower.length > 3) return "S"
        return if (first.upper()) "CAP" else "W"
    }

    companion object {
        private val sentenceEnd = setOf(".", "?", "!")
        private val skipForBefore = setOf("ADV", "NEG", "LY")
        private val skipForAux = skipForBefore + setOf("SUBJ", "OBJ", "DET", "POSS")
        private val ends = listOf("'s" to "POS", "ly" to "LY", "ing" to "ING", "ed" to "ED")
        private val tags = listOf(
            "TO" to "to",
            "DET" to "the a an this that these those every each no some any another such what which whose",
            "POSS" to "my your his her its our their",
            "SUBJ" to "i you he she it we they who",
            "OBJ" to "me him us them",
            "MODAL" to "will would shall should can could may might must 'll 'd won't can't cannot couldn't shouldn't wouldn't let's please",
            "DO" to "do does did don't doesn't didn't",
            "BE" to "am is are was were be been being isn't aren't wasn't weren't i'm you're we're they're he's she's it's that's there's",
            "HAVE" to "have has had having haven't hasn't hadn't i've you've we've they've",
            "NEG" to "not never",
            "PREP" to ("of in on at by for from with into onto over under about after before between through during without within " +
                "against among around across behind beside near upon toward towards as than like"),
            "CONJ" to "and or but nor so yet if because although though while when where unless until since whether",
            "ADV" to ("very too quite rather more most less least also just only even still always often sometimes usually again " +
                "now then here there soon already almost"),
        ).flatMap { (tag, words) -> words.words().map { it to tag } }.toMap()
    }
}
