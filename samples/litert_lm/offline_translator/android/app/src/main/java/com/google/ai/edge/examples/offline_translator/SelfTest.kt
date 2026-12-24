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

package com.google.ai.edge.examples.offline_translator

import java.text.Normalizer

internal data class Translation(val text: String, val outputTokens: Int)

internal enum class SelfTestCase(val english: String, val hasDuration: Boolean) {
  FLOATING("After the dumplings float up, cook for another 3 minutes", true),
  BOILING("Do not thaw it; simply put it into boiling water", false),
  QUESTION("Is 3 minutes enough for the pork dumplings?", true),
}

internal object SelfTest {
  // Chinese numerals and the simplified and traditional forms of "minute(s)".
  private const val CHINESE_DIGITS =
    "\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07\u4e24"
  private val threeChineseMinutes = Regex("(?<![0-9$CHINESE_DIGITS])(?:3|\u4e09)\\s*\u5206[\u949f\u9418]")
  private const val THREE_MINUTES = """\b(?:3|three)\s+minutes?\b"""
  private const val EXTRA_TIME =
    """\b(?:(?:another|an extra|a further|an additional)\s+(?:3|three)\s+minutes?|(?:3|three)\s+(?:more\s+minutes?|minutes?\s+(?:more|longer)))\b"""
  private const val FLOATING = """\b(?:after|once|when)\b.{0,48}\b(?:float\w*|rise\w*)\b"""
  private const val COOKING = """(?<!not )(?<!n't )(?<!stop )(?<!avoid )\b(?:cook\w*|boil\w*|simmer\w*)\b"""
  private val floatingTiming =
    englishRegex("""$FLOATING.{0,48}$COOKING.{0,32}$EXTRA_TIME|$COOKING.{0,32}$EXTRA_TIME.{0,48}$FLOATING""")

  fun checks(case: SelfTestCase, chinese: Translation, english: Translation): Map<String, Boolean> {
    val zh = normalize(chinese.text)
    val en = normalize(english.text)
    val (letters, han) = letterCounts(zh)
    val checks = linkedMapOf(
      "chinese_nonempty" to zh.isNotBlank(),
      "chinese_below_cap" to belowCap(chinese),
      "chinese_at_least_half_han" to (letters > 0 && han >= letters - han),
      "english_nonempty" to en.isNotBlank(),
      "english_below_cap" to belowCap(english),
      "english_no_han" to (letterCounts(en).second == 0),
    )
    if (case.hasDuration) checks["chinese_three_minutes"] = threeChineseMinutes.containsMatchIn(zh)
    when (case) {
      SelfTestCase.FLOATING -> {
        checks["dumplings"] = matches("""\bdumplings?\b""", en)
        checks["cook_three_more_minutes_after_floating"] = floatingTiming.containsMatchIn(en)
      }
      SelfTestCase.BOILING -> {
        checks["do_not_thaw"] =
          matches("""\b(?:not|don't|without|no need to)\b.{0,24}\b(?:thaw\w*|defrost\w*)\b""", en)
        checks["put_in_boiling_water"] =
          matches("""\b(?:put|place|drop|add|cook)\b.{0,48}\bboiling\s+water\b""", en)
      }
      SelfTestCase.QUESTION -> {
        checks["three_minutes"] = matches(THREE_MINUTES, en)
        checks["pork_dumplings"] = matches("""\bpork\s+dumplings?\b""", en)
        checks["asks_if_enough"] =
          matches("""\b(?:enough|sufficient)\b""", en) &&
            ("?" in en || matches("""^\s*(?:is|are|will|would|do|does)\b""", en))
      }
    }
    return checks
  }

  private fun belowCap(result: Translation) = result.outputTokens in 1 until ContextBudget.OUTPUT_TOKENS

  private fun normalize(text: String) =
    Normalizer.normalize(text, Normalizer.Form.NFKC).replace('\u2019', '\'')

  private fun letterCounts(text: String): Pair<Int, Int> {
    var letters = 0
    var han = 0
    text.codePoints().forEach { codePoint ->
      if (Character.isLetter(codePoint)) {
        letters++
        if (Character.UnicodeScript.of(codePoint) == Character.UnicodeScript.HAN) han++
      }
    }
    return letters to han
  }

  private fun englishRegex(pattern: String) =
    Regex(pattern, setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))

  private fun matches(pattern: String, text: String) = englishRegex(pattern).containsMatchIn(text)
}
