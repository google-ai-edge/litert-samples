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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test

class TranslationRulesTest {
  @Test
  fun picksEnglishPairsInBothDirections() {
    val otherLanguages = Language.entries.filter { it != Language.ENGLISH }
    assertEquals(8, otherLanguages.size)
    assertEquals(otherLanguages, TranslationPrompt.targetsFor(Language.ENGLISH))
    for (language in otherLanguages) {
      assertEquals(listOf(Language.ENGLISH), TranslationPrompt.targetsFor(language))
      assertTrue(
        TranslationPrompt.build("Example", Language.ENGLISH, language)
          .startsWith("Translate the following text into ${language.displayName}.")
      )
    }
    assertThrows(IllegalArgumentException::class.java) {
      TranslationPrompt.build("Example", Language.FRENCH, Language.GERMAN)
    }
  }

  @Test
  fun keepsTheWholeSourceText() {
    val text = "  First line\nSecond line \u00e9 \ud83c\udf0d\n"
    val prompt = TranslationPrompt.build(text, Language.ENGLISH, Language.FRENCH)
    assertEquals(
      "Translate the following text into French. " +
        "Note that you should only output the translated result without any additional explanation:\n\n$text",
      prompt,
    )
    val fromChinese = TranslationPrompt.build(text, Language.CHINESE, Language.ENGLISH)
    assertTrue(fromChinese.endsWith("\n\n$text"))
    assertTrue(fromChinese.substringBefore("\n\n").codePoints().anyMatch {
      Character.UnicodeScript.of(it) == Character.UnicodeScript.HAN
    })
    assertTrue(
      TranslationPrompt.build(text, Language.JAPANESE, Language.ENGLISH)
        .startsWith("Translate the following text into English.")
    )
  }

  @Test
  fun reservesTheOutputBudgetAndCountsUtf8Bytes() {
    assertEquals(4096, ContextBudget.CONTEXT_TOKENS)
    assertEquals(512, ContextBudget.OUTPUT_TOKENS)
    assertTrue(ContextBudget.fits("a".repeat(3_584)))
    assertFalse(ContextBudget.fits("a".repeat(3_585)))
    assertTrue(ContextBudget.fits("\u00e9".repeat(1_792)))
    assertFalse(ContextBudget.fits("\u00e9".repeat(1_793)))
    assertTrue(ContextBudget.fits("\ud83c\udf0d".repeat(896)))
    assertFalse(ContextBudget.fits("a\ud83c\udf0d".repeat(717)))
  }

  @Test
  fun acceptsTheThreeEnglishMeaningsAndArabicOrChineseNumerals() {
    // Minimal functional script and numeral probes. The round-trip fixtures are English.
    val han = "\u4e00"
    val minutes = "\u5206\u949f"
    val chineseThree = "\u4e09"
    val checks = mapOf(
      SelfTestCase.FLOATING to (result("${han} 3$minutes") to
        result("Once the dumplings float to the top, boil them for three more minutes.")),
      SelfTestCase.BOILING to (result(han) to
        result("Don\u2019t defrost them. Drop them into boiling water.")),
      SelfTestCase.QUESTION to (result("$chineseThree$minutes$han") to
        result("Will 3 minutes be sufficient for the pork dumplings?")),
    )
    for ((case, pair) in checks) {
      val actual = SelfTest.checks(case, pair.first, pair.second)
      assertTrue("$case $actual", actual.values.all { it })
    }
    assertTrue(SelfTestCase.entries.all { it.english.all { char -> char.code < 128 } })
  }

  @Test
  fun rejectsMissingScriptWrongDurationAndCapHits() {
    // A supplementary Han letter and a Latin letter are exactly half Han.
    val extensionB = "\ud840\udc00"
    val boiled = result("Do not thaw them. Put them in boiling water.")
    assertTrue(SelfTest.checks(SelfTestCase.BOILING, result(extensionB + "a"), boiled)
      .getValue("chinese_at_least_half_han"))
    assertFalse(SelfTest.checks(SelfTestCase.BOILING, result(extensionB + "ab"), boiled)
      .getValue("chinese_at_least_half_han"))
    assertFalse(SelfTest.checks(SelfTestCase.BOILING, result("123!"), boiled)
      .getValue("chinese_at_least_half_han"))

    val case = SelfTestCase.QUESTION
    val englishQuestion = "Are three minutes enough for pork dumplings?"
    val wrong = SelfTest.checks(case, Translation("13\u5206\u949f", 512), result(englishQuestion))
    assertFalse(wrong.getValue("chinese_below_cap"))
    assertFalse(wrong.getValue("chinese_three_minutes"))
    val valid = result("3\u5206\u949f")
    val wrongChinese = result("\u5341\u4e09\u5206\u949f")
    assertFalse(SelfTest.checks(case, wrongChinese, result(englishQuestion))
      .getValue("chinese_three_minutes"))
    val notEnglish = SelfTest.checks(case, valid, result(englishQuestion + extensionB))
    assertFalse(notEnglish.getValue("english_no_han"))
    val empty = SelfTest.checks(case, valid, Translation(" ", 0))
    assertFalse(empty.getValue("english_nonempty"))
    assertFalse(empty.getValue("english_below_cap"))
  }

  @Test
  fun rejectsWrongTimingThawingAndStatements() {
    val chinese = result("3\u5206\u949f")
    val floating = SelfTestCase.FLOATING
    assertFalse(SelfTest.checks(
      floating, chinese, result("Before the dumplings float, cook them for three more minutes."),
    ).getValue("cook_three_more_minutes_after_floating"))
    assertTrue(SelfTest.checks(
      floating, chinese, result("Boil the dumplings for an additional three minutes after they rise."),
    ).getValue("cook_three_more_minutes_after_floating"))
    assertFalse(SelfTest.checks(
      floating, chinese, result("When the dumplings float, do not cook them for another 3 minutes."),
    ).getValue("cook_three_more_minutes_after_floating"))

    val thawed = SelfTest.checks(
      SelfTestCase.BOILING, chinese, result("Thaw the dumplings, then put them in cold water."),
    )
    assertFalse(thawed.getValue("do_not_thaw"))
    assertFalse(thawed.getValue("put_in_boiling_water"))
    assertFalse(SelfTest.checks(
      SelfTestCase.QUESTION, chinese, result("Three minutes is enough for pork dumplings."),
    ).getValue("asks_if_enough"))
  }

  private fun result(text: String) = Translation(text, outputTokens = 12)
}
