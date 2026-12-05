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
import org.junit.Test

class SharedTextTest {
  @Test
  fun chromeShareKeepsOnlyTheQuotedSentence() {
    val shared =
      "\"Der letzte Zug fährt um neun Uhr dreißig ab.\"\n" +
        " http://localhost:8765/p.html#:~:text=Der%20letzte%20Zug%20f%C3%A4hrt%20um%20neun%20Uhr%20drei%C3%9Fig%20ab."
    assertEquals("Der letzte Zug fährt um neun Uhr dreißig ab.", SharedText.withoutTrailingLink(shared))
  }

  @Test
  fun curlyQuotesAreRemovedWithTheLink() {
    val shared = "“Le train part à neuf heures.”\nhttps://example.com/a?b=1"
    assertEquals("Le train part à neuf heures.", SharedText.withoutTrailingLink(shared))
  }

  @Test
  fun linkWithoutQuotesLeavesTheSentenceAlone() {
    val shared = "The train leaves at nine.\nhttps://example.com/a"
    assertEquals("The train leaves at nine.", SharedText.withoutTrailingLink(shared))
  }

  @Test
  fun textWithoutLinkIsUnchanged() {
    val shared = "\"The train leaves at nine.\""
    assertEquals(shared, SharedText.withoutTrailingLink(shared))
    val twoLines = "First line.\nSecond line."
    assertEquals(twoLines, SharedText.withoutTrailingLink(twoLines))
  }

  @Test
  fun linkInTheMiddleIsUnchanged() {
    val shared = "See https://example.com/a for details.\nThanks."
    assertEquals(shared, SharedText.withoutTrailingLink(shared))
    val lineBeforeText = "https://example.com/a\nThe train leaves at nine."
    assertEquals(lineBeforeText, SharedText.withoutTrailingLink(lineBeforeText))
  }

  @Test
  fun lastLineWithWordsAroundTheLinkIsUnchanged() {
    val shared = "The train leaves at nine.\nSource: https://example.com/a"
    assertEquals(shared, SharedText.withoutTrailingLink(shared))
  }

  @Test
  fun linkAloneIsUnchanged() {
    val shared = "https://example.com/a"
    assertEquals(shared, SharedText.withoutTrailingLink(shared))
    val withBlankLines = "\n\nhttps://example.com/a\n"
    assertEquals(withBlankLines, SharedText.withoutTrailingLink(withBlankLines))
  }

  @Test
  fun quotesInsideTheTextAreNotStripped() {
    val shared = "\"One.\" and \"two.\"\nhttps://example.com/a"
    assertEquals("\"One.\" and \"two.\"", SharedText.withoutTrailingLink(shared))
  }
}
