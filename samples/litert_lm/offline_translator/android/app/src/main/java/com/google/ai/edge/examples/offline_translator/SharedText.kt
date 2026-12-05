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

/** Cleans up text that other apps hand to the translator through ACTION_SEND. */
object SharedText {
  private val LINK = Regex("^https?://\\S+$")

  /**
   * Browsers such as Chrome append the page link to a shared selection, as a last line after the
   * quoted sentence. Translating that line produces a garbled link, so it is dropped.
   *
   * The last non-blank line is removed only when it is a single http(s) URL without spaces. Only
   * then is one pair of double quotes (" " or “ ”) around the remaining text removed too. Any other
   * text is returned unchanged, and so is a share that would be empty once the link is removed (a
   * link on its own).
   */
  fun withoutTrailingLink(text: String): String {
    val body = text.trimEnd()
    val cut = body.lastIndexOf('\n')
    if (cut < 0 || !LINK.matches(body.substring(cut + 1).trim())) return text
    val rest = body.substring(0, cut).trim()
    if (rest.isEmpty()) return text
    return unquoted(rest)
  }

  private fun unquoted(s: String): String {
    val pairs = listOf('"' to '"', '“' to '”')
    for ((open, close) in pairs) {
      if (s.length >= 2 && s.first() == open && s.last() == close) {
        val inner = s.substring(1, s.length - 1)
        // Quotes inside mean the text is not one quoted passage; leave it as it is.
        if (open !in inner && close !in inner) return inner.trim().ifEmpty { s }
      }
    }
    return s
  }
}
