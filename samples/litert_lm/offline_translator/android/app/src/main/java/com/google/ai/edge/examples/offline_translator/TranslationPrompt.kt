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

internal enum class Language(val displayName: String) {
  ENGLISH("English"),
  CHINESE("Chinese"),
  JAPANESE("Japanese"),
  GERMAN("German"),
  FRENCH("French"),
  KOREAN("Korean"),
  HINDI("Hindi"),
  THAI("Thai"),
  ARABIC("Arabic"),
}

internal object TranslationPrompt {
  fun targetsFor(source: Language): List<Language> =
    if (source == Language.ENGLISH) Language.entries.filter { it != source }
    else listOf(Language.ENGLISH)

  fun build(text: String, source: Language, target: Language): String {
    require(target in targetsFor(source)) { "Unsupported language pair." }

    // The publisher's Chinese instruction for translating into English.
    val instruction =
      if (source == Language.CHINESE) {
        "\u5c06\u4ee5\u4e0b\u6587\u672c\u7ffb\u8bd1\u4e3a\u82f1\u8bed\uff0c" +
          "\u6ce8\u610f\u53ea\u9700\u8981\u8f93\u51fa\u7ffb\u8bd1\u540e\u7684" +
          "\u7ed3\u679c\uff0c\u4e0d\u8981\u989d\u5916\u89e3\u91ca\uff1a"
      } else {
        "Translate the following text into ${target.displayName}. " +
          "Note that you should only output the translated result without any additional explanation:"
      }
    return "$instruction\n\n$text"
  }
}
