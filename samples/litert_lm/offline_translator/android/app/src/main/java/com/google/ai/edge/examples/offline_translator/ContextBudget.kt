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

internal object ContextBudget {
  const val CONTEXT_TOKENS = 4_096
  const val OUTPUT_TOKENS = 512

  /**
   * The pinned Hy-MT3 tokenizer uses byte-level BPE without expanding normalization or a
   * prefix space. Its BPE merges cannot increase the count, so each rendered UTF-8 byte
   * costs at most one token. The rendered text includes the bundle's template markers.
   */
  fun fits(renderedPrompt: String): Boolean =
    renderedPrompt.toByteArray(Charsets.UTF_8).size <= CONTEXT_TOKENS - OUTPUT_TOKENS
}
