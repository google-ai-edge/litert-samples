/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.examples.asr

import com.google.ai.edge.litert.Accelerator
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class NemotronStreamingConfigTest {

  @Test
  fun parsePrompts_readsThePromptDictionary() {
    val json =
      """{"blank_token": "<blank>", "num_prompts": 128,
        |"prompt_dictionary": {"en-US": 0, "en-GB": 1, "auto": 101, "ja-JP": 10}}"""
        .trimMargin()
    val prompts = NemotronStreaming.parsePrompts(json)
    assertEquals(mapOf("auto" to 101, "en-GB" to 1, "en-US" to 0, "ja-JP" to 10), prompts)
    assertEquals(listOf("auto", "en-GB", "en-US", "ja-JP"), prompts.keys.toList())
  }

  @Test
  fun metadata_hasASizeForEveryFileOfEveryBackend() {
    val manager = ModelMetadataManager(File("src/main/assets/model_metadata.json").readText())
    val config = manager.getModelConfig("nemotron-3.5-asr-streaming-0.6b")
    assertEquals("litert-community/nemotron-3.5-asr-streaming-0.6b", config.streamingRepo)
    assertEquals(40, config.streamingRevision.length)
    for (backend in listOf(Accelerator.CPU, Accelerator.GPU, Accelerator.NPU)) {
      val names =
        NemotronStreamingRecognizer.filesFor(backend) +
          listOf("tokenizer.json", "processor_config.json")
      for (name in names) {
        assertTrue("$backend $name", (config.streamingFileBytes[name] ?: 0L) > 0L)
      }
    }
    assertEquals("nemotron-3.5-asr-streaming-0.6b/tokenizer.json", config.tokenizerPath)
  }

  @Test
  fun percentile_interpolatesBetweenRanks() {
    val values = (1..10).map { it.toDouble() }
    assertEquals(5.5, StreamingRunRecorder.percentile(values, 50.0), 1e-12)
    assertEquals(9.1, StreamingRunRecorder.percentile(values, 90.0), 1e-12)
    assertEquals(3.0, StreamingRunRecorder.percentile(listOf(3.0), 90.0), 0.0)
  }
}
