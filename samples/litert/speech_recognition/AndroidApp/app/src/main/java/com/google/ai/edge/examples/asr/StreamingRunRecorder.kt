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

import java.io.File
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject

/**
 * Writes a run of the streaming model as JSON lines, for checking a run from a computer: a "run"
 * line, one "utt" line per utterance (token ids, their frames, chunk times, the text shown) and,
 * for the microphone, one "chunk" line per chunk with the times its text was shown.
 */
class StreamingRunRecorder(private val file: File) {
  private val lines = StringBuilder()
  private val startNanos = android.os.SystemClock.elapsedRealtimeNanos()

  fun header(fields: Map<String, Any?>) = add(objectOf(fields + ("kind" to "run")))

  /** One utterance; [updates] gives the text after each chunk when [withTexts] is set. */
  fun utterance(
    fields: Map<String, Any?>,
    utterance: StreamingUtterance,
    updates: List<StreamingUpdate>,
    withTexts: Boolean,
  ) {
    val chunks = utterance.chunks
    val body =
      fields +
        mapOf(
          "kind" to "utt",
          "samples" to utterance.numSamples,
          "audio_s" to utterance.numSamples / 16000.0,
          "chunks" to chunks.size,
          "n_tok" to utterance.tokens.size,
          "tok" to utterance.tokens.map { it.id },
          "frame" to utterance.tokens.map { it.frame },
          "sym" to utterance.tokens.map { it.symbol },
          "margin" to utterance.tokens.map { it.margin.toDouble() },
          "min_margin" to utterance.minMargin.toDouble(),
          "cap_hits" to utterance.capHits,
          "chunk_ms" to chunks.map { it.chunkMs },
          "mel_ms" to chunks.map { it.melMs },
          "pre_ms" to chunks.map { it.preMs },
          "conf_ms" to chunks.map { it.conformerMs },
          "dec_ms" to chunks.map { it.decodeMs },
          "chunk_ms_p50" to percentile(chunks.map { it.chunkMs }, 50.0),
          "chunk_ms_p90" to percentile(chunks.map { it.chunkMs }, 90.0),
          "text" to utterance.text,
        ) +
        if (withTexts) {
          mapOf(
            "texts" to updates.map { it.text },
            "audio_ms" to updates.map { it.audioMs },
            "ready_ms" to updates.map { (it.readyNanos - startNanos) / 1e6 },
          )
        } else {
          emptyMap()
        }
    add(objectOf(body))
  }

  /** A chunk of a microphone stream: its stage times, the audio so far and the text shown. */
  fun chunk(update: StreamingUpdate, shownNanos: Long) {
    val c = update.chunk
    add(
      objectOf(
        mapOf(
          "kind" to "chunk",
          "k" to c.index,
          "chunk_ms" to c.chunkMs,
          "mel_ms" to c.melMs,
          "pre_ms" to c.preMs,
          "conf_ms" to c.conformerMs,
          "dec_ms" to c.decodeMs,
          "new_tok" to c.tokens.map { it.id },
          "audio_ms" to update.audioMs,
          "ready_ms" to (update.readyNanos - startNanos) / 1e6,
          "shown_ms" to (shownNanos - startNanos) / 1e6,
          "text" to update.text,
        )
      )
    )
  }

  fun summary(fields: Map<String, Any?>) = add(objectOf(fields + ("kind" to "summary")))

  /** Writes the lines to a temporary file and renames it, so a reader never sees half a run. */
  fun save(): File {
    file.parentFile?.mkdirs()
    val part = File(file.path + ".part")
    part.writeText(lines.toString())
    if (!part.renameTo(file)) throw java.io.IOException("Could not write $file")
    return file
  }

  private fun add(json: JsonObject) {
    lines.append(json.toString()).append('\n')
  }

  companion object {
    /** The [p]-th percentile with linear interpolation between ranks (numpy's default). */
    fun percentile(values: List<Double>, p: Double): Double {
      if (values.isEmpty()) return Double.NaN
      val sorted = values.sorted()
      val rank = p / 100.0 * (sorted.size - 1)
      val low = rank.toInt()
      val high = minOf(low + 1, sorted.size - 1)
      return sorted[low] + (sorted[high] - sorted[low]) * (rank - low)
    }

    fun objectOf(fields: Map<String, Any?>): JsonObject = buildJsonObject {
      for ((key, value) in fields) {
        put(key, toJson(value))
      }
    }

    private fun toJson(value: Any?): kotlinx.serialization.json.JsonElement =
      when (value) {
        null -> kotlinx.serialization.json.JsonNull
        is String -> JsonPrimitive(value)
        is Number -> JsonPrimitive(value)
        is Boolean -> JsonPrimitive(value)
        is Map<*, *> -> objectOf(value.entries.associate { it.key.toString() to it.value })
        is Iterable<*> -> JsonArray(value.map { toJson(it) })
        else -> JsonPrimitive(value.toString())
      }
  }
}
