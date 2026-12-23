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

import android.media.AudioRecord

/**
 * Reads the microphone in pieces of [pieceSamples] 16-bit samples (320 ms at 16 kHz: one chunk of
 * the streaming model) and hands each piece on as floats in [-1, 1], without overlap and without
 * silence gating: a streaming model needs every sample once, in order.
 */
class StreamingMicrophone(
  private val samplingRate: Int = NemotronStreamingRecognizer.SAMPLING_RATE,
  private val pieceSamples: Int = NemotronStreaming.PIECE_SAMPLES,
  /** The recorder's own buffer: 2 s, so a slow chunk does not lose audio. */
  private val bufferSeconds: Int = 2,
  private val openReader: (bufferBytes: Int) -> AudioReader = { bytes ->
    AudioRecordReader(samplingRate, bytes)
  },
) {
  /**
   * Calls [onPiece] with each piece read until [keepGoing] returns false or the recorder stops;
   * then hands on the samples of the last, shorter piece. Each piece is a new array.
   */
  fun read(keepGoing: () -> Boolean, onPiece: (FloatArray) -> Unit) {
    openReader(samplingRate * bufferSeconds * BYTES_PER_SAMPLE).use { reader ->
      val raw = ShortArray(pieceSamples)
      var filled = 0
      while (keepGoing()) {
        val n = reader.read(raw, filled, pieceSamples - filled)
        val ended =
          n == 0 || n == AudioRecord.ERROR_DEAD_OBJECT || n == AudioRecord.ERROR_INVALID_OPERATION
        if (ended) {
          break // The recorder stopped or was taken away.
        }
        if (n < 0) continue // A transient error: read again.
        filled += n
        if (filled == pieceSamples) {
          onPiece(FloatArray(pieceSamples) { raw[it] / MAX_16BIT })
          filled = 0
        }
      }
      if (filled > 0) {
        onPiece(FloatArray(filled) { raw[it] / MAX_16BIT })
      }
    }
  }

  private companion object {
    const val BYTES_PER_SAMPLE = 2
    const val MAX_16BIT = 32768.0f
  }
}
