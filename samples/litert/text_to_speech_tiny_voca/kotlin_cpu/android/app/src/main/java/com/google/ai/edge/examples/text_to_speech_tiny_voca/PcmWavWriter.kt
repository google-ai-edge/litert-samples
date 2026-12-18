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

package com.google.ai.edge.examples.text_to_speech_tiny_voca

import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.round

/** Writes a mono little-endian PCM16 WAV without closing the caller's stream. */
internal object PcmWavWriter {
  private const val HEADER_BYTES = 44
  private const val BYTES_PER_SAMPLE = Short.SIZE_BYTES
  private const val PCM_SCALE = 32768.0

  fun write(output: OutputStream, pcm: FloatArray) {
    val dataBytes = pcm.size.toLong() * BYTES_PER_SAMPLE
    require(dataBytes <= 0xffff_ffffL - (HEADER_BYTES - 8)) { "Audio is too long for a WAV file." }

    val header = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    header.put("RIFF".toByteArray(Charsets.US_ASCII)).putInt((dataBytes + HEADER_BYTES - 8).toInt())
    header.put("WAVEfmt ".toByteArray(Charsets.US_ASCII)).putInt(16)
    header.putShort(1).putShort(1) // Integer PCM, one channel.
    header.putInt(SAMPLE_RATE).putInt(SAMPLE_RATE * BYTES_PER_SAMPLE)
    header.putShort(BYTES_PER_SAMPLE.toShort()).putShort((8 * BYTES_PER_SAMPLE).toShort())
    header.put("data".toByteArray(Charsets.US_ASCII)).putInt(dataBytes.toInt())
    output.write(header.array())

    val block = ByteBuffer.allocate(8192).order(ByteOrder.LITTLE_ENDIAN)
    for (sample in pcm) {
      val value = round(sample * PCM_SCALE).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
      block.putShort(value.toShort())
      if (!block.hasRemaining()) {
        output.write(block.array())
        block.clear()
      }
    }
    if (block.position() > 0) output.write(block.array(), 0, block.position())
  }
}
