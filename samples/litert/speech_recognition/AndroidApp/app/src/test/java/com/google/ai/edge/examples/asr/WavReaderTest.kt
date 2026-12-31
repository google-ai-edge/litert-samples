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

import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class WavReaderTest {

  /** A WAV file with one fmt chunk ([format], [channels], [rate], [bits]) and the [data] bytes. */
  private fun wav(
    format: Int,
    channels: Int,
    rate: Int,
    bits: Int,
    data: ByteArray,
    extensible: Boolean = false,
  ): ByteArray {
    val fmtSize = if (extensible) 40 else 16
    val out = ByteArrayOutputStream()
    val header = ByteBuffer.allocate(12 + 8 + fmtSize + 8).order(ByteOrder.LITTLE_ENDIAN)
    header.put("RIFF".toByteArray()).putInt(4 + 8 + fmtSize + 8 + data.size)
    header.put("WAVE".toByteArray())
    header.put("fmt ".toByteArray()).putInt(fmtSize)
    header.putShort((if (extensible) 0xFFFE else format).toShort()).putShort(channels.toShort())
    header.putInt(rate).putInt(rate * channels * bits / 8).putShort((channels * bits / 8).toShort())
    header.putShort(bits.toShort())
    if (extensible) {
      header.putShort(22).putShort(bits.toShort()).putInt(0)
      header.putShort(format.toShort()).put(ByteArray(14))
    }
    header.put("data".toByteArray()).putInt(data.size)
    out.write(header.array())
    out.write(data)
    return out.toByteArray()
  }

  private fun shorts(vararg values: Int): ByteArray {
    val b = ByteBuffer.allocate(values.size * 2).order(ByteOrder.LITTLE_ENDIAN)
    values.forEach { b.putShort(it.toShort()) }
    return b.array()
  }

  @Test
  fun pcm16Mono16k_isDividedBy32768AsInTheModelsRunner() {
    val values = intArrayOf(0, 1, -1, 32767, -32768, 12345)
    val audio = WavReader.parse(wav(1, 1, 16000, 16, shorts(*values)), 16000)
    assertEquals(values.size, audio.samples.size)
    values.forEachIndexed { i, v ->
      assertEquals((v.toFloat() / 32768.0f).toDouble(), audio.samples[i].toDouble(), 0.0)
    }
    assertEquals("PCM 16-bit, 1 channel, 16000 Hz", audio.sourceFormat)
  }

  @Test
  fun stereo_isAveraged() {
    val audio = WavReader.parse(wav(1, 2, 16000, 16, shorts(16384, -16384, 8192, 8192)), 16000)
    assertEquals(2, audio.samples.size)
    assertEquals(0.0, audio.samples[0].toDouble(), 0.0)
    assertEquals(0.25, audio.samples[1].toDouble(), 0.0)
  }

  @Test
  fun otherEncodings_areRead() {
    val pcm8Bytes = byteArrayOf(0, 128.toByte(), 255.toByte())
    val pcm8 = WavReader.parse(wav(1, 1, 16000, 8, pcm8Bytes), 16000)
    assertEquals(listOf(-1f, 0f, 127 / 128f), pcm8.samples.toList())

    val pcm24Bytes = byteArrayOf(0, 0, 0x40, 0, 0, 0xC0.toByte())
    val pcm24 = WavReader.parse(wav(1, 1, 16000, 24, pcm24Bytes), 16000)
    assertEquals(listOf(0.5f, -0.5f), pcm24.samples.toList())

    val floats =
      ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putFloat(0.25f).putFloat(-1f).array()
    val float32 = WavReader.parse(wav(3, 1, 16000, 32, floats), 16000)
    assertEquals(listOf(0.25f, -1f), float32.samples.toList())

    val ext = WavReader.parse(wav(1, 1, 16000, 16, shorts(16384), extensible = true), 16000)
    assertEquals(listOf(0.5f), ext.samples.toList())
  }

  @Test
  fun otherFiles_giveAMessage() {
    val notWav =
      listOf("ID3 not a wav file".toByteArray(), ByteArray(0), wav(2, 1, 16000, 4, ByteArray(8)))
    for (bytes in notWav) {
      try {
        WavReader.parse(bytes, 16000)
        fail("expected a WavFormatException")
      } catch (e: WavFormatException) {
        assertTrue(e.message!!.isNotEmpty())
      }
    }
  }

  @Test
  fun resample_keepsATonesFrequencyAndLevel() {
    // 1 kHz at 48 kHz for 1 s -> 16 kHz: 16,000 samples, the same tone.
    val rate = 48000
    val tone = FloatArray(rate) { (0.5 * sin(2 * PI * 1000 * it / rate)).toFloat() }
    val out = WavReader.resample(tone, rate, 16000)
    assertEquals(16000, out.size)
    // Away from the edges each output sample is the tone at that time.
    var maxError = 0.0
    for (n in 200 until 15800) {
      val expected = 0.5 * sin(2 * PI * 1000 * n / 16000.0)
      maxError = maxOf(maxError, abs(out[n] - expected))
    }
    assertTrue("max error $maxError", maxError < 0.01)
  }

  @Test
  fun bundledExample_isA16kMono16BitWav() {
    val file = File("src/main/assets/examples/voicemail_1.wav")
    val audio = file.inputStream().use { WavReader.read(it, 16000) }
    assertEquals("PCM 16-bit, 1 channel, 16000 Hz", audio.sourceFormat)
    assertEquals(363_200, audio.samples.size)
  }
}
