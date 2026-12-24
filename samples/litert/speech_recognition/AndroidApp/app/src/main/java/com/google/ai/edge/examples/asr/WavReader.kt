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

import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.sin

/** Audio read from a WAV file: mono samples in [-1, 1] at [samplingRate] Hz. */
class WavAudio(
  val samples: FloatArray,
  val samplingRate: Int,
  /** What the file held, e.g. "PCM 16-bit, 2 channels, 44100 Hz". */
  val sourceFormat: String,
)

/** A file that this reader cannot turn into audio, with a message for the user. */
class WavFormatException(message: String) : IOException(message)

/**
 * Reads WAV files (RIFF / WAVE): integer PCM of 8, 16, 24 or 32 bits and IEEE float of 32 or 64
 * bits, also in WAVE_FORMAT_EXTENSIBLE, with any number of channels (averaged to mono) and any
 * sampling rate (resampled by [resample]). A 16-bit sample s becomes s / 32768, as in the model's
 * own runner, so 16 kHz mono 16-bit files reach the model unchanged.
 */
object WavReader {
  /** Files above this size are refused: the whole file is held in memory while it is read. */
  const val MAX_FILE_BYTES = 512L * 1024 * 1024

  private const val FORMAT_PCM = 1
  private const val FORMAT_FLOAT = 3
  private const val FORMAT_EXTENSIBLE = 0xFFFE

  /** Reads [input] and returns mono samples at [targetRate] Hz. */
  fun read(input: InputStream, targetRate: Int): WavAudio {
    val bytes = readAtMost(input, MAX_FILE_BYTES)
    return parse(bytes, targetRate)
  }

  fun parse(bytes: ByteArray, targetRate: Int): WavAudio {
    val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    if (bytes.size < 12 || fourCc(bytes, 0) != "RIFF" || fourCc(bytes, 8) != "WAVE") {
      throw WavFormatException("This is not a WAV file. Pick a .wav file (PCM or float).")
    }
    var format = -1
    var channels = 0
    var rate = 0
    var bits = 0
    var dataOffset = -1
    var dataSize = 0
    var pos = 12
    while (pos + 8 <= bytes.size) {
      val id = fourCc(bytes, pos)
      val size = buffer.getInt(pos + 4).toLong() and 0xFFFFFFFFL
      val body = pos + 8
      when (id) {
        "fmt " -> {
          if (size < 16 || body + 16 > bytes.size) {
            throw WavFormatException("The WAV header is cut short.")
          }
          format = buffer.getShort(body).toInt() and 0xFFFF
          channels = buffer.getShort(body + 2).toInt() and 0xFFFF
          rate = buffer.getInt(body + 4)
          bits = buffer.getShort(body + 14).toInt() and 0xFFFF
          // The first two bytes of WAVE_FORMAT_EXTENSIBLE's sub-format GUID are the format tag.
          if (format == FORMAT_EXTENSIBLE && size >= 26 && body + 26 <= bytes.size) {
            format = buffer.getShort(body + 24).toInt() and 0xFFFF
          }
        }
        "data" -> {
          dataOffset = body
          // A writer that streamed the file may leave the size unset: read to the end then.
          val available = bytes.size - body
          dataSize = if (size == 0L || size > available) available else size.toInt()
        }
      }
      if (dataOffset >= 0 && format >= 0) break
      if (size > bytes.size - body) break
      // Chunks are padded to an even size.
      pos = body + size.toInt() + (size.toInt() and 1)
    }
    if (format < 0) throw WavFormatException("The WAV file has no format chunk.")
    if (dataOffset < 0) throw WavFormatException("The WAV file has no audio data.")
    if (channels < 1 || rate <= 0) {
      throw WavFormatException("The WAV file says $channels channels at $rate Hz.")
    }
    val bytesPerSample =
      when {
        format == FORMAT_PCM && bits in listOf(8, 16, 24, 32) -> bits / 8
        format == FORMAT_FLOAT && bits in listOf(32, 64) -> bits / 8
        else ->
          throw WavFormatException(
            "This WAV encoding is not supported (format $format, $bits bits). Use PCM or float."
          )
      }
    val frames = dataSize / (bytesPerSample * channels)
    if (frames == 0) throw WavFormatException("The WAV file has no audio data.")
    val mono = FloatArray(frames)
    for (i in 0 until frames) {
      var sum = 0f
      for (c in 0 until channels) {
        val at = dataOffset + (i * channels + c) * bytesPerSample
        sum += sampleAt(buffer, at, format, bits)
      }
      mono[i] = if (channels == 1) sum else sum / channels
    }
    val kind = if (format == FORMAT_FLOAT) "float" else "PCM"
    val description =
      "$kind $bits-bit, $channels channel${if (channels == 1) "" else "s"}, $rate Hz"
    val samples = if (rate == targetRate) mono else resample(mono, rate, targetRate)
    return WavAudio(samples, targetRate, description)
  }

  private fun sampleAt(buffer: ByteBuffer, at: Int, format: Int, bits: Int): Float =
    if (format == FORMAT_FLOAT) {
      if (bits == 32) buffer.getFloat(at) else buffer.getDouble(at).toFloat()
    } else {
      when (bits) {
        8 -> ((buffer.get(at).toInt() and 0xFF) - 128) / 128.0f
        16 -> buffer.getShort(at).toFloat() / 32768.0f
        24 -> {
          val value =
            (buffer.get(at).toInt() and 0xFF) or
              ((buffer.get(at + 1).toInt() and 0xFF) shl 8) or
              (buffer.get(at + 2).toInt() shl 16)
          value / 8388608.0f
        }
        else -> (buffer.getInt(at) / 2147483648.0).toFloat()
      }
    }

  /**
   * Resamples [input] from [fromRate] to [toRate] Hz with a Hann-windowed sinc of [zeroCrossings]
   * zero crossings on each side, low-passed below the lower of the two Nyquist frequencies.
   */
  fun resample(input: FloatArray, fromRate: Int, toRate: Int, zeroCrossings: Int = 16): FloatArray {
    if (fromRate == toRate || input.isEmpty()) return input.copyOf()
    val ratio = toRate.toDouble() / fromRate
    // Cut-off as a fraction of the input's Nyquist frequency, a little below the lower one.
    val cutoff = min(1.0, ratio) * 0.97
    val halfWidth = zeroCrossings / cutoff
    val outLength = floor(input.size * ratio).toInt().coerceAtLeast(1)
    val output = FloatArray(outLength)
    for (n in 0 until outLength) {
      val center = n / ratio
      val from = ceil(center - halfWidth).toInt().coerceAtLeast(0)
      val to = floor(center + halfWidth).toInt().coerceAtMost(input.size - 1)
      var sum = 0.0
      var weight = 0.0
      for (k in from..to) {
        val t = center - k
        val w = 0.5 + 0.5 * cos(PI * t / halfWidth)
        val x = PI * cutoff * t
        val sinc = if (abs(x) < 1e-9) 1.0 else sin(x) / x
        val h = cutoff * sinc * w
        sum += input[k] * h
        weight += h
      }
      // Dividing by the taps' sum keeps a constant signal constant, near the edges too.
      output[n] = if (weight != 0.0) (sum / weight).toFloat() else 0f
    }
    return output
  }

  private fun fourCc(bytes: ByteArray, at: Int) =
    if (at + 4 <= bytes.size) String(bytes, at, 4, Charsets.US_ASCII) else ""

  private fun readAtMost(input: InputStream, limit: Long): ByteArray {
    val out = java.io.ByteArrayOutputStream()
    val chunk = ByteArray(1 shl 16)
    var total = 0L
    while (true) {
      val n = input.read(chunk)
      if (n < 0) break
      total += n
      if (total > limit) {
        throw WavFormatException("The file is larger than ${limit / (1024 * 1024)} MB.")
      }
      out.write(chunk, 0, n)
    }
    return out.toByteArray()
  }
}
