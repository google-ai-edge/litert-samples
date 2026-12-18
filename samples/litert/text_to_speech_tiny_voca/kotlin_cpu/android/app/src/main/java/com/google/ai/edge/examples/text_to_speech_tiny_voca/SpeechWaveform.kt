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

import kotlin.math.abs

data class PlaybackDisplay(val text: String, val peaks: List<Float>, val cursor: Float)

internal const val WAVEFORM_BINS = 120

/** Takes one absolute peak per contiguous, equal-width bin, with no empty bins. */
internal fun waveformPeaks(
  pcm: FloatArray,
  start: Int = 0,
  end: Int = pcm.size,
  maxBins: Int = WAVEFORM_BINS,
): List<Float> {
  require(start in 0 until end && end <= pcm.size && maxBins > 0)
  val samples = end - start
  val bins = minOf(samples, maxBins)
  return List(bins) { bin ->
    val from = start + (bin.toLong() * samples / bins).toInt()
    val to = start + ((bin + 1L) * samples / bins).toInt()
    var peak = 0f
    for (index in from until to) peak = maxOf(peak, abs(pcm[index]))
    peak
  }
}

/** Uses the same sample offsets for the display and the mono AudioTrack. */
internal class SpeechWaveform(speech: Speech) {
  private data class Segment(val text: String, val start: Int, val end: Int, val peaks: List<Float>)

  private val segments = buildList {
    var start = 0
    for (utterance in speech.utterances) {
      val end = start + utterance.totalFrames * HOP
      add(Segment(utterance.text, start, end, waveformPeaks(speech.pcm, start, end)))
      start = end
    }
    check(start == speech.pcm.size)
  }

  fun at(playedSamples: Long): PlaybackDisplay {
    val segment = segments.firstOrNull { playedSamples < it.end } ?: segments.last()
    val cursor = ((playedSamples - segment.start).toFloat() / (segment.end - segment.start)).coerceIn(0f, 1f)
    return PlaybackDisplay(segment.text, segment.peaks, cursor)
  }
}
