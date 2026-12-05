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
// Sentence and synthesis orchestration adapted from speak_tiny_voca.py at 257cee7649c5abda0c9ec265c7e7f97069f72113.
package com.google.ai.edge.examples.text_to_speech_tiny_voca

import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.ModelInputs
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.NothingToPronounce
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.TinyVocaFrontend
import java.util.Random
import kotlin.math.abs

internal const val SAMPLE_RATE = 24_000
internal const val HOP = 256
internal const val MAX_FRAMES = 1_536
internal const val MAX_SAMPLES = MAX_FRAMES * HOP
private const val MAX_IDS = TinyVocaFrontend.MODEL_WIDTH - 12
private const val PEAK_LIMIT = 0.99f
private const val DEFAULT_SEED = 0L
private const val SPEED = 1.0f
private const val PITCH_SHIFT = 0.0f
private const val PITCH_RANGE = 1.0f

/** Live playback can use an utterance's peak as soon as that utterance is ready. */
internal fun limitLivePeak(pcm: FloatArray): FloatArray {
  val peak = pcm.maxOf { abs(it) }
  if (peak <= PEAK_LIMIT) return pcm
  val scale = PEAK_LIMIT.toDouble() / peak
  return FloatArray(pcm.size) { (pcm[it] * scale).toFloat() }
}

enum class Voice(val label: String, internal val modelId: Int) {
  F2("F2 · Female", 0),
  M2("M2 · Male", 1),
}

internal data class UtteranceInput(
  val text: String,
  val idCount: Int,
  val phones: ModelInputs,
  val voice: Int,
  val speed: Float,
  val pitchShift: Float,
  val pitchRange: Float,
  val seed: Long,
  val noise: FloatArray,
)

internal data class ModelAudio(
  val totalFrames: Int,
  val durations: IntArray,
  val pcm: FloatArray,
  val modelMillis: Double,
)

data class UtteranceResult(val text: String, val totalFrames: Int, val modelMillis: Double) {
  val audioSeconds: Double get() = totalFrames * HOP.toDouble() / SAMPLE_RATE
}

internal data class Speech(val pcm: FloatArray, val utterances: List<UtteranceResult>)

internal class SpeechInputException(message: String) : IllegalArgumentException(message)

internal class SpeechPipeline(
  private val frontend: TinyVocaFrontend,
  private val synthesize: (UtteranceInput) -> ModelAudio,
) {
  fun speak(
    text: String,
    voice: Voice,
    seed: Long = DEFAULT_SEED,
    checkActive: () -> Unit = {},
  ): Speech = speakWithUtterances(text, voice, seed, checkActive) { _, _ -> }

  /** Delivers each trimmed, unscaled waveform in order. The callback treats it as read-only. */
  fun speakWithUtterances(
    text: String,
    voice: Voice,
    seed: Long = DEFAULT_SEED,
    checkActive: () -> Unit = {},
    onUtterance: (FloatArray, UtteranceResult) -> Unit,
  ): Speech {
    if (text.isBlank()) throw SpeechInputException("Enter English text to speak.")

    val waves = mutableListOf<FloatArray>()
    val utterances = mutableListOf<UtteranceResult>()
    var peak = 0f

    fun read(piece: String) {
      checkActive()
      val phones = try {
        frontend.phonemize(piece)
      } catch (_: NothingToPronounce) {
        return
      }
      if (phones.ids.size <= MAX_IDS) {
        val utteranceSeed = seed + waves.size
        val random = Random(utteranceSeed)
        val input = UtteranceInput(
          piece,
          phones.ids.size,
          frontend.pack(phones),
          voice.modelId,
          SPEED,
          PITCH_SHIFT,
          PITCH_RANGE,
          utteranceSeed,
          FloatArray(MAX_SAMPLES) { random.nextGaussian().toFloat() },
        )
        checkActive()
        val result = synthesize(input)
        checkActive()
        check(result.durations.size == TinyVocaFrontend.MODEL_WIDTH &&
          result.durations.all { it >= 0 } &&
          result.durations.drop(input.idCount).all { it == 0 } &&
          result.durations.sumOf { it.toLong() } == result.totalFrames.toLong()) {
          "The model returned inconsistent durations."
        }
        if (result.totalFrames <= MAX_FRAMES) {
          check(result.totalFrames > 0) { "The model returned no audio." }
          val samples = result.totalFrames * HOP
          check(result.pcm.size >= samples) { "The model returned incomplete audio." }
          val wave = result.pcm.copyOf(samples)
          var wavePeak = 0f
          for (sample in wave) {
            check(sample.isFinite()) { "The model returned invalid audio." }
            wavePeak = maxOf(wavePeak, abs(sample))
          }
          check(wavePeak > 0f) { "The model returned silent audio." }
          peak = maxOf(peak, wavePeak)
          waves += wave
          val utterance = UtteranceResult(piece, result.totalFrames, result.modelMillis)
          utterances += utterance
          onUtterance(wave, utterance)
          return
        }
      }
      val parts = TinyVocaFrontend.shorter(piece)
      if (parts.isEmpty()) {
        throw SpeechInputException("One word is too long to speak. Try editing “${piece.take(40)}”.")
      }
      parts.forEach(::read)
    }

    TinyVocaFrontend.sentences(TinyVocaFrontend.finished(text)).forEach(::read)
    if (waves.isEmpty()) throw SpeechInputException("Nothing to speak. Try entering English words.")

    val joined = FloatArray(waves.sumOf { it.size })
    var offset = 0
    for (wave in waves) {
      checkActive()
      wave.copyInto(joined, destinationOffset = offset)
      offset += wave.size
    }
    if (peak > PEAK_LIMIT) {
      val scale = PEAK_LIMIT.toDouble() / peak
      for (index in joined.indices) {
        if (index % 4096 == 0) checkActive()
        joined[index] = (joined[index] * scale).toFloat()
      }
    }
    return Speech(joined, utterances.toList())
  }
}
