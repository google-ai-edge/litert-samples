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

/** The prediction and joint networks of an RNN-T decoder, with the prediction state they carry. */
interface RnntNetworks {
  /** Sets the prediction network's state (h, c) to zeros. */
  fun resetState()

  /** Runs the prediction network on [token] from the current state; the result becomes current. */
  fun predict(token: Int)

  /**
   * Returns the joint network's logits for the current prediction output and the encoder frame
   * [frameIndex] (counted in the chunk) of [encoderFrames], frame-major.
   */
  fun joint(encoderFrames: FloatArray, frameIndex: Int): FloatArray
}

/** One emitted token: its id, its encoder frame (counted from the start of the utterance), and
 * its index among the tokens of that frame. */
data class EmittedToken(val id: Int, val frame: Int, val symbol: Int, val margin: Float)

/**
 * Greedy RNN-T decoding as in the nemotron-3.5-asr-streaming-0.6b model card: start from
 * predict(blank) with zero state; for each encoder frame take the arg-max of the joint logits; a
 * blank moves to the next frame, any other token is emitted and fed to the prediction network;
 * after [maxSymbolsPerFrame] tokens on one frame, move to the next frame. The state runs on across
 * chunks.
 */
class RnntGreedyDecoder(
  private val networks: RnntNetworks,
  val blankId: Int,
  val maxSymbolsPerFrame: Int = 10,
) {
  /** The number of frames that reached [maxSymbolsPerFrame]. */
  var capHits = 0
    private set

  /** The smallest top-1 minus top-2 logit gap seen since [start] (a near tie can flip by noise). */
  var minMargin = Float.POSITIVE_INFINITY
    private set

  /** Starts an utterance: zero state, then predict(blank). */
  fun start() {
    capHits = 0
    minMargin = Float.POSITIVE_INFINITY
    networks.resetState()
    networks.predict(blankId)
  }

  /**
   * Decodes [numFrames] encoder frames of one chunk; [firstFrame] is the utterance frame index of
   * the chunk's first frame. Returns the tokens emitted, in order.
   */
  fun decodeChunk(encoderFrames: FloatArray, numFrames: Int, firstFrame: Int): List<EmittedToken> {
    val tokens = mutableListOf<EmittedToken>()
    for (f in 0 until numFrames) {
      var symbols = 0
      while (true) {
        val logits = networks.joint(encoderFrames, f)
        val best = argmax(logits)
        val margin = topTwoMargin(logits, best)
        if (margin < minMargin) {
          minMargin = margin
        }
        if (best == blankId) break
        tokens.add(EmittedToken(best, firstFrame + f, symbols, margin))
        networks.predict(best)
        symbols++
        if (symbols >= maxSymbolsPerFrame) {
          capHits++
          break
        }
      }
    }
    return tokens
  }

  companion object {
    /** The index of the first maximum; a NaN counts as the maximum (as numpy.argmax). */
    fun argmax(values: FloatArray): Int {
      var best = 0
      var bestValue = values[0]
      if (bestValue.isNaN()) return 0
      for (i in 1 until values.size) {
        val v = values[i]
        if (v.isNaN()) return i
        if (v > bestValue) {
          bestValue = v
          best = i
        }
      }
      return best
    }

    /** The top-1 minus top-2 gap of [values] whose maximum is at [best]; NaN gives -1. */
    fun topTwoMargin(values: FloatArray, best: Int): Float {
      val top = values[best]
      if (top.isNaN()) return -1f
      var second = Float.NEGATIVE_INFINITY
      for (i in values.indices) {
        if (i != best && values[i] > second) {
          second = values[i]
        }
      }
      return if (second.isNaN()) -1f else top - second
    }
  }
}
