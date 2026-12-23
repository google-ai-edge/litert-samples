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

import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class RnntGreedyDecoderTest {
  private val blank = 9
  private val vocab = 10

  /**
   * A fake decoder: the joint network's arg-max is scripted per encoder frame (the frame's id is
   * the first value of its encoder vector) and per step on that frame; it records every call.
   */
  private class FakeNetworks(
    private val vocab: Int,
    private val blank: Int,
    private val script: Map<Int, List<Int>>,
    private val repeatLast: Boolean = false,
  ) : RnntNetworks {
    val calls = mutableListOf<String>()
    private val stepOnFrame = mutableMapOf<Int, Int>()

    override fun resetState() {
      calls.add("reset")
    }

    override fun predict(token: Int) {
      calls.add("predict $token")
    }

    override fun joint(encoderFrames: FloatArray, frameIndex: Int): FloatArray {
      val frameId = encoderFrames[frameIndex * 2].toInt()
      val step = stepOnFrame.getOrDefault(frameId, 0)
      stepOnFrame[frameId] = step + 1
      calls.add("joint $frameId")
      val tokens = script[frameId] ?: listOf(blank)
      val token = if (step < tokens.size) tokens[step] else if (repeatLast) tokens.last() else blank
      return FloatArray(vocab) { if (it == token) 5f else 0f }
        .also { it[(token + 1) % vocab] = 4.5f }
    }
  }

  /** Encoder frames of one chunk: frame f's vector (2 values here) starts with its id [ids][f]. */
  private fun frames(vararg ids: Int) =
    FloatArray(ids.size * 2).also { ids.forEachIndexed { f, id -> it[f * 2] = id.toFloat() } }

  @Test
  fun start_resetsTheStateAndPredictsBlank() {
    val net = FakeNetworks(vocab, blank, emptyMap())
    RnntGreedyDecoder(net, blank).start()
    assertEquals(listOf("reset", "predict $blank"), net.calls)
  }

  @Test
  fun decodeChunk_emitsTokensUntilBlankOnEachFrame() {
    val net = FakeNetworks(vocab, blank, mapOf(0 to listOf(3, 4, blank), 2 to listOf(7, blank)))
    val decoder = RnntGreedyDecoder(net, blank)
    decoder.start()
    val tokens = decoder.decodeChunk(frames(0, 1, 2, 3), numFrames = 4, firstFrame = 8)
    assertEquals(listOf(3, 4, 7), tokens.map { it.id })
    // Frames count from the start of the utterance; symbols count on their frame.
    assertEquals(listOf(8, 8, 10), tokens.map { it.frame })
    assertEquals(listOf(0, 1, 0), tokens.map { it.symbol })
    // Each emitted token is fed to the prediction network before the next joint call.
    assertEquals(
      listOf(
        "reset", "predict $blank",
        "joint 0", "predict 3", "joint 0", "predict 4", "joint 0",
        "joint 1",
        "joint 2", "predict 7", "joint 2",
        "joint 3",
      ),
      net.calls,
    )
    assertEquals(0, decoder.capHits)
    assertEquals(0.5, decoder.minMargin.toDouble(), 1e-6)
  }

  @Test
  fun decodeChunk_movesOnAfterTenSymbolsOnOneFrame() {
    // Frame 0 never gives blank: the decoder takes 10 tokens there, then goes to frame 1.
    val script = mapOf(0 to listOf(2), 1 to listOf(5, blank))
    val net = FakeNetworks(vocab, blank, script, repeatLast = true)
    val decoder = RnntGreedyDecoder(net, blank, maxSymbolsPerFrame = 10)
    decoder.start()
    val tokens = decoder.decodeChunk(frames(0, 1), numFrames = 2, firstFrame = 0)
    assertEquals(List(10) { 2 }, tokens.filter { it.frame == 0 }.map { it.id })
    assertEquals((0 until 10).toList(), tokens.filter { it.frame == 0 }.map { it.symbol })
    assertEquals(1, decoder.capHits)
    // Frame 0 had 10 joint calls (no 11th), each token fed back; frame 1 went on as usual.
    assertEquals(10, net.calls.count { it == "joint 0" })
    assertEquals(10, net.calls.count { it == "predict 2" })
    assertEquals(listOf(5), tokens.filter { it.frame == 1 }.map { it.id })
    assertEquals(11, tokens.size)
  }

  @Test
  fun stateRunsOnAcrossChunks() {
    val net = FakeNetworks(vocab, blank, mapOf(0 to listOf(1, blank), 4 to listOf(6, blank)))
    val decoder = RnntGreedyDecoder(net, blank)
    decoder.start()
    decoder.decodeChunk(frames(0, 1, 2, 3), numFrames = 4, firstFrame = 0)
    net.calls.clear()
    val second = decoder.decodeChunk(frames(4, 5, 6, 7), numFrames = 4, firstFrame = 4)
    // No reset and no blank prediction between chunks.
    assertEquals(listOf(6), second.map { it.id })
    assertEquals(listOf(4), second.map { it.frame })
    assertEquals(
      listOf("joint 4", "predict 6", "joint 4", "joint 5", "joint 6", "joint 7"),
      net.calls,
    )
  }

  @Test
  fun argmax_takesTheFirstMaximumAndANaN() {
    assertEquals(1, RnntGreedyDecoder.argmax(floatArrayOf(0f, 3f, 3f, 1f)))
    assertEquals(2, RnntGreedyDecoder.argmax(floatArrayOf(0f, 3f, Float.NaN, 9f)))
    assertEquals(0, RnntGreedyDecoder.argmax(floatArrayOf(Float.NaN, 1f)))
    assertEquals(0.0, RnntGreedyDecoder.topTwoMargin(floatArrayOf(0f, 3f, 3f), 1).toDouble(), 0.0)
    assertEquals(2.0, RnntGreedyDecoder.topTwoMargin(floatArrayOf(0f, 3f, 1f), 1).toDouble(), 0.0)
    val nanMargin = RnntGreedyDecoder.topTwoMargin(floatArrayOf(Float.NaN, 1f), 0)
    assertEquals(-1.0, nanMargin.toDouble(), 0.0)
  }
}
