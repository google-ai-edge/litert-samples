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

import kotlin.random.Random
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class StreamingChunkerTest {
  private val plan = StreamingChunkPlan()

  @Test
  fun chunkStartsAndLengths_followTheModelCard() {
    // Chunk 0 = samples [0, 4040); chunk k >= 1 starts at 3744 + 5120 (k - 1) and reads 5520.
    assertEquals(0L, plan.startOf(0))
    assertEquals(4040, plan.lengthOf(0))
    assertEquals(3744L, plan.startOf(1))
    assertEquals(8864L, plan.startOf(2))
    assertEquals(13984L, plan.startOf(3))
    for (k in 1..200) {
      assertEquals(3744L + 5120L * (k - 1), plan.startOf(k))
      assertEquals(5520, plan.lengthOf(k))
    }
  }

  @Test
  fun numChunks_isOnePlusCeilOfTheRestOverTheAdvance() {
    assertEquals(1, plan.numChunks(0))
    assertEquals(1, plan.numChunks(3744))
    assertEquals(2, plan.numChunks(3745))
    for (n in listOf(4040L, 5120L, 8864L, 8865L, 16000L, 160000L, 626_360L)) {
      val expected = if (n <= 3744) 1 else 1 + ((n - 3744 + 5119) / 5120).toInt()
      assertEquals("n=$n", expected, plan.numChunks(n))
    }
    // The first utterance of the 82-utterance check set: 559,280 samples, 110 chunks in the
    // model's runner.
    assertEquals(110, plan.numChunks(559_280))
  }

  @Test
  fun negMask_masksTheCacheSlotsNotFilledYet() {
    for (k in 0..20) {
      val mask = plan.negMask(k)
      assertEquals(4 * 60, mask.size)
      val masked = 56 - minOf(56, 4 * k)
      for (row in 0 until 4) {
        for (slot in 0 until 60) {
          val expected = if (slot < masked) -30000f else 0f
          val got = mask[row * 60 + slot].toDouble()
          assertEquals("k=$k row=$row slot=$slot", expected.toDouble(), got, 0.0)
        }
      }
    }
    // From chunk 14 on, every cache slot holds a frame: nothing is masked.
    assertArrayEquals(FloatArray(240), plan.negMask(14), 0f)
  }

  @Test
  fun chunker_givesTheSameChunksForAnyPieceSizes() {
    val random = Random(7)
    for (n in listOf(1, 100, 3744, 4040, 5520, 9264, 9265, 33_333, 160_000)) {
      val audio = FloatArray(n) { random.nextFloat() * 2 - 1 }
      val expected = slices(audio)
      for (pieceKind in 0 until 3) {
        val chunker = StreamingChunker(plan)
        val got = mutableListOf<StreamingChunker.Chunk>()
        var at = 0
        while (at < n) {
          val size =
            when (pieceKind) {
              0 -> 5120
              1 -> 1 + random.nextInt(9000)
              else -> 1
            }
          val end = minOf(n, at + size)
          got.addAll(chunker.push(audio.copyOfRange(at, end)))
          at = end
        }
        got.addAll(chunker.finish())
        assertEquals("n=$n pieces=$pieceKind", expected.size, got.size)
        assertEquals(plan.numChunks(n.toLong()), got.size)
        got.forEachIndexed { k, chunk ->
          assertEquals(k, chunk.index)
          assertArrayEquals("n=$n chunk=$k", expected[k], chunk.samples, 0f)
        }
      }
    }
  }

  @Test
  fun chunker_handsOutEachChunkAsSoonAsItsSamplesArrive() {
    // 320 ms pieces: piece p (from 1) completes chunk p - 1, one chunk per piece.
    val chunker = StreamingChunker(plan)
    for (p in 1..30) {
      val chunks = chunker.push(FloatArray(5120) { 0.1f })
      assertEquals("piece $p", listOf(p - 1), chunks.map { it.index })
    }
  }

  /** The chunks as the model card computes them: the audio with 5,520 zeros appended, sliced. */
  private fun slices(audio: FloatArray): List<FloatArray> {
    val padded = audio.copyOf(audio.size + 5520)
    val out = mutableListOf<FloatArray>()
    var k = 0
    while (k == 0 || plan.startOf(k) + 5520 < padded.size) {
      val start = plan.startOf(k).toInt()
      out.add(padded.copyOfRange(start, start + plan.lengthOf(k)))
      k++
    }
    return out
  }
}
