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

/**
 * The chunks of a cache-aware streaming encoder that reads 16 kHz audio, as in the
 * litert-community/nemotron-3.5-asr-streaming-0.6b model card ("How it works"): chunk 0 is samples
 * [0, [firstSamples]); chunk k >= 1 is [nextSamples] samples from [firstStart] + [advance] (k - 1).
 * Each chunk adds [advance] new samples (320 ms) and gives [framesPerChunk] encoder frames. At the
 * end of the audio [nextSamples] zeros are appended, so every chunk that starts before the end of
 * the audio runs.
 */
class StreamingChunkPlan(
  val firstSamples: Int = 4040,
  val nextSamples: Int = 5520,
  val firstStart: Int = 3744,
  val advance: Int = 5120,
  val framesPerChunk: Int = 4,
  val cacheSlots: Int = 56,
  val maskValue: Float = -30000f,
) {
  /** The first sample of chunk [k]. */
  fun startOf(k: Int): Long = if (k == 0) 0L else firstStart + advance.toLong() * (k - 1)

  /** The number of samples chunk [k] reads. */
  fun lengthOf(k: Int): Int = if (k == 0) firstSamples else nextSamples

  /** One past the last sample chunk [k] reads. */
  fun endOf(k: Int): Long = startOf(k) + lengthOf(k)

  /**
   * The number of chunks of an utterance of [numSamples] samples: chunk 0, then every chunk that
   * ends before the end of the audio with [nextSamples] zeros appended.
   */
  fun numChunks(numSamples: Long): Int {
    var n = 1
    while (startOf(n) < numSamples) {
      n++
    }
    return n
  }

  /**
   * The additive attention mask of chunk [k], [1, 1, framesPerChunk, cacheSlots + framesPerChunk]:
   * [maskValue] on the cache slots not filled yet (the first cacheSlots - min(cacheSlots,
   * framesPerChunk k) of every row: the caches are right-aligned), 0 elsewhere.
   */
  fun negMask(k: Int): FloatArray {
    val window = cacheSlots + framesPerChunk
    val masked = cacheSlots - minOf(cacheSlots.toLong(), framesPerChunk.toLong() * k).toInt()
    return FloatArray(framesPerChunk * window) { i -> if (i % window < masked) maskValue else 0f }
  }
}

/**
 * Collects the samples of one utterance as they arrive and hands out each chunk of [plan] as soon
 * as all of its samples are there. [finish] appends the zeros and hands out the rest, so the
 * chunks of audio streamed in any pieces are the chunks of the whole file.
 */
class StreamingChunker(private val plan: StreamingChunkPlan) {
  /** One chunk: its index and its samples. */
  class Chunk(val index: Int, val samples: FloatArray)

  private var buffer = FloatArray(plan.nextSamples * 4)
  /** The absolute index of buffer[0]: samples before the next chunk's start are dropped. */
  private var bufferStart = 0L
  private var bufferSize = 0
  private var nextChunk = 0
  private var finished = false

  /** The number of samples received so far. */
  var numSamples = 0L
    private set

  /** The index of the next chunk to hand out. */
  val nextChunkIndex: Int
    get() = nextChunk

  /** Adds [samples] and returns the chunks that are now complete, in order. */
  fun push(samples: FloatArray): List<Chunk> {
    check(!finished) { "push after finish" }
    append(samples)
    val ready = mutableListOf<Chunk>()
    while (plan.endOf(nextChunk) <= numSamples) {
      ready.add(take(nextChunk++))
    }
    return ready
  }

  /** Ends the utterance: returns the chunks left, with zeros past the last sample. */
  fun finish(): List<Chunk> {
    check(!finished) { "finish twice" }
    finished = true
    val rest = mutableListOf<Chunk>()
    while (nextChunk == 0 || plan.startOf(nextChunk) < numSamples) {
      rest.add(take(nextChunk++))
    }
    return rest
  }

  private fun append(samples: FloatArray) {
    if (bufferSize + samples.size > buffer.size) {
      buffer = buffer.copyOf(maxOf(buffer.size * 2, bufferSize + samples.size))
    }
    System.arraycopy(samples, 0, buffer, bufferSize, samples.size)
    bufferSize += samples.size
    numSamples += samples.size
  }

  /** Copies chunk [k] out (zeros past the received samples), then drops what no chunk reads. */
  private fun take(k: Int): Chunk {
    val out = FloatArray(plan.lengthOf(k))
    val from = (plan.startOf(k) - bufferStart).toInt()
    val available = (bufferSize - from).coerceIn(0, out.size)
    if (available > 0) {
      System.arraycopy(buffer, from, out, 0, available)
    }
    val keepFrom = (plan.startOf(k + 1) - bufferStart).toInt().coerceIn(0, bufferSize)
    if (keepFrom > 0) {
      System.arraycopy(buffer, keepFrom, buffer, 0, bufferSize - keepFrom)
      bufferSize -= keepFrom
      bufferStart += keepFrom
    }
    return Chunk(k, out)
  }
}
