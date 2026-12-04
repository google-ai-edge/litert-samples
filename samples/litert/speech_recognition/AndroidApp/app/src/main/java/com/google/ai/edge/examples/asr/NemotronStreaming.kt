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

import android.content.Context
import android.os.SystemClock
import com.google.ai.edge.litert.Accelerator
import java.io.File
import java.util.concurrent.Executors
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.ReceiveChannel
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/** One chunk's result as the screen shows it: the text of the utterance so far, and when. */
class StreamingUpdate(
  val chunk: StreamingChunkResult,
  /** The decoded text of all tokens of the utterance so far. */
  val text: String,
  /** Audio received so far, in ms of 16 kHz samples. */
  val audioMs: Double,
  /** SystemClock.elapsedRealtimeNanos() when the chunk's text was ready. */
  val readyNanos: Long,
)

/** The whole utterance once its last chunk is decoded. */
class StreamingUtterance(
  val tokens: List<EmittedToken>,
  val chunks: List<StreamingChunkResult>,
  val text: String,
  val numSamples: Long,
  val minMargin: Float,
  val capHits: Int,
)

/**
 * The streaming model of the app: downloads its files for one backend, loads them once, and
 * streams files or microphone audio through [NemotronStreamingRecognizer]. Every model call runs
 * on one thread of its own, so a stream and a [close] never overlap.
 */
class NemotronStreaming
private constructor(
  val backend: Accelerator,
  private val recognizer: NemotronStreamingRecognizer,
  private val tokenizer: Tokenizer,
  /** Language-locale to prompt id, from the model's processor_config.json. */
  val prompts: Map<String, Int>,
  private val dispatcher: ExecutorCoroutineDispatcher,
) {

  /** Streams [samples] (16 kHz mono) as one utterance, [pieceSamples] at a time. */
  suspend fun transcribe(
    samples: FloatArray,
    promptId: Int,
    pieceSamples: Int = PIECE_SAMPLES,
    onUpdate: (StreamingUpdate) -> Unit,
  ): StreamingUtterance =
    withContext(dispatcher) {
      recognizer.reset(promptId)
      val chunks = mutableListOf<StreamingChunkResult>()
      var received = 0L
      var at = 0
      while (at < samples.size) {
        ensureActive()
        val end = minOf(samples.size, at + pieceSamples)
        received += end - at
        for (result in recognizer.accept(samples.copyOfRange(at, end))) {
          chunks.add(result)
          onUpdate(update(result, received))
        }
        at = end
      }
      for (result in recognizer.finish()) {
        chunks.add(result)
        onUpdate(update(result, received))
      }
      utterance(chunks, received)
    }

  /**
   * Streams microphone [pieces] as one utterance until the channel closes (the recording stopped),
   * then decodes the last chunks with zeros after the last sample.
   */
  suspend fun transcribeLive(
    pieces: ReceiveChannel<FloatArray>,
    promptId: Int,
    onUpdate: (StreamingUpdate) -> Unit,
  ): StreamingUtterance =
    withContext(dispatcher) {
      recognizer.reset(promptId)
      val chunks = mutableListOf<StreamingChunkResult>()
      var received = 0L
      for (piece in pieces) {
        ensureActive()
        received += piece.size
        for (result in recognizer.accept(piece)) {
          chunks.add(result)
          onUpdate(update(result, received))
        }
      }
      ensureActive()
      for (result in recognizer.finish()) {
        chunks.add(result)
        onUpdate(update(result, received))
      }
      utterance(chunks, received)
    }

  private fun update(result: StreamingChunkResult, received: Long) =
    StreamingUpdate(
      chunk = result,
      text = decodeText(),
      audioMs = received * 1000.0 / NemotronStreamingRecognizer.SAMPLING_RATE,
      readyNanos = SystemClock.elapsedRealtimeNanos(),
    )

  private fun decodeText(): String =
    if (recognizer.tokens.isEmpty()) {
      ""
    } else {
      tokenizer.decode(recognizer.tokens.map { it.id }.toIntArray())
    }

  private fun utterance(chunks: List<StreamingChunkResult>, received: Long) =
    StreamingUtterance(
      tokens = recognizer.tokens.toList(),
      chunks = chunks,
      text = decodeText(),
      numSamples = received,
      minMargin = recognizer.minMargin,
      capHits = recognizer.capHits,
    )

  /**
   * Closes the models on their own thread and returns when they are closed. Cancel and join every
   * stream first: a stream waiting for microphone audio does not hold the thread.
   */
  suspend fun shutdown() {
    withContext(dispatcher) {
      recognizer.close()
      tokenizer.close()
    }
    dispatcher.close()
  }

  companion object {
    /** 320 ms of 16 kHz audio: one chunk's new samples. */
    const val PIECE_SAMPLES = 5120
    const val DEFAULT_LOCALE = "en-US"
    const val PROCESSOR_CONFIG = "processor_config.json"
    const val TOKENIZER = "tokenizer.json"

    /**
     * Downloads (if needed) and loads the files of [backend]. [modelConfig] names the Hub repo, its
     * revision and every file's size.
     */
    fun load(
      context: Context,
      modelConfig: ModelConfig,
      backend: Accelerator,
      progress: HubFileDownloader.Progress,
      isCancelled: () -> Boolean,
    ): NemotronStreaming {
      val folder = File(context.filesDir, modelConfig.tokenizerPath.substringBeforeLast("/"))
      val names =
        NemotronStreamingRecognizer.filesFor(backend) + listOf(TOKENIZER, PROCESSOR_CONFIG)
      val expected =
        names.associateWith { name ->
          modelConfig.streamingFileBytes[name]
            ?: throw IllegalStateException("model_metadata.json has no size for $name")
        }
      val downloader = HubFileDownloader(modelConfig.streamingRepo, modelConfig.streamingRevision)
      val files = downloader.fetchAll(folder, expected, progress, isCancelled)
      val prompts = parsePrompts(files.getValue(PROCESSOR_CONFIG).readText())

      val dispatcher = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
      var tokenizer: Tokenizer? = null
      try {
        tokenizer = HuggingfaceTokenizer(context, modelConfig)
        // The graphs are created on the thread that will run them.
        val recognizer =
          dispatcher.executor
            .let { executor ->
              java.util.concurrent.FutureTask {
                  NemotronStreamingRecognizer(context, backend, files)
                }
                .also { executor.execute(it) }
            }
            .get()
        return NemotronStreaming(backend, recognizer, tokenizer, prompts, dispatcher)
      } catch (e: Exception) {
        tokenizer?.close()
        dispatcher.close()
        throw (e as? java.util.concurrent.ExecutionException)?.cause ?: e
      }
    }

    /** The language-locale to prompt id table of processor_config.json ("prompt_dictionary"). */
    fun parsePrompts(processorConfig: String): Map<String, Int> =
      Json.parseToJsonElement(processorConfig)
        .jsonObject
        .getValue("prompt_dictionary")
        .jsonObject
        .mapValues { it.value.jsonPrimitive.int }
        .toSortedMap()
  }
}
