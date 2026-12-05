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

package com.google.ai.edge.examples.offline_translator

import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** The caller serializes this object's calls on a single worker, away from the UI thread. */
@OptIn(ExperimentalApi::class)
internal class TranslationEngine(private val cache: File) : AutoCloseable {
  private var engine: Engine? = null
  private var useGpu: Boolean? = null

  fun open(model: File, gpu: Boolean) {
    if (engine != null && useGpu == gpu) return
    close()
    // Only the developer test needs a native decode-token count.
    ExperimentalFlags.enableBenchmark = BuildConfig.DEBUG
    val next = Engine(
      EngineConfig(
        modelPath = model.absolutePath,
        backend = if (gpu) Backend.GPU() else Backend.CPU(threadCount = 4),
        maxNumTokens = ContextBudget.CONTEXT_TOKENS,
        cacheDir = cache.absolutePath,
      )
    )
    next.initialize()
    engine = next
    useGpu = gpu
    Log.i(TAG, "ENGINE_READY backend=${if (gpu) "GPU" else "CPU"}")
  }

  fun translate(
    text: String,
    source: Language,
    target: Language,
    onText: (String) -> Unit = {},
  ): Translation {
    val current = checkNotNull(engine) { "The translation engine is still loading." }
    val message = Message.user(TranslationPrompt.build(text, source, target))
    return current.createConversation(
      ConversationConfig(
        samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
        automaticToolCalling = false,
        maxOutputToken = ContextBudget.OUTPUT_TOKENS,
      )
    ).use { conversation ->
      // Render the actual first turn, including the generation marker from the bundle.
      if (!ContextBudget.fits(conversation.renderMessageIntoString(message))) {
        throw TextTooLong()
      }
      val answer = StringBuilder()
      var failure: Throwable? = null
      val done = CountDownLatch(1)
      conversation.sendMessageAsync(
        message,
        object : MessageCallback {
          override fun onMessage(message: Message) {
            for (content in message.contents.contents) {
              if (content is Content.Text) answer.append(content.text)
            }
            onText(answer.toString())
          }

          override fun onDone() {
            done.countDown()
          }

          override fun onError(throwable: Throwable) {
            failure = throwable
            done.countDown()
          }
        },
        maxOutputToken = ContextBudget.OUTPUT_TOKENS,
      )
      if (!done.await(120, TimeUnit.SECONDS)) {
        conversation.cancelProcess()
        // Wait for the terminal callback before releasing the conversation.
        done.await()
        error("Translation timed out.")
      }
      failure?.let { throw it }
      val outputTokens = if (BuildConfig.DEBUG) conversation.getBenchmarkInfo().lastDecodeTokenCount else -1
      Translation(answer.toString(), outputTokens)
    }
  }

  override fun close() {
    val previous = engine
    engine = null
    useGpu = null
    previous?.close()
  }

  class TextTooLong : IllegalArgumentException()

  companion object {
    const val TAG = "OfflineTranslator"
  }
}
