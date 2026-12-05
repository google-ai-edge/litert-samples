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

import android.content.res.AssetManager
import com.google.ai.edge.examples.text_to_speech_tiny_voca.frontend.TinyVocaFrontend
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import java.io.IOException

private const val MODEL_ASSET = "tiny-voca_fp32.tflite"
private const val CPU_THREADS = 1
private const val SIGNATURE = "serving_default"

internal class MissingSpeechAsset(name: String, cause: IOException) :
  IOException("Missing speech asset: $name. Run the Gradle task :app:downloadTinyVocaAssets, then rebuild and reinstall the app.", cause)

internal fun loadFrontend(assets: AssetManager): TinyVocaFrontend =
  TinyVocaFrontend.load { name ->
    try {
      assets.open(name)
    } catch (error: IOException) {
      throw MissingSpeechAsset(name, error)
    }
  }

/** One owner serializes calls and closes the model after its last call returns. */
internal class TinyVocaModel private constructor(
  private val model: CompiledModel,
  private val inputs: Map<String, TensorBuffer>,
  private val outputs: Map<String, TensorBuffer>,
) : AutoCloseable {
  fun run(input: UtteranceInput): ModelAudio {
    inputs.getValue("tokens").writeInt(input.phones.tokens)
    inputs.getValue("stress").writeInt(input.phones.stress)
    inputs.getValue("voice").writeInt(intArrayOf(input.voice))
    inputs.getValue("speed").writeFloat(floatArrayOf(input.speed))
    inputs.getValue("pitch_shift").writeFloat(floatArrayOf(input.pitchShift))
    inputs.getValue("pitch_range").writeFloat(floatArrayOf(input.pitchRange))
    inputs.getValue("noise").writeFloat(input.noise)

    val start = System.nanoTime()
    model.run(inputs, outputs, SIGNATURE)
    val millis = (System.nanoTime() - start) / 1_000_000.0
    val frames = outputs.getValue("total_frames").readInt().single()
    val durations = outputs.getValue("durations").readInt()
    val audio = if (frames in 1..MAX_FRAMES) outputs.getValue("audio").readFloat() else FloatArray(0)
    return ModelAudio(frames, durations, audio, millis)
  }

  override fun close() {
    try {
      (outputs.values + inputs.values).forEach(TensorBuffer::close)
    } finally {
      model.close()
    }
  }

  companion object {
    fun load(assets: AssetManager): TinyVocaModel {
      try {
        assets.open(MODEL_ASSET).close()
      } catch (error: IOException) {
        throw MissingSpeechAsset(MODEL_ASSET, error)
      }
      val options = CompiledModel.Options(Accelerator.CPU).apply {
        cpuOptions = CompiledModel.CpuOptions(numThreads = CPU_THREADS)
      }
      val model = CompiledModel.create(assets, MODEL_ASSET, options)
      val inputs = mutableMapOf<String, TensorBuffer>()
      val outputs = mutableMapOf<String, TensorBuffer>()
      try {
        for (name in listOf("tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "noise")) {
          inputs[name] = model.createInputBuffer(name, SIGNATURE)
        }
        for (name in listOf("audio", "durations", "total_frames")) {
          outputs[name] = model.createOutputBuffer(name, SIGNATURE)
        }
        return TinyVocaModel(model, inputs, outputs)
      } catch (error: Throwable) {
        for (buffer in outputs.values + inputs.values) {
          runCatching { buffer.close() }.onFailure(error::addSuppressed)
        }
        runCatching { model.close() }.onFailure(error::addSuppressed)
        throw error
      }
    }
  }
}
