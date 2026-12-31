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
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File

/** What one chunk gave, with the times of its stages (milliseconds, from System.nanoTime). */
class StreamingChunkResult(
  val index: Int,
  val tokens: List<EmittedToken>,
  /** From writing the chunk's samples to the mel graph until its frames are decoded. */
  val chunkMs: Double,
  val melMs: Double,
  val preMs: Double,
  val conformerMs: Double,
  val decodeMs: Double,
)

/**
 * Streams 16 kHz audio through litert-community/nemotron-3.5-asr-streaming-0.6b as its model card
 * describes ("How it works"): each chunk of 320 ms of new audio goes through the mel graph, the
 * pre-encoder and the cache-aware conformer, whose caches are carried from chunk to chunk in tensor
 * buffers, and greedy RNN-T decoding turns its 4 encoder frames into tokens. The graphs are created
 * once; [reset] starts a new utterance.
 *
 * Files per backend (the card's "Take" sets): CPU = mel, pre, conformer_f16_cpu, decoder_i8; GPU =
 * mel, pre, conformer_f16, decoder_f32; NPU = mel, conformer_pre_f16 (pre inside), decoder_i8. The
 * mel graph and the decoder always run on the CPU.
 */
class NemotronStreamingRecognizer(
  context: Context,
  val backend: Accelerator,
  files: Map<String, File>,
  private val plan: StreamingChunkPlan = StreamingChunkPlan(),
) : AutoCloseable {

  private val env: Environment
  private val mel: CompiledModel
  private val pre: CompiledModel?
  private val conformer: CompiledModel
  private val decoderModel: CompiledModel
  private val fused = backend == Accelerator.NPU

  init {
    val npuProvider = if (fused) BuiltinNpuAcceleratorProvider(context) else null
    env =
      if (npuProvider != null) {
        // The Qualcomm dispatch and compiler plugin libraries load from the app's native library
        // folder; `true` turns on LiteRT's compile cache in the app's cache folder.
        Environment.create(context, npuProvider, emptyMap(), true)
      } else {
        Environment.create()
      }
    val loaded = mutableListOf<CompiledModel>()
    fun load(name: String, options: CompiledModel.Options): CompiledModel {
      val file = files[name] ?: throw IllegalArgumentException("missing model file $name")
      return CompiledModel.create(file.path, options, env).also { loaded.add(it) }
    }
    try {
      if (npuProvider != null) {
        // Without these libraries LiteRT does not compile the graph for the NPU and runs it on the
        // CPU, so the app would show the NPU for a CPU run.
        val libraryDir = npuProvider.getLibraryDir()
        val missing = NPU_LIBRARIES.filterNot { File(libraryDir, it).exists() }
        if (missing.isNotEmpty()) {
          Log.w(TAG, "No NPU: $missing not in $libraryDir")
          throw UnsupportedOperationException(
            context.getString(R.string.streaming_npu_runtime_missing)
          )
        }
      }
      mel = load(FILE_MEL, cpuOptions())
      pre = if (fused) null else load(FILE_PRE, cpuOptions())
      conformer =
        when (backend) {
          Accelerator.NPU -> load(FILE_CONFORMER_NPU, npuOptions())
          Accelerator.GPU -> load(FILE_CONFORMER_GPU, gpuOptions())
          else -> load(FILE_CONFORMER_CPU, cpuOptions(xnnPackFlags = XNNPACK_FLAGS_FP16))
        }
      decoderModel =
        load(if (backend == Accelerator.GPU) FILE_DECODER_F32 else FILE_DECODER_I8, cpuOptions())
    } catch (e: Exception) {
      // Do not leak the graphs that loaded before the failure.
      loaded.forEach { it.close() }
      env.close()
      throw e
    }
  }

  // --- mel: mel_first (pcm [1, 4040] -> mel [1, 25, 128]) and mel (pcm [1, 5520] -> [1, 32, 128]).
  private val melFirstIn = mapOf("pcm" to mel.createInputBuffer("pcm", SIG_MEL_FIRST))
  private val melFirstOut = mapOf("mel" to mel.createOutputBuffer("mel", SIG_MEL_FIRST))
  private val melIn = mapOf("pcm" to mel.createInputBuffer("pcm", SIG_MEL))
  private val melOut = mapOf("mel" to mel.createOutputBuffer("mel", SIG_MEL))

  // --- pre (CPU and GPU sets): pre_first (mel) and pre (mel + its three caches) give the chunk's
  // embeddings and the next caches. The caches swap between two buffer sets.
  private val preCacheSets: List<List<TensorBuffer>> =
    if (pre == null) {
      emptyList()
    } else {
      listOf(
        PRE_CACHES.map { pre.createInputBuffer(it, SIG_PRE) },
        PRE_CACHES_OUT.map { pre.createOutputBuffer(it, SIG_PRE) },
      )
    }
  private val preFirstMelIn = pre?.createInputBuffer("mel", SIG_PRE_FIRST)
  private val preMelIn = pre?.createInputBuffer("mel", SIG_PRE)
  private val preEmbedsOut = pre?.createOutputBuffer("embeds", SIG_PRE)

  // --- conformer (split: x + mask + caches + one_hot; fused: mel + pre caches + row masks too).
  private val convIn = if (fused) null else conformer.createInputBuffer("x", SIG_CONFORMER)
  private val signature = if (fused) SIG_CONFORMER_PRE else SIG_CONFORMER
  private val fusedMelIn = if (fused) conformer.createInputBuffer("mel", signature) else null
  private val fusedMask0 = if (fused) conformer.createInputBuffer("pre_m0", signature) else null
  private val fusedMask1 = if (fused) conformer.createInputBuffer("pre_m1", signature) else null
  private val negMaskIn = conformer.createInputBuffer("neg_mask", signature)
  private val oneHotIn = conformer.createInputBuffer("one_hot", signature)
  private val encOut = conformer.createOutputBuffer("enc_proj", signature)
  private val cacheNames = if (fused) CONFORMER_CACHES + PRE_CACHES else CONFORMER_CACHES
  private val cacheOutNames =
    if (fused) CONFORMER_CACHES_OUT + PRE_CACHES_OUT else CONFORMER_CACHES_OUT
  private val cacheSizes =
    cacheNames.map { conformer.getInputTensorType(it, signature).numElements }

  /**
   * The conformer's cache buffers. CPU and GPU: two sets that swap roles every chunk (inputs of
   * chunk k = outputs of chunk k - 1), so no cache is copied. NPU: one input set and one output
   * set, the outputs copied into the inputs after each chunk (two alternating sets failed on the
   * Hexagon NPU after a few hundred chunks in the model's own runner).
   */
  private val cacheIn = cacheNames.map { conformer.createInputBuffer(it, signature) }
  private val cacheOut = cacheOutNames.map { conformer.createOutputBuffer(it, signature) }
  private val swapCaches = !fused

  // --- decoder: predict (token, h, c -> dec_out, h_out, c_out) and joint (dec_out, enc_frame ->
  // logits). joint reads predict's dec_out buffer; h and c swap between two buffer sets.
  private val tokenIn = decoderModel.createInputBuffer("token", SIG_PREDICT)
  private val decOut = decoderModel.createOutputBuffer("dec_out", SIG_PREDICT)
  private val encFrameIn = decoderModel.createInputBuffer("enc_frame", SIG_JOINT)
  private val logitsOut = decoderModel.createOutputBuffer("logits", SIG_JOINT)
  private val jointIn = mapOf("dec_out" to decOut, "enc_frame" to encFrameIn)
  private val jointOut = mapOf("logits" to logitsOut)
  private val stateSets =
    listOf(
      listOf("h", "c").map { decoderModel.createInputBuffer(it, SIG_PREDICT) },
      listOf("h_out", "c_out").map { decoderModel.createOutputBuffer(it, SIG_PREDICT) },
    )
  private val stateSize = decoderModel.getInputTensorType("h", SIG_PREDICT).numElements
  private val encoderDim = decoderModel.getInputTensorType("enc_frame", SIG_JOINT).numElements
  private val firstMelRows = mel.getOutputTensorType("mel", SIG_MEL_FIRST).numElements / MEL_BINS
  private val nextMelRows = mel.getOutputTensorType("mel", SIG_MEL).numElements / MEL_BINS

  private val networks =
    object : RnntNetworks {
      private var current = 0

      override fun resetState() {
        val zeros = FloatArray(stateSize)
        stateSets[current].forEach { it.writeFloat(zeros) }
      }

      override fun predict(token: Int) {
        tokenIn.writeInt(intArrayOf(token))
        val (h, c) = stateSets[current]
        val (hOut, cOut) = stateSets[1 - current]
        decoderModel.run(
          mapOf("token" to tokenIn, "h" to h, "c" to c),
          mapOf("dec_out" to decOut, "h_out" to hOut, "c_out" to cOut),
          SIG_PREDICT,
        )
        current = 1 - current
      }

      override fun joint(encoderFrames: FloatArray, frameIndex: Int): FloatArray {
        encFrameIn.writeFloat(
          encoderFrames.copyOfRange(frameIndex * encoderDim, (frameIndex + 1) * encoderDim)
        )
        decoderModel.run(jointIn, jointOut, SIG_JOINT)
        return logitsOut.readFloat()
      }
    }

  private val decoder = RnntGreedyDecoder(networks, BLANK_ID, MAX_SYMBOLS_PER_FRAME)
  private var chunker = StreamingChunker(plan)
  private var nextChunk = 0

  /** The tokens of the current utterance so far. */
  val tokens = mutableListOf<EmittedToken>()

  /** See [RnntGreedyDecoder.minMargin]. */
  val minMargin: Float
    get() = decoder.minMargin

  val capHits: Int
    get() = decoder.capHits

  /** Starts a new utterance with the language prompt [promptId]: zero caches and decoder state. */
  fun reset(promptId: Int) {
    require(promptId in 0 until NUM_PROMPTS) { "prompt id $promptId out of range" }
    oneHotIn.writeFloat(FloatArray(NUM_PROMPTS).also { it[promptId] = 1f })
    // Chunk 0 reads the input set first (pre_first starts without caches of its own).
    cacheIn.forEachIndexed { i, buffer -> buffer.writeFloat(FloatArray(cacheSizes[i])) }
    decoder.start()
    tokens.clear()
    chunker = StreamingChunker(plan)
    nextChunk = 0
  }

  /** Feeds samples of the current utterance; returns the results of the chunks they completed. */
  fun accept(samples: FloatArray): List<StreamingChunkResult> =
    chunker.push(samples).map { runChunk(it) }

  /** Ends the current utterance: runs the chunks left, with zeros after the last sample. */
  fun finish(): List<StreamingChunkResult> = chunker.finish().map { runChunk(it) }

  private fun runChunk(chunk: StreamingChunker.Chunk): StreamingChunkResult {
    val k = chunk.index
    check(k == nextChunk) { "chunk $k out of order, expected $nextChunk" }
    val t0 = System.nanoTime()
    val melOutput: FloatArray
    if (k == 0) {
      melFirstIn.getValue("pcm").writeFloat(chunk.samples)
      mel.run(melFirstIn, melFirstOut, SIG_MEL_FIRST)
      melOutput = melFirstOut.getValue("mel").readFloat()
    } else {
      melIn.getValue("pcm").writeFloat(chunk.samples)
      mel.run(melIn, melOut, SIG_MEL)
      melOutput = melOut.getValue("mel").readFloat()
    }
    val t1 = System.nanoTime()

    if (fused) {
      if (k == 0) {
        // The fused graph always reads the steady 32 mel rows: chunk 0 puts mel_first's 25 rows
        // behind 7 zero rows, and the row masks zero what those rows would add (the card's NPU
        // notes; the same rule as the model's runner).
        val rows = FloatArray(nextMelRows * MEL_BINS)
        val offset = (nextMelRows - firstMelRows) * MEL_BINS
        System.arraycopy(melOutput, 0, rows, offset, melOutput.size)
        fusedMelIn!!.writeFloat(rows)
        fusedMask0!!.writeFloat(rowMask(FUSED_M0_ROWS, FUSED_M0_ZERO_ROWS))
        fusedMask1!!.writeFloat(rowMask(FUSED_M1_ROWS, FUSED_M1_ZERO_ROWS))
      } else {
        fusedMelIn!!.writeFloat(melOutput)
        if (k == 1) {
          fusedMask0!!.writeFloat(rowMask(FUSED_M0_ROWS, 0))
          fusedMask1!!.writeFloat(rowMask(FUSED_M1_ROWS, 0))
        }
      }
    } else {
      val preModel = pre!!
      // Pre caches: chunk 0 writes set 0 (pre_first); chunk k >= 1 reads set (k - 1) % 2 and
      // writes set k % 2.
      val write = preCacheSets[k % 2]
      val outputs = PRE_CACHES_OUT.zip(write).toMap() + ("embeds" to preEmbedsOut!!)
      if (k == 0) {
        preFirstMelIn!!.writeFloat(melOutput)
        preModel.run(mapOf("mel" to preFirstMelIn), outputs, SIG_PRE_FIRST)
      } else {
        val read = preCacheSets[(k - 1) % 2]
        preMelIn!!.writeFloat(melOutput)
        preModel.run(mapOf("mel" to preMelIn) + PRE_CACHES.zip(read).toMap(), outputs, SIG_PRE)
      }
      // The conformer may run on another accelerator: copy the embeddings rather than share.
      convIn!!.writeFloat(preEmbedsOut.readFloat())
    }
    val t2 = System.nanoTime()

    negMaskIn.writeFloat(plan.negMask(k))
    val inputs = HashMap<String, TensorBuffer>()
    val outputs = HashMap<String, TensorBuffer>()
    val (readSet, writeSet) =
      if (swapCaches && k % 2 == 1) Pair(cacheOut, cacheIn) else Pair(cacheIn, cacheOut)
    cacheNames.forEachIndexed { i, name -> inputs[name] = readSet[i] }
    cacheOutNames.forEachIndexed { i, name -> outputs[name] = writeSet[i] }
    inputs["neg_mask"] = negMaskIn
    inputs["one_hot"] = oneHotIn
    if (fused) {
      inputs["mel"] = fusedMelIn!!
      inputs["pre_m0"] = fusedMask0!!
      inputs["pre_m1"] = fusedMask1!!
    } else {
      inputs["x"] = convIn!!
    }
    outputs["enc_proj"] = encOut
    conformer.run(inputs, outputs, signature)
    val encoded = encOut.readFloat()
    if (!swapCaches) {
      cacheOut.forEachIndexed { i, buffer -> cacheIn[i].writeFloat(buffer.readFloat()) }
    }
    val t3 = System.nanoTime()

    val emitted = decoder.decodeChunk(encoded, plan.framesPerChunk, k * plan.framesPerChunk)
    tokens.addAll(emitted)
    val t4 = System.nanoTime()
    nextChunk++
    return StreamingChunkResult(
      index = k,
      tokens = emitted,
      chunkMs = ms(t0, t4),
      melMs = ms(t0, t1),
      preMs = ms(t1, t2),
      conformerMs = ms(t2, t3),
      decodeMs = ms(t3, t4),
    )
  }

  override fun close() {
    mel.close()
    pre?.close()
    conformer.close()
    decoderModel.close()
    env.close()
  }

  companion object {
    const val FILE_MEL = "nemotron_asr_mel.tflite"
    const val FILE_PRE = "nemotron_asr_pre.tflite"
    const val FILE_CONFORMER_CPU = "nemotron_asr_conformer_f16_cpu.tflite"
    const val FILE_CONFORMER_GPU = "nemotron_asr_conformer_f16.tflite"
    const val FILE_CONFORMER_NPU = "nemotron_asr_conformer_pre_f16.tflite"
    const val FILE_DECODER_I8 = "nemotron_asr_decoder_i8.tflite"
    const val FILE_DECODER_F32 = "nemotron_asr_decoder_f32.tflite"

    /** The model files each backend loads (the card's "Take" sets). */
    fun filesFor(backend: Accelerator): List<String> =
      when (backend) {
        Accelerator.NPU -> listOf(FILE_MEL, FILE_CONFORMER_NPU, FILE_DECODER_I8)
        Accelerator.GPU -> listOf(FILE_MEL, FILE_PRE, FILE_CONFORMER_GPU, FILE_DECODER_F32)
        else -> listOf(FILE_MEL, FILE_PRE, FILE_CONFORMER_CPU, FILE_DECODER_I8)
      }

    const val BLANK_ID = 13087
    const val MAX_SYMBOLS_PER_FRAME = 10
    const val NUM_PROMPTS = 128
    const val SAMPLING_RATE = 16000
    private const val MEL_BINS = 128
    private const val TAG = "NemotronStreaming"
    /** The Qualcomm libraries the NPU form needs: the compiler plugin (JIT) and the dispatch. */
    private val NPU_LIBRARIES =
      listOf("libLiteRtCompilerPlugin_Qualcomm.so", "libLiteRtDispatch_Qualcomm.so")
    private const val NUM_THREADS = 4
    /** XNNPACK's default flags (3) with FORCE_FP16 (4): float16 arithmetic in the CPU conformer. */
    private const val XNNPACK_FLAGS_FP16 = 7

    // The fused graph's pre-encoder row masks: 16 and 8 rows, the first 3 and 1 zero at chunk 0.
    private const val FUSED_M0_ROWS = 16
    private const val FUSED_M0_ZERO_ROWS = 3
    private const val FUSED_M1_ROWS = 8
    private const val FUSED_M1_ZERO_ROWS = 1

    private const val SIG_MEL_FIRST = "mel_first"
    private const val SIG_MEL = "mel"
    private const val SIG_PRE_FIRST = "pre_first"
    private const val SIG_PRE = "pre"
    private const val SIG_CONFORMER = "conformer"
    private const val SIG_CONFORMER_PRE = "conformer_pre"
    private const val SIG_PREDICT = "predict"
    private const val SIG_JOINT = "joint"
    private val PRE_CACHES = listOf("cache0", "cache1", "cache2")
    private val PRE_CACHES_OUT = listOf("cache0_out", "cache1_out", "cache2_out")
    private val CONFORMER_CACHES = listOf("k_cache", "v_cache", "conv_cache")
    private val CONFORMER_CACHES_OUT = listOf("k_out", "v_out", "conv_out")

    private fun cpuOptions(xnnPackFlags: Int? = null) =
      CompiledModel.Options(setOf(Accelerator.CPU)).apply {
        cpuOptions = CompiledModel.CpuOptions(NUM_THREADS, xnnPackFlags, null)
      }

    private fun gpuOptions() =
      CompiledModel.Options(setOf(Accelerator.GPU)).apply {
        // The f16 conformer rescales its LayerNorm inputs so that float16 arithmetic does not
        // overflow.
        gpuOptions = CompiledModel.GpuOptions(precision = CompiledModel.GpuOptions.Precision.FP16)
      }

    private fun npuOptions() =
      CompiledModel.Options(setOf(Accelerator.NPU, Accelerator.CPU)).apply {
        // Qualcomm options only: with a CPU option set next to them, LiteRT 2.3.0 often compiled
        // this graph again at app start instead of reading it from the compile cache (the cache
        // entry's name changed between starts, and the cache keeps one entry per model).
        // Every op of this graph runs on the NPU.
        qualcommOptions =
          CompiledModel.QualcommOptions(
            htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.BURST
          )
      }

    private fun rowMask(rows: Int, zeroRows: Int) =
      FloatArray(rows) { if (it < zeroRows) 0f else 1f }

    private fun ms(from: Long, to: Long) = (to - from) / 1e6
  }
}
