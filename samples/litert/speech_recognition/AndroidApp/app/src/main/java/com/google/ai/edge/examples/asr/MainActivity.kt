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

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Color
import android.graphics.Rect
import android.media.MediaPlayer
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.text.SpannableStringBuilder
import android.text.style.ForegroundColorSpan
import android.view.View
import android.widget.ArrayAdapter
import android.widget.ScrollView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.google.ai.edge.examples.asr.databinding.ActivityMainBinding
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.NpuCompatibilityChecker
import java.io.File
import java.io.InputStream
import java.util.Locale
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.yield

class MainActivity : AppCompatActivity() {
  private lateinit var binding: ActivityMainBinding
  private lateinit var modelMetadataManager: ModelMetadataManager

  private var selectedAudioUri: Uri? = null

  // Note that these 2 objects are accessed on the IO thread only.
  private var audioPreprocessor: AudioPreprocessor? = null
  private var speechRecognizer: SpeechRecognizer? = null
  private var tokenizer: Tokenizer? = null
  private var modelInputInterval: Duration = 0.seconds

  private var mediaPlayer: MediaPlayer? = null
  private var playbackJob: Job? = null
  private var loadJob: Job? = null

  private var recordingJob: Job? = null
  private val isRecording
    get() = recordingJob != null || liveMicJob != null

  // A streaming model (model_metadata.json entries with "streamingRepo"), accessed on the main
  // thread; its model calls run on a thread of its own (NemotronStreaming).
  private var streaming: NemotronStreaming? = null
  /** The file or microphone stream in progress. */
  private var streamJob: Job? = null
  /** The microphone reader of a live stream; cancelling it ends the stream after its last chunk. */
  private var liveMicJob: Job? = null
  private var exampleSelected = false
  private var locale = NemotronStreaming.DEFAULT_LOCALE
  /** The run being recorded by the recording tool (handleAutoplay), if any. */
  private var runRecorder: StreamingRunRecorder? = null
  /** Whether the recording tool writes a line per chunk (live runs). */
  private var recordChunkLines = false
  private var isAutoplay = false
  private var lastLoadError: String? = null
  private val shownChunkMs = mutableListOf<Double>()
  /**
   * Goes up at every model or backend pick. A stream keeps the value it began with, so an update it
   * posts after the pick cancelled it (its model already gone) is not shown.
   */
  @Volatile private var pipelineGeneration = 0

  private val requestPermissionLauncher =
    registerForActivityResult(
      androidx.activity.result.contract.ActivityResultContracts.RequestPermission()
    ) { isGranted ->
      if (isGranted) {
        toggleRecording()
      } else {
        Toast.makeText(this, "Microphone permission denied", Toast.LENGTH_SHORT).show()
      }
    }

  private val pickAudioLauncher =
    registerForActivityResult(
      androidx.activity.result.contract.ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
      if (uri != null) {
        selectedAudioUri = uri
        exampleSelected = false
        binding.contentMain.exampleScript.visibility = View.GONE
        val fileName = getFileName(uri)
        binding.contentMain.selectedAudioName.text = fileName
        prepareMediaPlayer(uri)
        Toast.makeText(this, "Audio selected: $fileName", Toast.LENGTH_SHORT).show()
      } else {
        Toast.makeText(this, "No audio selected", Toast.LENGTH_SHORT).show()
      }
    }

  private fun hasRecordAudioPermission() =
    androidx.core.content.ContextCompat.checkSelfPermission(
      this,
      android.Manifest.permission.RECORD_AUDIO,
    ) == android.content.pm.PackageManager.PERMISSION_GRANTED

  private fun getFileName(uri: Uri): String {
    contentResolver.query(uri, null, null, null, null)?.use { cursor ->
      val nameIndex = cursor.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
      if (nameIndex != -1 && cursor.moveToFirst()) {
        return@getFileName cursor.getString(nameIndex)
      }
    }
    return uri.lastPathSegment ?: "Selected Audio"
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)

    binding = ActivityMainBinding.inflate(layoutInflater)
    setContentView(binding.root)

    // Disable buttons until model is ready
    binding.contentMain.transcribeButton.isEnabled = false

    binding.contentMain.selectAudioButton.setOnClickListener { openAudioFilePicker() }
    binding.contentMain.recordAudioButton.setOnClickListener {
      if (hasRecordAudioPermission()) {
        toggleRecording()
      } else {
        requestPermissionLauncher.launch(android.Manifest.permission.RECORD_AUDIO)
      }
    }
    binding.contentMain.transcribeButton.setOnClickListener { startTranscription() }
    binding.contentMain.copyButton.setOnClickListener { copyToClipboard() }
    binding.contentMain.clearButton.setOnClickListener { clearTranscription() }

    val metadataJson = assets.open(MODEL_METADATA_PATH).bufferedReader().use { it.readText() }
    modelMetadataManager = ModelMetadataManager(metadataJson)

    val modelOptions = modelMetadataManager.getAvailableModels()
    val modelAdapter = ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, modelOptions)
    binding.contentMain.modelSelector.setAdapter(modelAdapter)
    binding.contentMain.modelSelector.setOnItemClickListener { _, _, _, _ -> preparePipeline() }

    val npuString = getString(if (hasTpu()) R.string.tpu else R.string.npu)
    val backendOptions = listOf(getString(R.string.cpu), getString(R.string.gpu), npuString)
    val backendAdapter =
      ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, backendOptions)
    binding.contentMain.backendSelector.setAdapter(backendAdapter)
    binding.contentMain.backendSelector.setOnItemClickListener { _, _, _, _ -> preparePipeline() }

    binding.contentMain.exampleAudioButton.setOnClickListener { selectExample() }
    binding.contentMain.languageSelector.setOnItemClickListener { _, _, _, _ ->
      locale = binding.contentMain.languageSelector.text.toString()
    }

    setupPlayerListeners()
    handleAutoplay(intent)
  }

  private fun getAcceleratorSelected(accelerator: String): Accelerator {
    when (accelerator) {
      getString(R.string.gpu) -> return Accelerator.GPU
      getString(R.string.npu) -> return Accelerator.NPU
      getString(R.string.tpu) -> return Accelerator.NPU
      else -> return Accelerator.CPU
    }
  }

  private fun setupPlayerListeners() {
    binding.contentMain.playPauseButton.setOnClickListener { togglePlayback() }

    binding.contentMain.audioSlider.addOnChangeListener { _, value, fromUser ->
      if (fromUser) {
        mediaPlayer?.seekTo(value.toInt())
        binding.contentMain.currentTime.text = formatTime(value.toInt())
      }
    }
  }

  private fun prepareMediaPlayer(uri: Uri) {
    mediaPlayer?.release()
    mediaPlayer =
      MediaPlayer().apply {
        setDataSource(applicationContext, uri)
        prepare()
        binding.contentMain.totalTime.text = formatTime(duration)
        binding.contentMain.audioSlider.valueTo = duration.toFloat()
        binding.contentMain.audioSlider.value = 0f
        binding.contentMain.playerLayout.visibility = View.VISIBLE
      }
    binding.contentMain.playPauseButton.setImageResource(android.R.drawable.ic_media_play)
  }

  private fun togglePlayback() {
    val player = mediaPlayer ?: return
    if (player.isPlaying) {
      player.pause()
      binding.contentMain.playPauseButton.setImageResource(android.R.drawable.ic_media_play)
      stopPlaybackUpdates()
    } else {
      player.start()
      binding.contentMain.playPauseButton.setImageResource(android.R.drawable.ic_media_pause)
      startPlaybackUpdates()
    }
  }

  private fun startPlaybackUpdates() {
    playbackJob?.cancel()
    playbackJob = lifecycleScope.launch {
      // isActive ensures the loop stops immediately if the job is cancelled
      while (isActive) {
        val player = mediaPlayer ?: break // Exit loop if player is released
        if (player.isPlaying) {
          binding.contentMain.audioSlider.value = player.currentPosition.toFloat()
          binding.contentMain.currentTime.text = formatTime(player.currentPosition)
        }
        delay(100)
      }
    }
  }

  private fun stopPlaybackUpdates() {
    playbackJob?.cancel()
  }

  private fun formatTime(ms: Int): String {
    val minutes = (ms / 1000) / 60
    val seconds = (ms / 1000) % 60
    return String.format(Locale.ENGLISH, "%02d:%02d", minutes, seconds)
  }

  private fun resetPipeline() {
    audioPreprocessor?.close()
    audioPreprocessor = null
    speechRecognizer?.close()
    speechRecognizer = null
    tokenizer?.close()
    tokenizer = null
  }

  private fun preparePipeline() {
    setModelLoadingState(true)

    // Prevent multiple concurrent initializations
    val previousLoad = loadJob
    previousLoad?.cancel()

    // A stream in progress uses the loaded streaming model: stop it before the model goes.
    liveMicJob?.cancel()
    val previousStream = streamJob
    previousStream?.cancel()
    pipelineGeneration++
    // Chunk times on screen belong to the stream that just stopped.
    if (shownChunkMs.isNotEmpty()) {
      shownChunkMs.clear()
      binding.contentMain.transcriptionStats.visibility = View.GONE
    }
    val previousStreaming = streaming
    streaming = null
    // A load error in the result card belongs to the load that failed.
    if (lastLoadError != null &&
      binding.contentMain.transcriptionText.text.toString() == lastLoadError) {
      binding.contentMain.transcriptionText.text = getString(R.string.transcription_placeholder)
    }
    lastLoadError = null
    binding.contentMain.languageSelectorLayout.visibility = View.GONE
    binding.contentMain.exampleAudioButton.visibility = View.GONE

    val modelKey = binding.contentMain.modelSelector.text.toString()
    val accelerator = getAcceleratorSelected(binding.contentMain.backendSelector.text.toString())

    // Load the model, heavy resources, on the IO thread.
    loadJob =
      lifecycleScope.launch(Dispatchers.IO) {
        previousLoad?.join()
        previousStream?.join()
        previousStreaming?.shutdown()
        resetPipeline()

        var streamingLoad = false
        try {
          val modelConfig = modelMetadataManager.getModelConfig(modelKey)
          if (modelConfig.streamingRepo.isNotEmpty()) {
            streamingLoad = true
            loadStreaming(modelKey, modelConfig, accelerator)
            return@launch
          }
          audioPreprocessor =
            if (modelConfig.logMelSpectro != null) {
              MelSpectroProcessor(SAMPLING_RATE, modelConfig.logMelSpectro)
            } else {
              DummyAudioProcessor()
            }
          tokenizer = HuggingfaceTokenizer(applicationContext, modelConfig)
          val decoderFactory: (CompiledModel, ModelConfig) -> LiteRtRunner.Decoder =
            when {
              modelKey.contains("-ctc-") -> { _, _ ->
                CtcDecoder(tokenizer!!.vocabSize)
              }
              modelKey.contains("-tdt") -> { model, config ->
                TdtDecoder(model, config)
              }
              else -> { model, config ->
                LiteRtRunner.DefaultDecoder(model, config)
              }
            }
          speechRecognizer =
            if (modelConfig.windowSeconds.isNotEmpty()) {
              BucketedTdtRunner(this@MainActivity, modelConfig, accelerator)
            } else {
              LiteRtRunner(this@MainActivity, modelConfig, accelerator, decoderFactory)
            }
          modelInputInterval = modelConfig.inputMilliseconds.milliseconds

          // Update UI on the main thread
          withContext(Dispatchers.Main) {
            setModelLoadingState(false)
            Toast.makeText(this@MainActivity, "$modelKey ready", Toast.LENGTH_SHORT).show()
          }
        } catch (e: CancellationException) {
          resetPipeline()
          throw e
        } catch (e: Exception) {
          resetPipeline()
          withContext(Dispatchers.Main) {
            setModelLoadingState(false)
            val errorMessage =
              if (streamingLoad) {
                streamingLoadErrorMessage(e, accelerator)
              } else {
                getString(R.string.error_loading_model, e.message)
              }
            lastLoadError = errorMessage
            binding.contentMain.transcribeButton.text = errorMessage
            Toast.makeText(this@MainActivity, errorMessage, Toast.LENGTH_LONG).show()
            if (streamingLoad) {
              showLoadErrorInResult(errorMessage)
            }
          }
          e.printStackTrace()
        }
      }
  }

  /** Why a streaming model did not load: a cut download, a refused backend, the rest. */
  private fun streamingLoadErrorMessage(e: Exception, accelerator: Accelerator): String =
    when {
      e is java.io.IOException -> getString(R.string.download_failed, e.message)
      e is UnsupportedOperationException -> e.message ?: e.toString()
      e is com.google.ai.edge.litert.LiteRtException && accelerator != Accelerator.CPU ->
        getString(R.string.streaming_backend_failed, accelerator.name, e.message)
      else -> getString(R.string.error_loading_model, e.message)
    }

  /**
   * Loads a streaming model: downloads the files of [accelerator] that are missing (the label shows
   * the progress), then creates its graphs once.
   */
  private suspend fun loadStreaming(
    modelKey: String,
    modelConfig: ModelConfig,
    accelerator: Accelerator,
  ) = coroutineScope {
    if (accelerator == Accelerator.NPU && !NpuCompatibilityChecker.Qualcomm.isDeviceSupported()) {
      throw UnsupportedOperationException(getString(R.string.streaming_npu_qualcomm_only))
    }
    var lastPost = 0L
    val loaded =
      NemotronStreaming.load(
        applicationContext,
        modelConfig,
        accelerator,
        progress = { name, fileBytes, fileTotal, _, _ ->
          val now = SystemClock.elapsedRealtime()
          if (now - lastPost >= PROGRESS_INTERVAL_MS || fileBytes == fileTotal) {
            lastPost = now
            val label =
              getString(
                R.string.downloading,
                name,
                HubFileDownloader.mb(fileBytes),
                HubFileDownloader.mb(fileTotal),
              )
            launch(Dispatchers.Main) { binding.contentMain.longOperationLabel.text = label }
          }
        },
        isCancelled = { !isActive },
      )
    if (!isActive) {
      // The user picked another model or backend while this one loaded.
      loaded.shutdown()
      return@coroutineScope
    }
    withContext(Dispatchers.Main) {
      streaming = loaded
      showLanguages(loaded.prompts)
      binding.contentMain.exampleAudioButton.visibility = View.VISIBLE
      setModelLoadingState(false)
      Toast.makeText(this@MainActivity, "$modelKey ready", Toast.LENGTH_SHORT).show()
    }
  }

  private fun showLanguages(prompts: Map<String, Int>) {
    val locales = prompts.keys.toList()
    if (locale !in prompts) {
      locale = NemotronStreaming.DEFAULT_LOCALE
    }
    binding.contentMain.languageSelector.setAdapter(
      ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, locales)
    )
    binding.contentMain.languageSelector.setText(locale, false)
    binding.contentMain.languageSelectorLayout.visibility = View.VISIBLE
  }

  private fun promptIdOf(model: NemotronStreaming, locale: String = this.locale): Int =
    model.prompts[locale]
      ?: throw IllegalArgumentException("The model has no language prompt for $locale")

  private fun selectExample() {
    exampleSelected = true
    selectedAudioUri = null
    binding.contentMain.selectedAudioName.text = getString(R.string.example_selected)
    binding.contentMain.exampleScript.visibility = View.VISIBLE
    mediaPlayer?.release()
    mediaPlayer =
      MediaPlayer().apply {
        assets.openFd(EXAMPLE_ASSET).use {
          setDataSource(it.fileDescriptor, it.startOffset, it.length)
        }
        prepare()
        binding.contentMain.totalTime.text = formatTime(duration)
        binding.contentMain.audioSlider.valueTo = duration.toFloat()
        binding.contentMain.audioSlider.value = 0f
        binding.contentMain.playerLayout.visibility = View.VISIBLE
      }
    binding.contentMain.playPauseButton.setImageResource(android.R.drawable.ic_media_play)
  }

  /** The result of streaming one file: what was read, what the model gave, and how long it took. */
  private class FileStream(
    val audio: WavAudio,
    val utterance: StreamingUtterance,
    val updates: List<StreamingUpdate>,
    val seconds: Double,
  )

  /** Streams the selected WAV file or the example through the streaming model (Transcribe). */
  private fun startStreamingFile() {
    val model = streaming ?: return
    val uri = selectedAudioUri
    val open: () -> InputStream =
      when {
        exampleSelected -> { -> assets.open(EXAMPLE_ASSET) }
        uri != null -> { ->
            contentResolver.openInputStream(uri)
              ?: throw java.io.FileNotFoundException("Could not open the audio file")
          }
        else -> {
          Toast.makeText(this, getString(R.string.pick_audio_first), Toast.LENGTH_SHORT).show()
          return
        }
      }
    val label = binding.contentMain.selectedAudioName.text.toString()
    val previous = streamJob
    beginStream(getString(R.string.transcribing))
    streamJob =
      lifecycleScope.launch {
        previous?.cancelAndJoin()
        try {
          val result = streamFile(model, open)
          runRecorder?.utterance(
            mapOf(
              "source" to label,
              "format" to result.audio.sourceFormat,
              "seconds" to result.seconds,
            ),
            result.utterance,
            result.updates,
            withTexts = true,
          )
        } catch (e: CancellationException) {
          throw e
        } catch (e: Exception) {
          Log.e(TAG, "Streaming a file failed", e)
          showStreamError(e.message ?: e.toString())
        } finally {
          endStream()
        }
      }
  }

  /** Reads a WAV file and streams it through [model], showing the text after every chunk. */
  private suspend fun streamFile(
    model: NemotronStreaming,
    open: () -> InputStream,
    promptId: Int = promptIdOf(model),
  ): FileStream {
    val generation = pipelineGeneration
    val backend = model.backend.name
    val audio = withContext(Dispatchers.IO) { open().use { WavReader.read(it, SAMPLING_RATE) } }
    val updates = mutableListOf<StreamingUpdate>()
    val start = System.nanoTime()
    val utterance =
      model.transcribe(audio.samples, promptId) { update ->
        updates.add(update)
        postStreamUpdate(update, generation, backend)
      }
    val seconds = (System.nanoTime() - start) / 1e9
    val audioSeconds = audio.samples.size / SAMPLING_RATE.toDouble()
    val stats =
      getString(
        R.string.streaming_file_stats,
        audioSeconds,
        seconds,
        audioSeconds / seconds,
        utterance.chunks.size,
      )
    Log.i(TAG, stats)
    withContext(Dispatchers.Main) { binding.contentMain.longOperationLabel.text = stats }
    return FileStream(audio, utterance, updates, seconds)
  }

  /** Starts a live stream: microphone audio in 320 ms pieces, the text growing every chunk. */
  private fun startLiveStreaming() {
    val model = streaming ?: return
    val promptId =
      try {
        promptIdOf(model)
      } catch (e: IllegalArgumentException) {
        showStreamError(e.message ?: e.toString())
        return
      }
    val previous = streamJob
    val pieces = Channel<FloatArray>(Channel.UNLIMITED)
    val micJob =
      lifecycleScope.launch(Dispatchers.IO) {
        try {
          StreamingMicrophone().read(keepGoing = { isActive }) { pieces.trySend(it) }
          pieces.close()
        } catch (e: Exception) {
          // The consumer reports it: the stream ends with this error.
          pieces.close(e)
        }
      }
    liveMicJob = micJob
    binding.contentMain.recordAudioButton.text = getString(R.string.stop_recording)
    binding.contentMain.recordAudioButton.setIconResource(android.R.drawable.ic_media_pause)
    val generation = pipelineGeneration
    val backend = model.backend.name
    beginStream(getString(R.string.listening))
    Log.i(TAG, "Live stream started on ${model.backend}")
    streamJob =
      lifecycleScope.launch {
        previous?.cancelAndJoin()
        try {
          val utterance =
            model.transcribeLive(pieces, promptId) { postStreamUpdate(it, generation, backend) }
          Log.i(TAG, "Live stream ended after ${utterance.chunks.size} chunks")
          runRecorder?.summary(
            mapOf(
              "live_chunks" to utterance.chunks.size,
              "samples" to utterance.numSamples,
              "chunk_ms_p50" to
                StreamingRunRecorder.percentile(utterance.chunks.map { it.chunkMs }, 50.0),
              "chunk_ms_p90" to
                StreamingRunRecorder.percentile(utterance.chunks.map { it.chunkMs }, 90.0),
              "tok" to utterance.tokens.map { it.id },
              "text" to utterance.text,
            )
          )
        } catch (e: CancellationException) {
          throw e
        } catch (e: Exception) {
          Log.e(TAG, "Live streaming failed", e)
          showStreamError(getString(R.string.microphone_failed, e.message ?: e.toString()))
        } finally {
          micJob.cancel()
          if (liveMicJob === micJob) {
            liveMicJob = null
          }
          binding.contentMain.recordAudioButton.text = getString(R.string.start_recording)
          binding.contentMain.recordAudioButton.setIconResource(android.R.drawable.ic_btn_speak_now)
          endStream()
        }
      }
  }

  /** Stops the microphone; the stream decodes its last chunks, then ends. */
  private fun stopLiveStreaming() {
    liveMicJob?.cancel()
    binding.contentMain.recordAudioButton.isEnabled = false
  }

  private fun beginStream(label: String) {
    shownChunkMs.clear()
    binding.contentMain.transcriptionText.text = ""
    binding.contentMain.transcriptionStats.visibility = View.GONE
    window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    setLongOperationState(inProgress = true, label = label)
    binding.contentMain.exampleAudioButton.isEnabled = false
    showResultCard()
  }

  private fun endStream() {
    if (!isAutoplay) {
      window.clearFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }
    binding.contentMain.exampleAudioButton.isEnabled = true
    // A stream stopped by a model or backend switch: the loading state stays on screen.
    if (loadJob?.isActive == true) return
    val label = binding.contentMain.longOperationLabel.text.toString()
    setLongOperationState(inProgress = false)
    // Keep the file's speed line on screen.
    if (label.isNotEmpty() && label != getString(R.string.transcribing) &&
      label != getString(R.string.listening)) {
      binding.contentMain.longOperationLabel.text = label
      binding.contentMain.longOperationLabel.visibility = View.VISIBLE
    }
  }

  private fun showStreamError(message: String) {
    runOnUiThread {
      binding.contentMain.transcriptionStats.text = message
      binding.contentMain.transcriptionStats.visibility = View.VISIBLE
      Toast.makeText(this, message, Toast.LENGTH_LONG).show()
    }
  }

  /**
   * Shows why a streaming model did not load in the result card too: the Transcribe button cuts a
   * long message.
   */
  private fun showLoadErrorInResult(message: String) {
    binding.contentMain.transcriptionStats.visibility = View.GONE
    binding.contentMain.transcriptionText.text = message
    showResultCard()
  }

  /**
   * Scrolls the screen as far as needed to show the whole result card, which starts below the
   * other cards on a short screen.
   */
  private fun showResultCard() {
    val card = binding.contentMain.transcriptionCard
    // Posted, so that it runs after the layout pass the text and visibility changes asked for.
    card.post { card.requestRectangleOnScreen(Rect(0, 0, card.width, card.height)) }
  }

  /**
   * Shows the text after a chunk, with the chunk times measured in this app on [backend]; nothing
   * when a model or backend pick came after the stream began ([generation]). Any thread.
   */
  private fun postStreamUpdate(update: StreamingUpdate, generation: Int, backend: String) {
    runOnUiThread {
      if (generation != pipelineGeneration) return@runOnUiThread
      binding.contentMain.transcriptionText.text = update.text
      shownChunkMs.add(update.chunk.chunkMs)
      binding.contentMain.transcriptionStats.text =
        getString(
          R.string.streaming_stats,
          backend,
          update.chunk.chunkMs,
          StreamingRunRecorder.percentile(shownChunkMs, 50.0),
          StreamingRunRecorder.percentile(shownChunkMs, 90.0),
          shownChunkMs.size,
        )
      binding.contentMain.transcriptionStats.visibility = View.VISIBLE
      // The chunk line of the first chunk makes the card taller: keep its end on screen.
      if (shownChunkMs.size == 1) {
        showResultCard()
      }
      if (recordChunkLines) {
        runRecorder?.chunk(update, SystemClock.elapsedRealtimeNanos())
      }
      // The newest text at the bottom of the box. scrollTo moves the box
      // alone: fullScroll(FOCUS_DOWN) on a box whose text is still shorter than the box hands its
      // move on to the screen, which then scrolls back to the top and away from the result card.
      val box = binding.contentMain.transcriptionScrollView
      box.post { box.scrollTo(0, box.getChildAt(0).height) }
    }
  }

  private fun setModelLoadingState(isLoading: Boolean) {
    val transcribeButton = binding.contentMain.transcribeButton
    transcribeButton.isEnabled = !isLoading
    if (isLoading) {
      val modelKey = binding.contentMain.modelSelector.text.toString()
      setLongOperationState(inProgress = true, label = getString(R.string.loading_model, modelKey))
    } else {
      transcribeButton.text = getString(R.string.transcribe)
      setLongOperationState(inProgress = false)
    }
  }

  private fun openAudioFilePicker() {
    try {
      pickAudioLauncher.launch("audio/*")
    } catch (e: Exception) {
      Toast.makeText(this, e.localizedMessage, Toast.LENGTH_SHORT).show()
    }
  }

  private fun startTranscription() {
    if (streaming != null) {
      startStreamingFile()
      return
    }
    val uri = selectedAudioUri
    if (uri == null) {
      Toast.makeText(this, "Please select an audio file first.", Toast.LENGTH_SHORT).show()
      return
    }

    binding.contentMain.transcriptionText.text = ""
    binding.contentMain.transcriptionStats.visibility = View.GONE
    setLongOperationState(inProgress = true, label = getString(R.string.transcribing))
    val audioMilliseconds = mediaPlayer?.duration ?: 0

    lifecycleScope.launch(Dispatchers.IO) {
      if (speechRecognizer == null) {
        withContext(Dispatchers.Main) {
          Toast.makeText(this@MainActivity, "Model not ready yet.", Toast.LENGTH_SHORT).show()
          setLongOperationState(inProgress = false)
        }
        return@launch // Exit the coroutine early
      }

      val startNanos = System.nanoTime()
      processFileAudio(uri)
      val elapsedSeconds = (System.nanoTime() - startNanos) / 1e9

      withContext(Dispatchers.Main) {
        setLongOperationState(inProgress = false)
        showTranscriptionStats(audioMilliseconds / 1000.0, elapsedSeconds)
      }
    }
  }

  /** Shows how long the transcription of the audio file took, and the real-time factor. */
  private fun showTranscriptionStats(audioSeconds: Double, elapsedSeconds: Double) {
    val stats =
      getString(
        R.string.transcription_stats,
        audioSeconds,
        elapsedSeconds,
        audioSeconds / elapsedSeconds,
      )
    Log.i(TAG, stats)
    binding.contentMain.transcriptionStats.text = stats
    binding.contentMain.transcriptionStats.visibility = View.VISIBLE
  }

  private fun setLongOperationState(inProgress: Boolean, label: String = "") {
    val visibility = if (inProgress) View.VISIBLE else View.GONE
    binding.contentMain.longOperationProgress.visibility = visibility
    binding.contentMain.longOperationLabel.text = label
    binding.contentMain.longOperationLabel.visibility = visibility
    binding.contentMain.transcribeButton.isEnabled = !inProgress
    binding.contentMain.selectAudioButton.isEnabled = !inProgress
    binding.contentMain.recordAudioButton.isEnabled = !inProgress || isRecording
    if (inProgress) {
      binding.contentMain.playerLayout.visibility = View.GONE
    } else if (selectedAudioUri != null) {
      binding.contentMain.playerLayout.visibility = View.VISIBLE
    }
  }

  private fun toggleRecording() {
    if (liveMicJob != null) {
      stopLiveStreaming()
      return
    }
    if (streaming != null && recordingJob == null) {
      startLiveStreaming()
      return
    }
    if (isRecording) {
      stopRecording()
    } else {
      startRecording()
    }
  }

  private fun startRecording() {
    binding.contentMain.recordAudioButton.text = getString(R.string.stop_recording)
    binding.contentMain.recordAudioButton.setIconResource(android.R.drawable.ic_media_pause)
    binding.contentMain.transcriptionText.text = ""

    recordingJob =
      lifecycleScope.launch(Dispatchers.IO) {
        if (speechRecognizer == null || audioPreprocessor == null || tokenizer == null) {
          withContext(Dispatchers.Main) {
            Toast.makeText(this@MainActivity, "Model not ready yet.", Toast.LENGTH_SHORT).show()
            stopRecording()
          }
          return@launch
        }

        try {
          val audioInterval = LIVE_AUDIO_CHUNK_INTERVAL.coerceAtMost(modelInputInterval)
          val audioOverlap = audioInterval - LIVE_AUDIO_CHUNK_SLIDING_INTERVAL
          MicrophoneAudioSource(SAMPLING_RATE, audioInterval, audioOverlap).use { audioSource ->
            transcribeAudio(
              audioSource,
              (audioOverlap / audioInterval).toFloat(),
              LIVE_MAX_LEVENSHTEIN_DISTANCE,
            )
          }
        } catch (e: CancellationException) {
          // Handled silently
        } catch (e: Exception) {
          e.printStackTrace()
          withContext(Dispatchers.Main) {
            Toast.makeText(this@MainActivity, "Recording error: ${e.message}", Toast.LENGTH_LONG)
              .show()
            stopRecording()
          }
        }
      }

    setLongOperationState(inProgress = true, label = getString(R.string.transcribing))
  }

  private fun stopRecording() {
    recordingJob?.cancel()
    recordingJob = null
    binding.contentMain.recordAudioButton.text = getString(R.string.start_recording)
    binding.contentMain.recordAudioButton.setIconResource(android.R.drawable.ic_btn_speak_now)
    setLongOperationState(inProgress = false)

    // Remove the gray span from any remaining unconfirmed text to finalize it
    val currentText = binding.contentMain.transcriptionText.text.toString()
    binding.contentMain.transcriptionText.text = currentText
  }

  private suspend fun transcribeAudio(
    audioSource: AudioSource,
    overlapRatio: Float,
    maxLevenshteinDistance: Int,
  ) {
    val preprocessedChannel = Channel<FloatArray>(Channel.BUFFERED)
    val tokenChannel = Channel<Pair<Int, Int>>(Channel.BUFFERED)
    LevenshteinTokenMerger(
        tokenizer!!,
        overlapRatio,
        maxLevenshteinDistance = maxLevenshteinDistance,
      )
      .use { postprocessor ->
        coroutineScope {
          scheduleAudioPreprocessing(audioSource, audioPreprocessor!!, preprocessedChannel)
          scheduleSpeechRecognition(speechRecognizer!!, preprocessedChannel, tokenChannel)
          scheduleTokenPostprocessing(postprocessor, tokenChannel)
        }
      }
  }

  private fun CoroutineScope.scheduleAudioPreprocessing(
    audioSource: AudioSource,
    audioPreprocessor: AudioPreprocessor,
    preprocessedChannel: Channel<FloatArray>,
  ) =
    launch(Dispatchers.IO) {
      try {
        for (audioChunk in audioSource.getAudioData()) {
          val preprocessed = audioPreprocessor.process(audioChunk)
          preprocessedChannel.send(preprocessed)
          yield()
        }
      } finally {
        preprocessedChannel.close()
      }
    }

  private fun CoroutineScope.scheduleSpeechRecognition(
    speechRecognizer: SpeechRecognizer,
    preprocessedChannel: Channel<FloatArray>,
    tokenChannel: Channel<Pair<Int, Int>>,
  ) =
    launch(Dispatchers.IO) {
      try {
        for (preprocessed in preprocessedChannel) {
          val tokenSequence = speechRecognizer.recognize(preprocessed)
          for ((tokenId, timestamp) in tokenSequence) {
            tokenChannel.send(Pair(tokenId, timestamp))
            if (tokenId == SpeechRecognizer.END_OF_SEQUENCE) break
          }
          yield()
        }
      } finally {
        tokenChannel.close()
      }
    }

  private fun CoroutineScope.scheduleTokenPostprocessing(
    postprocessor: Postprocessor,
    tokenChannel: Channel<Pair<Int, Int>>,
  ) =
    launch(Dispatchers.Default) {
      var totalConfirmedText = ""
      for ((tokenId, timestamp) in tokenChannel) {
        val decodedText = postprocessor.decode(tokenId, timestamp)
        if (decodedText != null) {
          val (confirmedText, unconfirmedText) = decodedText
          totalConfirmedText = merge(totalConfirmedText, confirmedText)
          withContext(Dispatchers.Main) {
            updateTranscriptionUI(totalConfirmedText, unconfirmedText)
          }
        }
      }

      // Clear the color of unconfirmed text.
      withContext(Dispatchers.Main) {
        binding.contentMain.transcriptionText.text =
          binding.contentMain.transcriptionText.text.toString()
      }
    }

  private fun updateTranscriptionUI(confirmedText: String, unconfirmedText: String) {
    val spannable = SpannableStringBuilder(confirmedText)
    if (unconfirmedText.isNotEmpty()) {
      if (confirmedText.isNotEmpty()) {
        spannable.append(" ")
      }
      val start = spannable.length
      spannable.append(unconfirmedText)
      spannable.setSpan(
        ForegroundColorSpan(Color.GRAY),
        start,
        spannable.length,
        SpannableStringBuilder.SPAN_EXCLUSIVE_EXCLUSIVE,
      )
    }
    binding.contentMain.transcriptionText.text = spannable
    binding.contentMain.transcriptionScrollView.post {
      binding.contentMain.transcriptionScrollView.fullScroll(ScrollView.FOCUS_DOWN)
    }
  }

  private suspend fun processFileAudio(audioUri: Uri) {
    try {
      contentResolver.openInputStream(audioUri)?.use { inputStream ->
        FileAudioSource(
            inputStream,
            SAMPLING_RATE,
            modelInputInterval,
            FILE_AUDIO_CHUNK_OVERLAP_DURATION,
          )
          .use { audioSource ->
            transcribeAudio(
              audioSource,
              (FILE_AUDIO_CHUNK_OVERLAP_DURATION / modelInputInterval).toFloat(),
              FILE_MAX_LEVENSHTEIN_DISTANCE,
            )
          }
      } ?: throw IllegalArgumentException("Could not open audio file")
      // TODO(b/326662243): Add a visual indicator for completion.
    } catch (e: CancellationException) {
      throw e // Let the coroutine system handle cancellation silently
    } catch (e: Exception) {
      e.printStackTrace()
      withContext(Dispatchers.Main) {
        Toast.makeText(this@MainActivity, "Transcription error: ${e.message}", Toast.LENGTH_LONG)
          .show()
      }
    }
  }

  private fun merge(prev: String, next: String) =
    listOf(prev, next).filter { it.isNotEmpty() }.joinToString(separator = " ")

  private fun copyToClipboard() {
    val text = binding.contentMain.transcriptionText.text.toString()
    if (text.isNotEmpty() && text != getString(R.string.transcription_placeholder)) {
      val clipboard = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
      val clip = ClipData.newPlainText("Transcription", text)
      clipboard.setPrimaryClip(clip)
      Toast.makeText(this, "Copied to clipboard", Toast.LENGTH_SHORT).show()
    }
  }

  private fun clearTranscription() {
    binding.contentMain.transcriptionText.text = getString(R.string.transcription_placeholder)
  }

  override fun onDestroy() {
    super.onDestroy()

    // lifecycleScope is cancelled by now: close the streaming model from a scope of its own, once
    // its stream has ended.
    val mic = liveMicJob
    val stream = streamJob
    val load = loadJob
    val model = streaming
    streaming = null
    cleanupScope.launch {
      mic?.cancel()
      stream?.cancelAndJoin()
      load?.cancelAndJoin()
      model?.shutdown()
    }

    lifecycleScope.launch(Dispatchers.IO) {
      resetPipeline()
      mediaPlayer?.release()
      mediaPlayer = null
    }
  }

  /**
   * The recording and checking tool, started from a computer with adb, e.g.
   * `adb shell am start -S -n com.google.ai.edge.examples.asr/.MainActivity --es autoplay fixtures
   * --es backend cpu --es fixtures s32 --es out cpu_s32`. It picks the model and the backend in
   * the same selectors a finger uses and presses the same buttons (a fixture folder streams each
   * file through the function the Transcribe button runs), then writes a run file (JSON lines) to
   * getExternalFilesDir("runs")/<out>.jsonl and logs "AUTOPLAY done <file>".
   * Extras: autoplay = load | file | fixtures | live; backend = cpu | gpu | npu (default cpu);
   * model (default: the streaming model); lang (default en-US); fixtures = a folder under
   * getExternalFilesDir("fixtures") whose index.tsv lines are "id3 TAB id TAB file TAB locale";
   * wav = a file under getExternalFilesDir("fixtures"), or "example"; seconds = how long the live
   * stream listens; out = the run file's name.
   */
  private fun handleAutoplay(intent: Intent?) {
    val action = intent?.getStringExtra(EXTRA_AUTOPLAY) ?: return
    isAutoplay = true
    // Run on a phone nobody unlocked, in front: a background activity runs on the little cores.
    setShowWhenLocked(true)
    setTurnScreenOn(true)
    window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    val modelKey = intent.getStringExtra("model") ?: STREAMING_MODEL_KEY
    val backend = (intent.getStringExtra("backend") ?: "cpu").uppercase(Locale.ROOT)
    val out = intent.getStringExtra("out") ?: "run_${action}_${backend.lowercase(Locale.ROOT)}"
    intent.getStringExtra("lang")?.let { locale = it }
    val fixtures = getExternalFilesDir("fixtures")
    lifecycleScope.launch {
      val runFile = File(getExternalFilesDir("runs"), "$out.jsonl")
      val recorder = StreamingRunRecorder(runFile)
      runRecorder = recorder
      recordChunkLines = action == "live"
      Log.i(TAG, "AUTOPLAY begin action=$action backend=$backend out=$runFile")
      val loadStart = SystemClock.elapsedRealtimeNanos()
      binding.contentMain.modelSelector.setText(modelKey, false)
      binding.contentMain.backendSelector.setText(backendLabel(backend), false)
      preparePipeline()
      loadJob?.join()
      val model = streaming
      recorder.header(
        mapOf(
          "action" to action,
          "model" to modelKey,
          "backend" to backend,
          "lang" to locale,
          "device" to Build.MODEL,
          "android" to Build.VERSION.RELEASE,
          "load_ms" to (SystemClock.elapsedRealtimeNanos() - loadStart) / 1e6,
          "loaded" to (model != null),
          "error" to lastLoadError,
        )
      )
      try {
        if (model != null) {
          val buttons = binding.contentMain
          when (action) {
            "file" -> {
              val wav = intent.getStringExtra("wav") ?: "example"
              if (wav == "example") {
                buttons.exampleAudioButton.performClick()
              } else {
                selectedAudioUri = Uri.fromFile(File(fixtures, wav))
                exampleSelected = false
                buttons.exampleScript.visibility = View.GONE
                buttons.selectedAudioName.text = wav
              }
              buttons.transcribeButton.performClick()
              streamJob?.join()
            }
            "fixtures" ->
              runFixtures(model, File(fixtures, intent.getStringExtra("fixtures") ?: ""), recorder)
            "live" -> {
              // Start and Stop are the Record button, as for a finger (it asks for the permission).
              buttons.recordAudioButton.performClick()
              delay((intent.getIntExtra("seconds", 30) * 1000).toLong())
              if (liveMicJob != null) {
                buttons.recordAudioButton.performClick()
              }
              streamJob?.join()
            }
          }
        }
      } catch (e: CancellationException) {
        throw e
      } catch (e: Exception) {
        Log.e(TAG, "AUTOPLAY failed", e)
        recorder.summary(mapOf("error" to (e.message ?: e.toString())))
      } finally {
        // Also when the activity goes away mid-run: what was recorded is kept.
        withContext(NonCancellable + Dispatchers.IO) { recorder.save() }
        runRecorder = null
        Log.i(TAG, "AUTOPLAY done $runFile")
      }
    }
  }

  /** Streams every file of a fixture folder's index.tsv as its own utterance. */
  private suspend fun runFixtures(
    model: NemotronStreaming,
    folder: File,
    recorder: StreamingRunRecorder,
  ) {
    val lines = File(folder, "index.tsv").readLines().filter { it.isNotBlank() }
    var done = 0
    for (line in lines) {
      val cols = line.split("\t")
      val file = File(folder, cols[2])
      val promptId = promptIdOf(model, cols.getOrElse(3) { NemotronStreaming.DEFAULT_LOCALE })
      binding.contentMain.selectedAudioName.text = "${cols[0]} ${cols[1]}"
      beginStream(getString(R.string.transcribing))
      try {
        val result = streamFile(model, { file.inputStream() }, promptId)
        recorder.utterance(
          mapOf(
            "fx" to cols[0],
            "id" to cols[1],
            "lang" to cols.getOrNull(3),
            "seconds" to result.seconds,
          ),
          result.utterance,
          result.updates,
          withTexts = false,
        )
        done++
      } finally {
        endStream()
      }
    }
    recorder.summary(mapOf("utterances" to done, "of" to lines.size))
  }

  private fun backendLabel(backend: String): String =
    when (backend) {
      "GPU" -> getString(R.string.gpu)
      "NPU" -> getString(if (hasTpu()) R.string.tpu else R.string.npu)
      else -> getString(R.string.cpu)
    }

  private companion object {
    const val TAG = "MainActivity"
    const val MODEL_METADATA_PATH = "model_metadata.json"
    const val STREAMING_MODEL_KEY = "nemotron-3.5-asr-streaming-0.6b"
    const val EXAMPLE_ASSET = "examples/voicemail_1.wav"
    const val EXTRA_AUTOPLAY = "autoplay"
    const val PROGRESS_INTERVAL_MS = 250L

    /** Closes models after the activity is gone (lifecycleScope is cancelled by then). */
    val cleanupScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    const val SAMPLING_RATE = 16000
    val FILE_AUDIO_CHUNK_OVERLAP_DURATION = 2.seconds
    val LIVE_AUDIO_CHUNK_INTERVAL = 5.seconds
    val LIVE_AUDIO_CHUNK_SLIDING_INTERVAL = 1.seconds

    /** Allow up to N errors in Levenshtein distance for word alignment for the unconfirmed text. */
    const val FILE_MAX_LEVENSHTEIN_DISTANCE = 5
    const val LIVE_MAX_LEVENSHTEIN_DISTANCE = 20

    fun hasTpu() = NpuCompatibilityChecker.GoogleTensor.isDeviceSupported()
  }
}
