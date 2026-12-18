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

import android.content.Context
import android.os.Build
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.CreationExtras
import java.util.concurrent.Executors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.ReceiveChannel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainViewModel private constructor(context: Context) : ViewModel() {
  private data class Take(
    val text: String,
    val voice: Voice,
    val speech: Speech,
  )

  private val worker = Dispatchers.Default.limitedParallelism(1)
  private val player = Executors.newSingleThreadExecutor { task ->
    Thread(task, "Tiny Voca playback")
  }.asCoroutineDispatcher()
  private val alarmSounds = AlarmSoundStore(context.contentResolver)
  private val _uiState = MutableStateFlow(
    UiState(alarmSavingSupported = Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q)
  )
  val uiState: StateFlow<UiState> = _uiState.asStateFlow()

  // The worker owns the model and pipeline. The main thread owns requests and replay state.
  private var model: TinyVocaModel? = null
  private lateinit var pipeline: SpeechPipeline
  private var request: Job? = null
  private var lastTake: Take? = null

  init {
    viewModelScope.launch {
      try {
        withContext(worker) {
          val frontend = loadFrontend(context.assets)
          val loaded = TinyVocaModel.load(context.assets)
          model = loaded
          pipeline = SpeechPipeline(frontend, loaded::run)
        }
        _uiState.update { it.copy(status = SpeechStatus.READY) }
      } catch (cancelled: CancellationException) {
        throw cancelled
      } catch (error: Exception) {
        loadFailed(error)
      } catch (error: LinkageError) {
        loadFailed(error)
      }
    }
  }

  fun speak(text: String, voice: Voice) {
    val tappedAt = System.nanoTime()
    if (!_uiState.value.canSpeak || !checkText(text)) return
    lastTake = null
    _uiState.update { it.copy(utterances = emptyList(), playback = null, canReplay = false) }
    startRequest(SpeechStatus.SYNTHESIZING) {
      coroutineScope {
        val chunks = Channel<PcmPlayer.Chunk>(Channel.UNLIMITED)
        launch(player) {
          play(chunks) {
            val elapsedMs = (System.nanoTime() - tappedAt) / 1_000_000
            Log.i(TAG, "Speak to first playback: $elapsedMs ms")
          }
        }
        val speech = withContext(worker) {
          try {
            pipeline.speakWithUtterances(text, voice, checkActive = { ensureActive() }) { pcm, utterance ->
              val live = limitLivePeak(pcm)
              val peaks = waveformPeaks(live)
              ensureActive()
              _uiState.update {
                if (it.canStop) it.copy(utterances = it.utterances + utterance) else it
              }
              chunks.trySend(PcmPlayer.Chunk(live) { played ->
                val cursor = (played.toFloat() / live.size).coerceIn(0f, 1f)
                PlaybackDisplay(utterance.text, peaks, cursor)
              }).getOrThrow()
            }
          } finally {
            chunks.close()
          }
        }
        lastTake = Take(text, voice, speech)
        _uiState.update { it.copy(canReplay = true) }
      }
    }
  }

  fun replay() {
    if (!_uiState.value.canSpeak) return
    val take = lastTake ?: return
    startRequest(SpeechStatus.PLAYING) {
      _uiState.update { it.copy(utterances = take.speech.utterances, playback = null) }
      withContext(player) {
        val waveform = SpeechWaveform(take.speech)
        val chunks = Channel<PcmPlayer.Chunk>(1)
        chunks.trySend(PcmPlayer.Chunk(take.speech.pcm, waveform::at)).getOrThrow()
        chunks.close()
        play(chunks)
      }
    }
  }

  fun saveAlarm(text: String, voice: Voice) {
    if (!_uiState.value.canSaveAlarm || !checkText(text)) return
    _uiState.update { it.copy(savedAlarmTitle = null) }
    startRequest(SpeechStatus.SAVING) {
      val previous = lastTake
      val pcm = if (previous?.text == text && previous.voice == voice) {
        previous.speech.pcm
      } else {
        withContext(worker) { pipeline.speak(text, voice) { ensureActive() }.pcm }
      }
      val title = withContext(Dispatchers.IO) { alarmSounds.save(text, pcm) }
      _uiState.update { it.copy(savedAlarmTitle = title) }
    }
  }

  fun stop() {
    if (!_uiState.value.canStop) return
    _uiState.update { it.copy(status = SpeechStatus.STOPPING) }
    request?.cancel()
  }

  private fun checkText(text: String): Boolean {
    if (text.isNotBlank()) return true
    _uiState.update { it.copy(errorMessage = "Enter English text to speak.") }
    return false
  }

  private suspend fun play(chunks: ReceiveChannel<PcmPlayer.Chunk>, onFirstPlayback: () -> Unit = {}) {
    PcmPlayer.play(chunks, onFirstPlayback) { display ->
      _uiState.update {
        if (it.canStop) it.copy(status = SpeechStatus.PLAYING, playback = display) else it
      }
    }
  }

  private fun startRequest(status: SpeechStatus, action: suspend () -> Unit) {
    _uiState.update { it.copy(status = status, errorMessage = null) }
    request = viewModelScope.launch {
      try {
        action()
      } catch (cancelled: CancellationException) {
        throw cancelled
      } catch (error: SpeechInputException) {
        _uiState.update { it.copy(errorMessage = error.message) }
      } catch (error: Exception) {
        Log.e(TAG, "Speech request failed", error)
        val message = if (status == SpeechStatus.SAVING) {
          "Could not save the alarm sound. Try again."
        } else {
          "Could not speak this text. Try again."
        }
        _uiState.update { it.copy(errorMessage = message) }
      } finally {
        _uiState.update {
          it.copy(
            status = if (it.status == SpeechStatus.STOPPING) SpeechStatus.STOPPED else SpeechStatus.READY,
            canReplay = lastTake != null,
          )
        }
      }
    }
  }

  private fun loadFailed(error: Throwable) {
    Log.e(TAG, "Could not load Tiny Voca", error)
    val message = (error as? MissingSpeechAsset)?.message
      ?: "Could not load Tiny Voca. Rebuild and reinstall the app."
    _uiState.update { it.copy(status = SpeechStatus.UNAVAILABLE, errorMessage = message) }
  }

  override fun onCleared() {
    // Release the playback thread after cancellation has flushed the track.
    val active = request
    CoroutineScope(worker).launch {
      active?.join()
      player.close()
      model?.close()
      model = null
    }
    super.onCleared()
  }

  companion object {
    private const val TAG = "TinyVoca"

    fun getFactory(context: Context) = object : ViewModelProvider.Factory {
      @Suppress("UNCHECKED_CAST")
      override fun <T : ViewModel> create(modelClass: Class<T>, extras: CreationExtras): T =
        MainViewModel(context.applicationContext) as T
    }
  }
}
