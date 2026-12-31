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

enum class SpeechStatus { LOADING, READY, SYNTHESIZING, PLAYING, STOPPING, STOPPED, SAVING, UNAVAILABLE }

data class UiState(
  val alarmSavingSupported: Boolean,
  val status: SpeechStatus = SpeechStatus.LOADING,
  val utterances: List<UtteranceResult> = emptyList(),
  val playback: PlaybackDisplay? = null,
  val canReplay: Boolean = false,
  val savedAlarmTitle: String? = null,
  val errorMessage: String? = null,
) {
  val canSpeak: Boolean get() = status == SpeechStatus.READY || status == SpeechStatus.STOPPED
  val canStop: Boolean get() = status == SpeechStatus.SYNTHESIZING || status == SpeechStatus.PLAYING
  val canSaveAlarm: Boolean get() = alarmSavingSupported && canSpeak
}
