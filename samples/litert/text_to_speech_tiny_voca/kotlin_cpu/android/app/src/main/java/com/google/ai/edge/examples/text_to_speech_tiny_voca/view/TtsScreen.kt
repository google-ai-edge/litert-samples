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

package com.google.ai.edge.examples.text_to_speech_tiny_voca.view

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.Button
import androidx.compose.material.MaterialTheme
import androidx.compose.material.OutlinedButton
import androidx.compose.material.OutlinedTextField
import androidx.compose.material.RadioButton
import androidx.compose.material.Scaffold
import androidx.compose.material.Text
import androidx.compose.material.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.google.ai.edge.examples.text_to_speech_tiny_voca.R
import com.google.ai.edge.examples.text_to_speech_tiny_voca.PlaybackDisplay
import com.google.ai.edge.examples.text_to_speech_tiny_voca.SpeechStatus
import com.google.ai.edge.examples.text_to_speech_tiny_voca.UiState
import com.google.ai.edge.examples.text_to_speech_tiny_voca.Voice

@Composable
fun TtsScreen(
  state: UiState,
  onSpeak: (String, Voice) -> Unit,
  onStop: () -> Unit,
  onReplay: () -> Unit,
  onSaveAlarm: (String, Voice) -> Unit,
  modifier: Modifier = Modifier,
) {
  var text by rememberSaveable { mutableStateOf("") }
  var voiceName by rememberSaveable { mutableStateOf(Voice.F2.name) }
  val focus = LocalFocusManager.current
  val scroll = rememberScrollState()
  val isPlaying = state.status == SpeechStatus.PLAYING

  LaunchedEffect(isPlaying) {
    if (isPlaying) scroll.scrollTo(0)
  }

  Scaffold(
    modifier = modifier.statusBarsPadding().navigationBarsPadding().imePadding(),
    topBar = {
      TopAppBar(
        title = { Text(stringResource(R.string.app_name)) },
        backgroundColor = MaterialTheme.colors.secondary,
      )
    },
  ) { padding ->
    Column(
      modifier = Modifier.fillMaxSize().padding(padding).verticalScroll(scroll).padding(16.dp),
      verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      state.playback?.let { playback ->
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
          key(playback.text) {
            Text(
              text = playback.text,
              style = MaterialTheme.typography.h5,
              modifier = Modifier.heightIn(max = 120.dp).verticalScroll(rememberScrollState()),
            )
          }
          SpeechWaveform(playback)
        }
      }
      OutlinedTextField(
        value = text,
        onValueChange = { text = it },
        label = { Text(stringResource(R.string.text_hint)) },
        minLines = 4,
        maxLines = 8,
        modifier = Modifier.fillMaxWidth(),
      )
      Row(Modifier.selectableGroup(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        for (voice in Voice.entries) {
          val selected = voice.name == voiceName
          Row(
            modifier = Modifier.selectable(
              selected = selected,
              role = Role.RadioButton,
              enabled = state.canSpeak,
              onClick = { voiceName = voice.name },
            ).padding(vertical = 12.dp, horizontal = 4.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            RadioButton(selected = selected, onClick = null, enabled = state.canSpeak)
            Text(voice.label)
          }
        }
      }
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(
          onClick = {
            focus.clearFocus()
            onSpeak(text, Voice.valueOf(voiceName))
          },
          enabled = state.canSpeak,
        ) { Text(stringResource(R.string.action_speak)) }
        OutlinedButton(onClick = onStop, enabled = state.canStop) {
          Text(stringResource(R.string.action_stop))
        }
        OutlinedButton(onClick = onReplay, enabled = state.canSpeak && state.canReplay) {
          Text(stringResource(R.string.action_replay))
        }
      }
      OutlinedButton(
        onClick = {
          focus.clearFocus()
          onSaveAlarm(text, Voice.valueOf(voiceName))
        },
        enabled = state.canSaveAlarm,
      ) { Text(stringResource(R.string.action_save_alarm)) }
      if (!state.alarmSavingSupported) {
        Text(stringResource(R.string.alarm_android_version), style = MaterialTheme.typography.body2)
      }
      state.savedAlarmTitle?.let {
        Text(
          stringResource(R.string.alarm_saved, it),
          style = MaterialTheme.typography.body1,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
        )
      }

      val status = when (state.status) {
        SpeechStatus.LOADING -> R.string.loading
        SpeechStatus.READY -> R.string.ready
        SpeechStatus.SYNTHESIZING -> R.string.synthesizing
        SpeechStatus.PLAYING -> R.string.playing
        SpeechStatus.STOPPING -> R.string.stopping
        SpeechStatus.STOPPED -> R.string.stopped
        SpeechStatus.SAVING -> R.string.saving_alarm
        SpeechStatus.UNAVAILABLE -> R.string.unavailable
      }
      Text(
        state.errorMessage ?: stringResource(status),
        color = if (state.errorMessage != null) MaterialTheme.colors.error else MaterialTheme.colors.onBackground,
      )
      for (utterance in state.utterances) {
        Column {
          Text(utterance.text, style = MaterialTheme.typography.body1)
          Text(
            stringResource(R.string.utterance_metrics, utterance.audioSeconds, utterance.modelMillis),
            style = MaterialTheme.typography.body2,
          )
        }
      }
    }
  }
}

@Composable
private fun SpeechWaveform(playback: PlaybackDisplay) {
  val description = stringResource(R.string.waveform_description)
  val playedColor = MaterialTheme.colors.primary
  val remainingColor = MaterialTheme.colors.onSurface.copy(alpha = 0.40f)
  val cursorColor = MaterialTheme.colors.onBackground

  Canvas(
    Modifier.fillMaxWidth().height(64.dp).semantics {
      contentDescription = description
      progressBarRangeInfo = ProgressBarRangeInfo(playback.cursor, 0f..1f)
    }
  ) {
    val cursorWidth = 2.dp.toPx()
    val left = cursorWidth / 2
    val width = size.width - cursorWidth
    if (width <= 0f) return@Canvas
    val cursorX = left + playback.cursor * width
    val binWidth = width / playback.peaks.size
    val center = size.height / 2
    playback.peaks.forEachIndexed { index, peak ->
      val x = left + (index + 0.5f) * binWidth
      val amplitude = peak * (center - 3.dp.toPx())
      drawLine(
        color = if (x <= cursorX) playedColor else remainingColor,
        start = Offset(x, center - amplitude),
        end = Offset(x, center + amplitude),
        strokeWidth = binWidth * 0.70f,
        cap = StrokeCap.Round,
      )
    }
    drawLine(cursorColor, Offset(cursorX, 0f), Offset(cursorX, size.height), cursorWidth)
  }
}
